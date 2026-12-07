import struct
import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pyproj import Proj, Transformer, CRS
from scipy.interpolate import interp1d
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
import time
from erftools.utils.projection import create_lcc_mapping as CreateLCCMapping
from erftools.utils.latlon import find_latlon_indices
from erftools.io import write_custom_binary_surface as write_binary_simple_ERF
from erftools.io import write_binary_vtk_structured_grid_surface as write_binary_vtk_structured_grid
from erftools.io import write_binary_vtk_cartesian_file
from erftools.preprocessing.erf_grid import find_erf_domain_extents
from erftools.preprocessing.era5.Download_ERA5Data import (read_user_input, generate_timestamps, download_one_timestep,
                                                          era5_grib_name, case_time, cds_client)
from erftools.utils.mpi import comm_world
from erftools.preprocessing.era5.surface_sources import read_surface_file

def Download_ERA5_SurfaceData(inputs):
    # Load user input
    user_inputs = read_user_input(inputs)

    # Define dataset and request
    dataset = "reanalysis-era5-single-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": [
            "sea_surface_temperature",
            "surface_sensible_heat_flux",
            "surface_latent_heat_flux",
            "friction_velocity",
            "land_sea_mask",
            "surface_pressure"  # <- added
        ],
        "data_format": "grib",
        "download_format": "unarchived"
    }
    request.update(user_inputs)

    # Area check
    area = user_inputs.get("area", None)
    assert area and len(area) == 4, "'area' must be a list of four values"
    assert area[0] > area[2], "Latitude order invalid"
    assert area[3] > area[1], "Longitude order invalid"

    # Download data, unless it's already here
    filename = era5_grib_name("surf", case_time(user_inputs))
    download_one_timestep(cds_client(), dataset, request, filename, 0)
    return [filename], area


# the fields written, in the order ERF reads them (surface pressure is downloaded but not written)
ERF_SURFACE_FIELDS = ["sea_surf_temp", "surf_sen_hf", "surf_lat_hf", "fric_vel", "ls_mask"]
SST_RANGE = (200.0, 350.0)   # K; ERF stops on a water cell's SST outside this range


def to_erf_points(field, lats, lons, lat_pts, lon_pts):
    """field (lat, lon; masked where it has no value) at the points (lat_pts, lon_pts): the mean
    of the four ERA5 points around each, over those with a value, so SST near a coast comes
    from sea points only.  A point with none of the four (inland) takes the nearest ERA5 point
    with a value; with no value anywhere, the result stays masked."""
    from scipy.spatial import cKDTree
    from erftools.utils.latlon import lons_from
    lon_pts = lons_from(lon_pts, lons[0])   # the data's convention, continuous past 180
    # the first latitude and longitude greater than the point's (find_latlon_indices)
    j = np.searchsorted(lats, lat_pts, side="right")
    i = np.searchsorted(lons, lon_pts, side="right")
    j = np.where(j == lats.size, 0, j)
    i = np.where(i == lons.size, 0, i)
    f = np.ma.asarray(field)
    four = np.ma.stack([f[j, i], f[j, i - 1], f[j - 1, i - 1], f[j - 1, i]])
    out = np.ma.mean(four, axis=0)
    valid = ~np.ma.getmaskarray(f)
    holes = np.ma.getmaskarray(out)
    if holes.any() and valid.any():
        lat2, lon2 = np.meshgrid(lats, lons, indexing="ij")
        tree = cKDTree(np.column_stack([lat2[valid], lon2[valid]]))
        _, k = tree.query(np.column_stack([lat_pts[holes], lon_pts[holes]]))
        out = np.ma.array(out.filled(0.0), mask=holes)
        out[holes] = f.compressed()[k]
    return out


def check_surface_fields(erf_fields, where=""):
    """Every point the land-sea mask calls water (land fraction <= 0.5) needs a finite SST in
    SST_RANGE: ERF stops otherwise.  Raise naming the problem."""
    sst, lsm = erf_fields["sea_surf_temp"], erf_fields["ls_mask"]
    water = np.asarray(lsm) <= 0.5
    bad = water & (np.ma.getmaskarray(sst) | ~np.isfinite(np.ma.filled(sst, np.nan))
                   | (np.ma.filled(sst, 0.0) < SST_RANGE[0]) | (np.ma.filled(sst, 0.0) > SST_RANGE[1]))
    if bad.any():
        raise ValueError(f"{where}: {int(bad.sum())} water points have no valid SST "
                         f"(the ERA5 area may hold no sea points)")
    for name, f in erf_fields.items():
        if np.ma.getmaskarray(f).any() and name != "sea_surf_temp":
            raise ValueError(f"{where}: {name} has points with no value")


def write_binary_vtk_cartesian(date_time_forecast_str, output_binary, domain_lats, domain_lons,
                               x_grid, y_grid, z_grid,
                               nx, ny, nz, k_to_delete, lambert_conformal, point_data):
    """The surface fields on the ERF grid: VTK and the custom binary file ERF reads.  point_data
    holds (lat, lon) masked fields on ascending domain_lats, domain_lons."""
    xmin, xmax, ymin, ymax = find_erf_domain_extents(x_grid, y_grid, nx, ny)

    nx_erf = ny
    ny_erf = nx
    nz_erf = nz - len(k_to_delete)
    dx = (xmax - xmin)/(nx_erf-1)
    dy = (ymax - ymin)/(ny_erf-1)
    xvec_erf = xmin + dx*np.arange(nx_erf)
    yvec_erf = ymin + dy*np.arange(ny_erf)
    x_grid_erf, y_grid_erf = np.meshgrid(xvec_erf, yvec_erf)
    z_grid_erf = np.zeros((nx_erf, ny_erf, nz_erf))
    for k in range(nz):
        z_grid_erf[:, :, k] = np.mean(z_grid[:, :, k]) + 1e-6
    z_grid_erf[:, :, 0] = 0.0

    transformer = Transformer.from_crs(lambert_conformal, "EPSG:4326", always_xy=True)
    lon_pts, lat_pts = transformer.transform(x_grid_erf, y_grid_erf)   # (ny_erf, nx_erf)

    erf_fields = {}
    for name in ERF_SURFACE_FIELDS:
        erf_fields[name] = to_erf_points(point_data[name], domain_lats, domain_lons,
                                         lat_pts, lon_pts)
    check_surface_fields(erf_fields, output_binary)

    # indexed [i, j, k], as the writers take them
    scalars = {name: np.ma.filled(f, np.nan).T[:, :, None] for name, f in erf_fields.items()}

    output_cart_vtk = "./Output/VTK/Surface/ERFDomain/" + "ERF_Surface_Cart_" + date_time_forecast_str + ".vtk"
    write_binary_vtk_cartesian_file(output_cart_vtk, x_grid_erf, y_grid_erf, z_grid_erf, nz_erf,
                                    k_to_delete, False, scalars)
    write_binary_simple_ERF(output_binary, x_grid_erf, y_grid_erf, z_grid_erf, scalars)


def write_surface_fields(fields, lambert_conformal):
    """Write the surface fields (surface_sources.surface_fields form, from either source) on
    ERA5's grid (VTK) and on the ERF grid (VTK and the custom binary file ERF reads)."""
    t = fields["time"]
    date_time_forecast_str = f"{t.year:04d}_{t.month:02d}_{t.day:02d}_{t.hour:02d}_{t.minute:02d}"
    print(f"Date: {t:%Y-%m-%d}, Time: {t:%H:%M} UTC")
    domain_lats, domain_lons = fields["lats"], fields["lons"]
    nx, ny, nz = domain_lats.size, domain_lons.size, 1
    print("nx and ny here are ", nx, ny)

    lon_grid, lat_grid = np.meshgrid(domain_lons, domain_lats)
    transformer = Transformer.from_crs("EPSG:4326", lambert_conformal, always_xy=True)
    x_grid, y_grid = transformer.transform(lon_grid, lat_grid)
    z_grid = np.zeros((nx, ny, nz))
    k_to_delete = []

    # the ERA5-grid VTK writer takes latitude from north to south; SST over land, which ERA5
    # leaves undefined, is shown as the nearest sea value
    era5_vtk = {}
    for name in ERF_SURFACE_FIELDS:
        f = fields[name]
        if np.ma.getmaskarray(f).any():
            f = to_erf_points(f, domain_lats, domain_lons, lat_grid, lon_grid)
        era5_vtk[name] = np.ma.filled(f, np.nan)[::-1, :, None]

    output_vtk = "./Output/VTK/Surface/ERA5Domain/ERA5_Surface_" + date_time_forecast_str + ".vtk"
    output_binary = "./Output/ERA5Data_Surface/ERF_Surface_" + date_time_forecast_str + ".bin"
    write_binary_vtk_structured_grid(output_vtk, x_grid, y_grid, z_grid, nz, k_to_delete, True, era5_vtk)
    write_binary_vtk_cartesian(date_time_forecast_str, output_binary, domain_lats, domain_lons,
                               x_grid, y_grid, z_grid,
                               nx, ny, nz, k_to_delete, lambert_conformal, fields)


def ReadERA5_SurfaceData(file_path, lambert_conformal):
    """Read a downloaded surface file (GRIB from CDS or netCDF from NCAR) and write the ERF
    surface files."""
    write_surface_fields(read_surface_file(file_path), lambert_conformal)


# --------------------------
# Main download routine
# --------------------------

def Download_ERA5_ForecastSurfaceData(inputs_file, forecast_time, interval):
    user_inputs = read_user_input(inputs_file)

    dataset = "reanalysis-era5-single-levels"
    variables = [
        "sea_surface_temperature",
        "surface_sensible_heat_flux",
        "surface_latent_heat_flux",
        "friction_velocity",
        "land_sea_mask",
        "surface_pressure"
    ]

    area = user_inputs["area"]
    timestamps = generate_timestamps(case_time(user_inputs), forecast_time, interval)

     # MPI setup
    comm = comm_world()
    rank = comm.Get_rank()
    size = comm.Get_size()

    client = cds_client()
    filenames = []

    max_download_ranks = 4   # only allow 4 ranks to download
    active_ranks = min(size, max_download_ranks)

    for idx, dt in enumerate(timestamps):
        # Assign only among the active ranks
        if (idx % active_ranks) != rank:
            continue

        if rank >= active_ranks:
            # This rank is idle for downloading
            continue
    
        y, m, d, h = dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d"), dt.strftime("%H:%M")
        request = {
                "product_type": "reanalysis",
                "variable": variables,
                "year": y,
                "month": m,
                "day": d,
                "time": [h],
                "format": "grib",
                "area": area,
         }

        fname = era5_grib_name("surf", dt)
        filenames.append(fname)
        download_one_timestep(client, dataset, request, fname, idx)

    return filenames, area



# --------------------------
# NCAR's copy of ERA5 (no account needed; see surface_sources)
# --------------------------

def era5_surface_name(dt, source):
    """The file erftools saves the surface fields at dt in: GRIB from CDS, netCDF from NCAR."""
    name = era5_grib_name("surf", dt)
    return name[:-len(".grib")] + ".nc" if source == "ncar" else name


def fetch_ncar_surface(dt, area, idx=0):
    """Read the surface fields at dt inside area from NCAR's copy and save them, unless the
    file is already here."""
    from erftools.preprocessing.era5.surface_sources import read_surface_ncar, save_surface_fields
    fname = era5_surface_name(dt, "ncar")
    if os.path.exists(fname):
        print(f"[{idx}] Skipping existing: {fname}")
        return fname
    print(f"[{idx}] Reading {fname} from NCAR's ERA5 copy ...")
    save_surface_fields(read_surface_ncar(dt, area), fname)
    print(f"[{idx}] Done: {fname}")
    return fname


def Download_ERA5_SurfaceData_NCAR(inputs):
    """As Download_ERA5_SurfaceData, from NCAR's copy of ERA5."""
    user_inputs = read_user_input(inputs)
    area = user_inputs["area"]
    return [fetch_ncar_surface(case_time(user_inputs), area)], area


def Download_ERA5_ForecastSurfaceData_NCAR(inputs_file, forecast_time, interval):
    """As Download_ERA5_ForecastSurfaceData, from NCAR's copy of ERA5; the times are shared out
    among the ranks."""
    user_inputs = read_user_input(inputs_file)
    area = user_inputs["area"]
    comm = comm_world()
    rank, size = comm.Get_rank(), comm.Get_size()
    timestamps = generate_timestamps(case_time(user_inputs), forecast_time, interval)
    filenames = [fetch_ncar_surface(dt, area, idx)
                 for idx, dt in enumerate(timestamps) if idx % size == rank]
    return filenames, area
