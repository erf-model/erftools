"""ERF's initial-state file from a GFS 0.25 degree GRIB2 file (pgrb2.0p25: the forecast or the
final analysis)."""
from datetime import timedelta

import numpy as np

from erftools.preprocessing.era5.pressure_sources import pressure_fields
from erftools.preprocessing.era5.surface_sources import _area_indices
from erftools.preprocessing.erf_ic import write_erf_ic
from erftools.utils.microphysics import state_on_pressure_level

# Where the initial-state and lateral-forcing files go, one per time: the folder ERF's
# erf.custom_binary.boundary_data_dir names, as Output/ERA5Data_3D for ERA5
OUTPUT_DIR = "./Output/GFSData_3D"

# GFS's fields on pressure levels, by GRIB short name, and the names erf_ic uses for them.
# The first five are on the same levels (1 to 1000 hPa; t and gh have two more, 15 and 40 hPa,
# which are left out); the rest are only on the lower levels and are taken as zero above them.
GFS_COMMON = {"gh": "height", "t": "t", "u": "u", "v": "v", "r": "rh"}
GFS_LOWER = {"wz": "w",         # geometric vertical velocity [m/s], 100 hPa down
             "clwmr": "qc",     # cloud mixing ratio [kg/kg], 50 hPa down
             "rwmr": "qr",      # rain mixing ratio [kg/kg], 50 hPa down
             "absv": "vo"}      # absolute vorticity [1/s], 10 hPa down (VTK only)


def read_gfs_grib(file_path, area):
    """The GFS pressure-level fields inside area = [lat_max, lon_min, lat_min, lon_max] in
    erf_ic's form, with "forecast_hour" as well: only messages on pressure levels
    (typeOfLevel isobaricInhPa), matched by short name, each field's levels lined up with the
    levels the common fields share, and the water vapor mixing ratio from relative humidity
    (GFS gives no specific humidity on pressure levels)."""
    import pygrib
    wanted = {**GFS_COMMON, **GFS_LOWER}
    by_level = {k: {} for k in wanted}
    time = forecast_hour = lat = lon = None
    with pygrib.open(file_path) as grbs:
        for grb in grbs:
            if grb.typeOfLevel != "isobaricInhPa" or grb.shortName not in wanted:
                continue
            if time is None:
                time, forecast_hour = grb.analDate, grb.forecastTime
                lat2, lon2 = grb.latlons()
                lat, lon = lat2[:, 0], lon2[0, :]
                jsl, isl = _area_indices(lat, lon, area)
            values = grb.values
            by_level[grb.shortName][grb.level] = np.concatenate(
                [values[jsl, s] for s in isl], axis=1)
    if time is None:
        raise ValueError(f"{file_path}: no GFS fields on pressure levels")

    levels = sorted(set.intersection(*(set(by_level[k]) for k in GFS_COMMON)))
    if len(levels) < 2:
        raise ValueError(f"{file_path}: the fields {', '.join(GFS_COMMON)} share no pressure levels")
    shape = by_level["t"][levels[0]].shape
    fields = {}
    for short, name in wanted.items():
        zero = np.zeros(shape)
        fields[name] = np.stack([by_level[short].get(lev, zero) for lev in levels])
    lats = lat[jsl]
    lons = np.concatenate([lon[s] for s in isl])
    state = pressure_fields(time, levels, lats, lons, fields)
    p = state["levels"][:, None, None]
    state["qv"] = state_on_pressure_level(state["t"].data, state["rh"].data, p)[0]
    state["forecast_hour"] = forecast_hour
    return state


def ReadGFS_3DData(file_path, area, lambert_conformal):
    """Write ERF's initial-state file (Output/GFSData_3D/ERF_IC_<time>_<forecast hour>.bin)
    and VTK files from the GFS file file_path, for area = [lat_max, lon_min, lat_min,
    lon_max]."""
    state = read_gfs_grib(file_path, area)
    fh = state["forecast_hour"]
    date_time_str = f"{state['time']:%Y_%m_%d_%H_%M}_{fh:03d}"
    print(f"GFS cycle {state['time']:%Y-%m-%d %H:%M} UTC, forecast hour {fh} "
          f"(valid {state['time'] + timedelta(hours=fh):%Y-%m-%d %H:%M} UTC), "
          f"{state['levels'].size} levels")
    write_erf_ic(state, lambert_conformal, date_time_str,
                 source_vtk=f"./Output/GFS_{date_time_str}.vtk",
                 output_binary=f"{OUTPUT_DIR}/ERF_IC_{date_time_str}.bin",
                 vtk_dir="./Output/",
                 extents_file="Output/domain_extents.txt")
