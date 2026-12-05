"""The ERF grid inside a reanalysis or forecast region, and the ERA5/GFS data put on it.

Shared by the ERA5 and GFS readers, which differ only in their longitude convention (GFS
longitudes are 0 to 360 degrees, so lon_offset = 360) and where they write the VTK file.
"""
import os
import tempfile
from math import atan2, cos, sin

import numpy as np
from pyproj import Transformer

from erftools.io import write_custom_binary_3d, write_binary_vtk_cartesian_file
from erftools.utils.latlon import find_latlon_indices


def find_erf_domain_extents(x_grid, y_grid, nx, ny, extents_file=None):
    """The largest box (xmin, xmax, ymin, ymax) [m] of the projected grid x_grid, y_grid
    (nx x ny, latitude along the first index) that fits inside the data, with a 100 km
    margin; northern hemisphere only.

    Prints the geometry.prob_lo and prob_hi ERF should use (the box less another 50 km), and
    writes them to extents_file as well when one is given.
    """
    ymax = min(y_grid[nx-1, :]) - 100e3

    # Intersect it with the leftmost and rightmost longitudes
    i1 = 0
    for i in range(0, nx-1):
        if y_grid[i, -1] < ymax and y_grid[i+1, -1] > ymax:
            i1 = i
            break
    xmax = min(x_grid[i1, -1], x_grid[0, -1]) - 100e3

    for i in range(0, nx-1):
        if y_grid[i, 0] < ymax and y_grid[i+1, 0] > ymax:
            i1 = i
            break
    xmin = max(x_grid[i1, 0], x_grid[0, 0]) + 100e3

    for i in range(0, ny-1):
        if x_grid[0, i] < xmax and x_grid[0, i+1] > xmax:
            i1 = i
            break
    y1 = y_grid[0, i1]

    for i in range(0, ny-1):
        if x_grid[0, i] < xmin and x_grid[0, i+1] > xmin:
            i1 = i
            break
    y2 = y_grid[0, i1]

    ymin = max(y1, y2) + 100e3

    print("geometry.prob_lo  = ", np.ceil(xmin+50e3), np.ceil(ymin+50e3), 0.0)
    print("geometry.prob_hi  = ", np.floor(xmax-50e3), np.floor(ymax-50e3), 25000.0)

    if extents_file:
        # Written whole and then renamed, so ranks that write it at once all leave the same
        # complete file, and a file from an earlier case is replaced
        dirname = os.path.dirname(extents_file) or "."
        os.makedirs(dirname, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dirname, prefix=".domain_extents.")
        with os.fdopen(fd, "w") as f:
            print("geometry.prob_lo  =", np.ceil(xmin + 50e3), np.ceil(ymin + 50e3), 0.0, file=f)
            print("geometry.prob_hi  =", np.floor(xmax - 50e3), np.floor(ymax - 50e3), 25000.0, file=f)
        os.replace(tmp, extents_file)

    return xmin, xmax, ymin, ymax


def write_erf_grid_files(date_time_forecast_str, output_binary, domain_lats, domain_lons,
                         x_grid, y_grid, z_grid, nx, ny, nz,
                         k_to_delete, lambert_conformal, point_data=None,
                         lon_offset=0.0, vtk_dir="./Output/", extents_file=None):
    """Put the ERA5 or GFS fields on the ERF grid and write the custom binary file ERF reads
    (output_binary) and a VTK file (vtk_dir/ERF_IC_<date_time_forecast_str>.vtk).

    The ERF grid is the box find_erf_domain_extents finds, with ny x nx columns and the source
    levels (less k_to_delete, top down) plus a surface level.  Each field is interpolated
    bilinearly in latitude and longitude; u and v are rotated onto the ERF grid's axes.
    lon_offset is added to the ERF grid's longitudes to match the data's convention (360 for
    GFS's 0-360 degrees).
    """
    xmin, xmax, ymin, ymax = find_erf_domain_extents(x_grid, y_grid, nx, ny, extents_file)

    nx_erf = ny
    ny_erf = nx
    nz_erf = nz - len(k_to_delete) + 1
    dx = (xmax - xmin)/(nx_erf-1)
    dy = (ymax - ymin)/(ny_erf-1)

    xvec_erf = np.zeros(nx_erf)
    yvec_erf = np.zeros(ny_erf)
    for i in range(nx_erf):
        xvec_erf[i] = xmin + dx*i
    for j in range(ny_erf):
        yvec_erf[j] = ymin + dy*j

    x_grid_erf, y_grid_erf = np.meshgrid(xvec_erf, yvec_erf)
    z_grid_erf = np.zeros((nx_erf, ny_erf, nz_erf))

    def field():
        return np.zeros((nx_erf, ny_erf, nz_erf))

    lat_erf = field()
    lon_erf = field()
    scalars = {name: field() for name in
               ("density", "uvel", "vvel", "wvel", "theta", "qv", "qc", "qr")}
    scalars_to_plot = dict(latitude=lat_erf, longitude=lon_erf, **scalars)

    kcount = 1
    for k in range(nz):
        if nz-1-k in k_to_delete:
            continue
        z_grid_erf[:, :, kcount] = np.mean(z_grid[:, :, nz-1-k])
        kcount = kcount+1
    z_grid_erf[:, :, 0] = 0.0

    transformer = Transformer.from_crs(lambert_conformal, "EPSG:4326", always_xy=True)

    uvel_3d = point_data["uvel"]
    vvel_3d = point_data["vvel"]

    x1 = y1 = x2 = y2 = 0.0

    if point_data:
        for name, data in point_data.items():
            if name not in scalars_to_plot:
                print("Variable not found in scalars list", name)
                continue
            print("name is", name)
            for j in range(ny_erf):
                for i in range(nx_erf):
                    lon, lat = transformer.transform(x_grid_erf[j, i], y_grid_erf[j, i])
                    lon_idx, lat_idx = find_latlon_indices(domain_lons, domain_lats, lon_offset+lon, lat)
                    lat_erf[i, j, 0] = lat
                    lon_erf[i, j, 0] = lon

                    lat0 = domain_lats[lat_idx-1]
                    lat1 = domain_lats[lat_idx]
                    lon0 = domain_lons[lon_idx-1]
                    lon1 = domain_lons[lon_idx]

                    # fractional distances
                    fx = (lon_offset + lon - lon0) / (lon1 - lon0)
                    fy = (lat - lat0) / (lat1 - lat0)

                    # the direction of the source grid's x axis, to rotate the winds
                    if i < nx_erf-1:
                        x1 = x_grid[j, i]
                        y1 = y_grid[j, i]
                        x2 = x_grid[j, i+1]
                        y2 = y_grid[j, i+1]
                    elif i == nx_erf-1:
                        x1 = x_grid[j, i-1]
                        y1 = y_grid[j, i-1]
                        x2 = x_grid[j, i]
                        y2 = y_grid[j, i]
                    theta = atan2(y2-y1, x2-x1)

                    kcount = 1
                    for k in range(nz):
                        if nz-1-k in k_to_delete:
                            continue
                        if name == "latitude":
                            scalars_to_plot[name][i, j, kcount] = lat
                        elif name == "longitude":
                            scalars_to_plot[name][i, j, kcount] = lon
                        elif name == "uvel" or name == "vvel":
                            u_tmp = (fx*fy*uvel_3d[nx-1-lat_idx, lon_idx, nz-1-k] + fx*(1-fy)*uvel_3d[nx-1-lat_idx, lon_idx-1, nz-1-k] +
                                     (1-fx)*(1-fy)*uvel_3d[nx-1-lat_idx+1, lon_idx-1, nz-1-k] + (1-fx)*fy*uvel_3d[nx-1-lat_idx+1, lon_idx, nz-1-k])
                            v_tmp = (fx*fy*vvel_3d[nx-1-lat_idx, lon_idx, nz-1-k] + fx*(1-fy)*vvel_3d[nx-1-lat_idx, lon_idx-1, nz-1-k] +
                                     (1-fx)*(1-fy)*vvel_3d[nx-1-lat_idx+1, lon_idx-1, nz-1-k] + (1-fx)*fy*vvel_3d[nx-1-lat_idx+1, lon_idx, nz-1-k])
                            if name == "uvel":
                                scalars_to_plot[name][i, j, kcount] = u_tmp*cos(theta) - v_tmp*sin(theta)
                            else:
                                scalars_to_plot[name][i, j, kcount] = u_tmp*sin(theta) + v_tmp*cos(theta)
                        else:
                            scalars_to_plot[name][i, j, kcount] = (fx*fy*data[nx-1-lat_idx, lon_idx, nz-1-k] + fx*(1-fy)*data[nx-1-lat_idx, lon_idx-1, nz-1-k] +
                                                                   (1-fx)*(1-fy)*data[nx-1-lat_idx+1, lon_idx-1, nz-1-k] + (1-fx)*fy*data[nx-1-lat_idx+1, lon_idx, nz-1-k])
                        kcount = kcount+1

                    # the surface level takes the values of the lowest level
                    scalars_to_plot[name][i, j, 0] = scalars_to_plot[name][i, j, 1]

    output_cart_vtk = os.path.join(vtk_dir, "ERF_IC_" + date_time_forecast_str + ".vtk")
    print("Writing write_binary_vtk_cartesian_file")
    write_binary_vtk_cartesian_file(output_cart_vtk, x_grid_erf, y_grid_erf, z_grid_erf, nz_erf, [], False, scalars_to_plot)
    print("Writing write_binary_simple_ERF")
    write_custom_binary_3d(output_binary, lat_erf, lon_erf, x_grid_erf, y_grid_erf, z_grid_erf, scalars)
