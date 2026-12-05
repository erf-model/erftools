"""ERA5 conventions for the shared ERF-grid writers (erftools.preprocessing.erf_grid): the ERA5
longitudes are compared with the projection's (no offset), the VTK file goes to
./Output/VTK/3D/ERFDomain/, and the domain extents are written to Output/domain_extents.txt as
well as printed.

The writers and helpers below are imported here under the names the ERA5 code has used.
"""
from erftools.utils.projection import calculate_utm_zone
from erftools.utils.latlon import find_latlon_indices
from erftools.io import write_custom_binary_3d as write_binary_simple_ERF
from erftools.io import write_binary_vtk_structured_grid, write_binary_vtk_cartesian_file
from erftools.preprocessing import erf_grid

LON_OFFSET = 0.0
VTK_DIR = "./Output/VTK/3D/ERFDomain/"
EXTENTS_FILE = "Output/domain_extents.txt"


def find_erf_domain_extents(x_grid, y_grid, nx, ny):
    return erf_grid.find_erf_domain_extents(x_grid, y_grid, nx, ny, EXTENTS_FILE)


def write_binary_vtk_cartesian(date_time_forecast_str, output_binary, domain_lats, domain_lons,
                               x_grid, y_grid, z_grid, nx, ny, nz,
                               k_to_delete, lambert_conformal, point_data=None):
    erf_grid.write_erf_grid_files(date_time_forecast_str, output_binary, domain_lats, domain_lons,
                                  x_grid, y_grid, z_grid, nx, ny, nz,
                                  k_to_delete, lambert_conformal, point_data,
                                  lon_offset=LON_OFFSET, vtk_dir=VTK_DIR,
                                  extents_file=EXTENTS_FILE)
