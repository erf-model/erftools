"""Maps, animations and 3-D views of HRRR forecasts over a chosen region.

Unlike erftools.preprocessing, which turns HRRR data into ERF input (wrfinput, wrfbdy, land
state), this package only looks at HRRR data: severe-weather maps (precipitation, CAPE, CIN,
helicity, storm motion, composite reflectivity) with GIF animations, and the pressure-level
fields with a column-maximum reflectivity, cropped to a lat/lon box, optionally as VTK.

Command line (see README.md):

    hrrr_diagnostics case_file --hours 48 --interval 1
    mpirun -n 8 hrrr_diagnostics case_file --hours 48 --3d --vtk

The submodules that need GRIB, map or MPI packages (pygrib, herbie, cartopy, mpi4py) import
them only when used, so the pure helpers below import without them.
"""
from .inputs import read_case_file, start_datetime, cycle_times, lambert_conformal_proj4
from .reflectivity import reflectivity_dbz, column_max_dbz
from .grid import crop_to_area

__all__ = [
    "read_case_file", "start_datetime", "cycle_times", "lambert_conformal_proj4",
    "reflectivity_dbz", "column_max_dbz", "crop_to_area",
]
