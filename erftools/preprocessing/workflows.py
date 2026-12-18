"""ERA5 and GFS to ERF: download the data a case file names and write the files ERF reads.

    run_era5("input_for_Laura")                                   # one time
    run_era5("input_for_Henri", forecast_hours=72, interval_hours=3)
    run_gfs("input_for_Laura")                                    # the analysis (f000)
    run_gfs("input_for_Laura", forecast=True)                     # f000 to f120, every 3 h

The commands era5_to_erf and gfs_to_erf (erftools.preprocessing.cli) call these.  Everything
is written under the current directory; files already downloaded there are not downloaded
again.
"""
import os
from types import SimpleNamespace

from erftools.preparation import note_choice, note_source, prep_step
from erftools.preprocessing.case_file import read_case_file
from erftools.utils.map import write_us_map
from erftools.utils.mpi import comm_world
from erftools.utils.projection import create_lcc_mapping

EXTENTS_FILE = "Output/domain_extents.txt"
MAP_FILE = "USMap_LambertProj.vtk"
ERA5_OUTPUT_DIRS = [
    "Output/ERA5Data_3D",
    "Output/ERA5Data_Surface",
    "Output/VTK/3D/ERA5Domain",
    "Output/VTK/3D/ERFDomain",
    "Output/VTK/Surface/ERA5Domain",
    "Output/VTK/Surface/ERFDomain",
]


ERA5_SOURCES = ("auto", "cds", "ncar")


def have_cds_credentials():
    """Whether cdsapi can find a CDS key: ~/.cdsapirc, or the CDSAPI_URL and CDSAPI_KEY
    environment variables."""
    return (os.path.exists(os.environ.get("CDSAPI_RC", os.path.expanduser("~/.cdsapirc")))
            or ("CDSAPI_URL" in os.environ and "CDSAPI_KEY" in os.environ))


def era5_source(source="auto"):
    """The source of the ERA5 data: "cds" (Copernicus, needs an account) or "ncar" (NSF NCAR's
    public copy, a few months behind).  "auto" takes CDS when its key is set up and NCAR
    otherwise."""
    if source not in ERA5_SOURCES:
        raise ValueError(f"source must be one of {', '.join(ERA5_SOURCES)}, not {source!r}")
    if source == "auto":
        return "cds" if have_cds_credentials() else "ncar"
    return source


def _era5(source="cds"):
    """The ERA5 download and read steps (imported here: they need cdsapi, pygrib or netCDF4),
    with the data from source ("cds" or "ncar")."""
    from erftools.preprocessing.era5 import Download_ERA5Data as d3
    from erftools.preprocessing.era5 import ReadERA5DataAndWriteERF_SurfBC as surf
    from erftools.preprocessing.era5.ReadERA5DataAndWriteERF_IC import ReadERA5_3DData
    ncar = source == "ncar"
    return SimpleNamespace(
        case_time=d3.case_time, generate_timestamps=d3.generate_timestamps,
        name_3d=lambda dt: d3.era5_3d_name(dt, source),
        surface_name=lambda dt: surf.era5_surface_name(dt, source),
        download_3d=d3.Download_ERA5_Data_NCAR if ncar else d3.Download_ERA5_Data,
        download_3d_series=(d3.Download_ERA5_ForecastData_NCAR if ncar
                            else d3.Download_ERA5_ForecastData),
        download_surface=(surf.Download_ERA5_SurfaceData_NCAR if ncar
                          else surf.Download_ERA5_SurfaceData),
        download_surface_series=(surf.Download_ERA5_ForecastSurfaceData_NCAR if ncar
                                 else surf.Download_ERA5_ForecastSurfaceData),
        read_3d=ReadERA5_3DData, read_surface=surf.ReadERA5_SurfaceData)


def _gfs():
    """The GFS download and read steps (imported here: they need pygrib)."""
    from erftools.preprocessing.gfs import Download_GFSData as dl
    from erftools.preprocessing.gfs.ReadGFSDataAndWriteERF_IC import ReadGFS_3DData
    return SimpleNamespace(download=dl.Download_GFS_Data,
                           download_series=dl.Download_GFS_ForecastData,
                           read=ReadGFS_3DData)


def _require(filenames):
    missing = [f for f in filenames if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError("expected downloaded files are missing: " + ", ".join(missing))


@prep_step("era5_to_erf", choices={
    "era5 source": "source", "time series": ("forecast_hours", "interval_hours"), "projection": None,
    "domain margins": None, "vertical levels": None, "interpolation": None, "perturbation": None})
def run_era5(case_file, forecast_hours=None, interval_hours=None, write_map=True, comm=None,
             source="auto"):
    """ERA5 to ERF for the case in case_file: the surface files (Output/ERA5Data_Surface) and
    the initial-state and lateral-forcing files (Output/ERA5Data_3D), with VTK files of both.

    source picks where the data come from (era5_source): "cds", "ncar" or "auto".

    One time by default; with forecast_hours and interval_hours, every interval_hours from the
    case's time to forecast_hours after it.  Under MPI (comm, or mpi4py's COMM_WORLD) the
    downloads and the files are shared out among the ranks.
    """
    case = read_case_file(case_file)
    if (forecast_hours is None) != (interval_hours is None):
        raise ValueError("give forecast_hours and interval_hours together, or neither")
    source = era5_source(source)
    note_choice("era5 source", source)
    _note_fixed_choices("ERA5's 37 pressure levels, less any dropped, plus a surface level",
                        "bilinear in latitude and longitude onto the ERF columns, on the source pressure levels; "
                        "surface BC from sea points, nearest point inland")
    if source == "cds" and not have_cds_credentials():
        raise RuntimeError("source='cds' needs a CDS key in ~/.cdsapirc; source='ncar' needs "
                           "no account")
    era5 = _era5(source)
    comm = comm or comm_world()
    rank, size = comm.Get_rank(), comm.Get_size()
    lambert_conformal = create_lcc_mapping(case["area"])

    start = era5.case_time(case)
    times = ([start] if forecast_hours is None
             else era5.generate_timestamps(start, forecast_hours, interval_hours))
    surface_files = [era5.surface_name(t) for t in times]
    files_3d = [era5.name_3d(t) for t in times]

    if rank == 0:
        if os.path.exists(EXTENTS_FILE):
            os.remove(EXTENTS_FILE)    # so a failed run doesn't leave an earlier case's
        for d in ERA5_OUTPUT_DIRS:
            os.makedirs(d, exist_ok=True)
        if write_map:
            write_us_map(MAP_FILE, lambert_conformal)
    comm.Barrier()

    # Surface data; the series downloads share the times out among the ranks themselves
    if forecast_hours is not None:
        era5.download_surface_series(case_file, forecast_hours, interval_hours)
    elif rank == 0:
        era5.download_surface(case_file)
    comm.Barrier()
    _require(surface_files[rank::size])
    for filename in surface_files[rank::size]:
        print(f"[rank {rank}] Processing {filename}")
        era5.read_surface(filename, lambert_conformal)
    comm.Barrier()

    # Pressure-level data: the initial state and the lateral forcing
    if forecast_hours is not None:
        era5.download_3d_series(case_file, forecast_hours, interval_hours)
    elif rank == 0:
        era5.download_3d(case_file)
    comm.Barrier()
    _require(files_3d[rank::size])
    for filename in files_3d[rank::size]:
        print(f"[rank {rank}] Processing {filename}")
        era5.read_3d(filename, lambert_conformal)
    comm.Barrier()
    for filename in surface_files + files_3d:
        note_source(filename)


def _note_fixed_choices(levels, interpolation):
    """The choices ERA5 and GFS make the same way, which no argument changes."""
    note_choice("projection", "Lambert conformal from the case's area", by="default")
    note_choice("domain margins", "100 km inside the data, 50 km more for ERF, top 25000 m", by="default")
    note_choice("vertical levels", levels, by="default")
    note_choice("interpolation", interpolation, by="default")
    note_choice("perturbation", "none", by="default")


@prep_step("gfs_to_erf", choices={
    "gfs product": "product", "time series": ("forecast", "forecast_hours"), "projection": None,
    "domain margins": None, "vertical levels": None, "interpolation": None, "perturbation": None})
def run_gfs(case_file, forecast=False, product="forecast", write_map=True, forecast_hours=None):
    """GFS to ERF for the case in case_file: the initial-state file, or with forecast=True the
    series of initial-state and lateral-forcing files, in Output/GFSData_3D (ERF_IC_*.bin),
    and VTK files.

    By default the GFS analysis at the case's time (product "forecast", hour 0, or "final",
    the final analysis); with forecast=True, the forecast from it every 3 hours to
    forecast_hours (120 by default).
    """
    case = read_case_file(case_file)
    if forecast and product != "forecast":
        raise ValueError("a forecast series comes only from the 'forecast' product")
    gfs = _gfs()
    _note_fixed_choices("the pressure levels GFS's fields share, less any dropped, plus a surface level",
                        "bilinear in latitude and longitude onto the ERF columns, on the source pressure levels")
    lambert_conformal = create_lcc_mapping(case["area"])

    os.makedirs("Output", exist_ok=True)
    if write_map:
        write_us_map(MAP_FILE, lambert_conformal)

    if forecast:
        if forecast_hours is None:
            filenames, area = gfs.download_series(case_file)
        else:
            filenames, area = gfs.download_series(case_file, forecast_hours)
    else:
        filename, area = gfs.download(case_file, product)
        filenames = [filename]
    _require(filenames)
    for filename in filenames:
        print(f"Processing {filename}")
        gfs.read(filename, area, lambert_conformal)
        note_source(filename)
