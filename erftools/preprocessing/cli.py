"""The era5_to_erf and gfs_to_erf commands (see erftools.preprocessing.workflows)."""
import argparse
import sys
import time

from erftools.preprocessing.case_file import read_case_file

CASE_FILE_HELP = ("case file: year, month, day, time (HH:MM) and area (lat_max, lon_min, "
                  "lat_min, lon_max) as 'key: value' lines; examples are in erftools' "
                  "notebooks/era5 and notebooks/gfs")


def era5_parser():
    p = argparse.ArgumentParser(
        prog="era5_to_erf",
        description="Download ERA5 data for a case and write ERF's initial-state, lateral-"
                    "forcing and surface files (custom binary) under ./Output, from the "
                    "Copernicus CDS (needs an account and ~/.cdsapirc) or NSF NCAR's public "
                    "copy (no account; --source).  Run under mpirun/srun to share the work "
                    "among ranks (needs mpi4py).",
        epilog="example:  srun -n 32 era5_to_erf input_for_Henri --forecast-hours 72 "
               "--interval-hours 3")
    p.add_argument("case_file", help=CASE_FILE_HELP)
    p.add_argument("--forecast-hours", type=int, metavar="H",
                   help="write a series: every --interval-hours to H hours after the case's time")
    p.add_argument("--interval-hours", type=int, metavar="H",
                   help="the series' interval (with --forecast-hours)")
    p.add_argument("--no-map", action="store_true",
                   help="don't write the US state borders map (USMap_LambertProj.vtk)")
    p.add_argument("--source", choices=["auto", "cds", "ncar"], default="auto",
                   help="where the data come from: cds (Copernicus), ncar (NSF NCAR's public "
                        "copy, a few months behind) or auto (cds when ~/.cdsapirc exists, else "
                        "ncar; the default)")
    return p


def gfs_parser():
    p = argparse.ArgumentParser(
        prog="gfs_to_erf",
        description="Download GFS data for a case (NCAR's archive) and write ERF's initial-"
                    "state file (custom binary) and VTK files under ./Output.",
        epilog="example:  gfs_to_erf input_for_Laura --forecast-hours 24")
    p.add_argument("case_file", help=CASE_FILE_HELP)
    p.add_argument("--forecast", action="store_true",
                   help="the forecast from the case's time, every 3 hours to 120 hours, "
                        "instead of the analysis alone")
    p.add_argument("--forecast-hours", type=int, metavar="H",
                   help="the forecast every 3 hours to H hours only (a multiple of 3, at most "
                        "120; implies --forecast)")
    p.add_argument("--product", choices=["forecast", "final"], default="forecast",
                   help="the analysis to use: the forecast's hour 0 (default) or the final "
                        "analysis (not with --forecast)")
    p.add_argument("--no-map", action="store_true",
                   help="don't write the US state borders map (USMap_LambertProj.vtk)")
    return p


def _check_case_file(prog, filename):
    """Stop with a one-line message if the case file can't be read or is wrong."""
    try:
        read_case_file(filename)
    except (OSError, ValueError) as e:
        sys.exit(f"{prog}: {e}")


def era5_main(argv=None):
    p = era5_parser()
    args = p.parse_args(argv)
    if (args.forecast_hours is None) != (args.interval_hours is None):
        p.error("--forecast-hours and --interval-hours go together")
    _check_case_file("era5_to_erf", args.case_file)
    from erftools import preparation
    preparation.reset()        # a new case: a new preparation record
    from erftools.preprocessing.workflows import run_era5
    from erftools.utils.mpi import comm_world
    comm = comm_world()
    start = time.time()
    run_era5(args.case_file, args.forecast_hours, args.interval_hours,
             write_map=not args.no_map, comm=comm, source=args.source)
    if comm.Get_rank() == 0:
        print(f"era5_to_erf: done in {time.time() - start:.1f} s")


def gfs_main(argv=None):
    p = gfs_parser()
    args = p.parse_args(argv)
    forecast = args.forecast or args.forecast_hours is not None
    if forecast and args.product != "forecast":
        p.error("--forecast and --forecast-hours use the 'forecast' product only")
    if args.forecast_hours is not None:
        from erftools.preprocessing.gfs.Download_GFSData import check_forecast_hours
        try:
            check_forecast_hours(args.forecast_hours)
        except ValueError as e:
            p.error(str(e))
    _check_case_file("gfs_to_erf", args.case_file)
    from erftools import preparation
    preparation.reset()        # a new case: a new preparation record
    from erftools.preprocessing.workflows import run_gfs
    start = time.time()
    run_gfs(args.case_file, forecast, args.product, write_map=not args.no_map,
            forecast_hours=args.forecast_hours)
    print(f"gfs_to_erf: done in {time.time() - start:.1f} s")
