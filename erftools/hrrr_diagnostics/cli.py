"""hrrr_diagnostics: download HRRR for a region and a range of cycles, and write maps,
GIF animations and (optionally) 3-D VTK files.  See README.md."""
import argparse
import time
from pathlib import Path

from .inputs import read_case_file, start_datetime, cycle_times, lambert_conformal_proj4


def _communicator():
    """MPI.COMM_WORLD when run on more than one rank, else None (mpi4py is optional)."""
    try:
        from mpi4py import MPI
    except ImportError:
        return None
    comm = MPI.COMM_WORLD
    return comm if comm.Get_size() > 1 else None


def _bool(text):
    return text.lower() in ("1", "true", "yes", "on")


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="hrrr_diagnostics", description=__doc__.split("\n\n")[0])
    p.add_argument("case_file", help="the start time and the area (see README.md)")
    p.add_argument("--hours", type=int, default=1,
                   help="number of hours of cycles from the start (default 1: the start only)")
    p.add_argument("--interval", type=int, default=1, help="hours between cycles (default 1)")
    p.add_argument("--2d", dest="do_2d", type=_bool, default=True,
                   help="maps of the 2-D severe-weather fields (default true)")
    p.add_argument("--3d", dest="do_3d", action="store_true",
                   help="also the pressure-level fields and the column-maximum reflectivity")
    p.add_argument("--vtk", action="store_true",
                   help="with --3d, write a VTK structured grid for each cycle and the state borders")
    p.add_argument("--save-dir", default="HRRRFiles", help="where the GRIB2 files go")
    p.add_argument("--outdir", default="Output", help="where the images and VTK files go")
    p.add_argument("--full-files", action="store_true",
                   help="download whole GRIB2 files, not only the messages used")
    p.add_argument("--priority", default="aws,pando,google",
                   help="archives to try, in order (Herbie sources)")
    args = p.parse_args(argv)
    if args.vtk and not args.do_3d:
        p.error("--vtk needs --3d")
    return args


def main(argv=None):
    from .download import download
    from .fields import read_2d, read_3d
    from .maps import plot_map, make_gifs

    args = parse_args(argv)
    comm = _communicator()
    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    t0 = time.time()

    case = read_case_file(args.case_file)
    area = case["area"]
    proj4 = lambert_conformal_proj4(area)
    times = cycle_times(start_datetime(case), args.hours, args.interval)
    priority = tuple(s.strip() for s in args.priority.split(","))
    maps_dir = Path(args.outdir) / "maps"
    if rank == 0:
        print(f"{len(times)} cycle(s) from {times[0]:%Y-%m-%d %H}Z, area {area}", flush=True)

    if args.do_2d:
        files = download(times, "2d", args.save_dir, priority, args.full_files, comm)
        for path in files[rank::size]:
            d = read_2d(path, area, proj4)
            stamp = f"{d['valid_time']:%Y_%m_%d_%H_%M}"
            for key, data in d["fields"].items():
                plot_map(data, d["x"], d["y"], proj4,
                         title=f"{d['names'][key]} {stamp}",
                         label=f"{d['names'][key]} [{d['units'][key]}]",
                         output_file=maps_dir / key / f"{key}_{stamp}.png")
        if comm is not None:
            comm.Barrier()

    if args.do_3d:
        from ..io import write_structured_grid
        from ..utils.map import write_state_borders
        vtk_dir = Path(args.outdir) / "vtk"
        if args.vtk and rank == 0:
            vtk_dir.mkdir(parents=True, exist_ok=True)
            write_state_borders(vtk_dir / "us_state_borders.vtk", proj4)
        if comm is not None:
            comm.Barrier()
        files = download(times, "3d", args.save_dir, priority, args.full_files, comm)
        for path in files[rank::size]:
            d = read_3d(path, area, proj4)
            stamp = f"{d['valid_time']:%Y_%m_%d_%H_%M}"
            max_dbz = d["dbz"].max(axis=-1)
            plot_map(max_dbz, d["x"], d["y"], proj4,
                     title=f"Column-maximum reflectivity {stamp}",
                     label="Column-maximum reflectivity [dBZ]",
                     output_file=maps_dir / "max_dbz" / f"max_dbz_{stamp}.png")
            if args.vtk:
                f = d["fields"]
                point_data = {k: f[k] for k in f if k != "ght"}
                point_data["dbz"] = d["dbz"]
                write_structured_grid(vtk_dir / f"hrrr_3d_{stamp}.vtk",
                                      d["x"], d["y"], f["ght"], point_data)
        if comm is not None:
            comm.Barrier()

    if maps_dir.is_dir():
        make_gifs(maps_dir, comm)

    if rank == 0:
        print(f"Done in {time.time() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
