"""Downloading the HRRR GRIB2 messages the diagnostics read, with Herbie."""

# The 2-D severe-weather fields, from the surface product at forecast hour 1 (hour 0 has no
# precipitation accumulation yet), and the 3-D fields on the integer pressure levels of the
# pressure-level analysis.  Each is a Herbie search over the wgrib2-style inventory, so only
# these messages are downloaded (about 8 MB and 200 MB a cycle, instead of 140 MB and 400 MB).
PRODUCTS = {
    "2d": dict(product="sfc", fxx=1,
               search=(r":(?:APCP|PRATE|REFC|PWAT|USTM|VSTM):"
                       r"|:CAPE:(?:surface|90-0 mb above ground|255-0 mb above ground):"
                       r"|:CIN:(?:surface|255-0 mb above ground):"
                       r"|:HLCY:1000-0 m above ground:")),
    "3d": dict(product="prs", fxx=0,
               search=r":(?:TMP|HGT|UGRD|VGRD|VVEL|SPFH|CLMR|RWMR|SNMR|GRLE|RH):\d+ mb:"),
}

DEFAULT_PRIORITY = ("aws", "pando", "google")


def download(times, kind, save_dir="HRRRFiles", priority=DEFAULT_PRIORITY, full_files=False,
             comm=None, max_download_ranks=4, verbose=False):
    """Download the HRRR files of kind ("2d" or "3d") for each cycle in times.

    With an MPI communicator the cycles are shared among at most max_download_ranks ranks,
    and every rank returns the whole list.  A file already in save_dir is not downloaded
    again (Herbie's own check).

    Returns the local paths, in the order of times; a cycle Herbie cannot find is left out,
    with a message.
    """
    from herbie import Herbie

    spec = PRODUCTS[kind]
    rank = comm.Get_rank() if comm is not None else 0
    size = comm.Get_size() if comm is not None else 1
    active = min(size, max_download_ranks)

    mine = []
    for idx, dt in enumerate(times):
        if rank >= active or idx % active != rank:
            continue
        H = Herbie(dt, model="hrrr", product=spec["product"], fxx=spec["fxx"],
                   save_dir=save_dir, priority=list(priority), verbose=verbose)
        if H.grib is None:
            print(f"[{rank}] HRRR {spec['product']} f{spec['fxx']:02d} for {dt:%Y-%m-%d %H}Z "
                  f"was not found in {list(priority)}; skipped", flush=True)
            continue
        path = H.download(None if full_files else spec["search"], verbose=verbose)
        print(f"[{rank}] {dt:%Y-%m-%d %H}Z: {path}", flush=True)
        mine.append((idx, str(path)))

    if comm is not None:
        mine = [item for part in comm.allgather(mine) for item in part]
    return [path for _, path in sorted(mine)]
