#!/usr/bin/env python3
"""Check that the ERA5 (NCAR's copy), GFS or HRRR data for a case exist, before downloading.

Asks each archive for the files the erftools commands would download (HTTP HEAD; nothing is
downloaded) and prints one line per file.  Needs only the Python standard library.

    python check_data_availability.py era5-ncar 2020-08-26T00 --hours 72 --interval 3
    python check_data_availability.py era5-ncar --latest
    python check_data_availability.py era5-cds 2026-11-30T00          # is the CDS reachable?
    python check_data_availability.py gfs 2020-08-26T00 --hours 24     # the 3-hourly forecast
    python check_data_availability.py gfs-final 2020-08-26T00
    python check_data_availability.py hrrr 2020-08-26T00 --hours 6

What it checks:
- era5-ncar: one file a day (NCAR stores a day of hourly data per file), on NCAR's AWS copy,
  for the temperature field.  erftools reads NCAR's THREDDS server first, which can be busy
  even when this check passes.
- era5-cds: only that the CDS answers.  Whether it has the data needs an account; it has
  ERA5 to about 5 days ago.
- gfs, gfs-final, hrrr: every file erftools (or WPS, for hrrr: wrfprsf) would download.

Exit status: 0 if every file is there (or the CDS answers), 1 if any is missing, 2 if an
archive can't be reached.
"""
import argparse
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

# The archives the erftools commands read
NCAR_ERA5 = "https://nsf-ncar-era5.s3.amazonaws.com"
NCAR_RDA = "https://osdf-director.osg-htc.org/ncar/rda"
NOAA_HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
# The first request cdsapi makes; it answers without an account
CDS_PROBE = "https://cds.climate.copernicus.eu/api/catalogue/v1/messages"
CDS_LAG_DAYS = 5
# One field stands for the day's ERA5 pressure-level files (temperature; one file a day)
ERA5_PROBE = "e5.oper.an.pl/{t:%Y%m}/e5.oper.an.pl.128_130_t.ll025sc.{t:%Y%m%d}00_{t:%Y%m%d}23.nc"

SOURCES = ("era5-ncar", "era5-cds", "gfs", "gfs-final", "hrrr")
GFS_CYCLES = (0, 6, 12, 18)


def url_for(source, t, fhour=0):
    """The URL of the file holding source's data at time t (for gfs, of the cycle t at
    forecast hour fhour)."""
    if source == "era5-ncar":
        return f"{NCAR_ERA5}/" + ERA5_PROBE.format(t=t)
    if source == "gfs":
        return (f"{NCAR_RDA}/d084001/{t:%Y}/{t:%Y%m%d}/"
                f"gfs.0p25.{t:%Y%m%d%H}.f{fhour:03d}.grib2")
    if source == "gfs-final":
        return f"{NCAR_RDA}/d083003/{t:%Y}/{t:%Y%m}/gdas1.fnl0p25.{t:%Y%m%d%H}.f00.grib2"
    if source == "hrrr":
        return f"{NOAA_HRRR}/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfprsf00.grib2"
    raise ValueError(f"unknown source {source!r}; one of {', '.join(SOURCES)}")


def wanted(source, start, hours=0, interval=None):
    """The (label, url) pairs to check: every interval hours from start to start + hours.
    For gfs the times are the forecast hours of the cycle at start (every 3 h by default);
    ERA5 from NCAR has one file a day, so each day is checked once."""
    if source in ("gfs", "gfs-final") and start.hour not in GFS_CYCLES:
        raise ValueError(f"{start:%Y-%m-%d %H} UTC is not a GFS cycle (00, 06, 12, 18)")
    if source == "gfs":
        step = interval or 3
        return [(f"{start:%Y-%m-%d %H}Z +{fh:03d} h", url_for(source, start, fh))
                for fh in range(0, hours + 1, step)]
    step = interval or (6 if source == "gfs-final" else 1)
    if source == "gfs-final" and step % 6:
        raise ValueError("GFS final analyses are every 6 hours")
    out, hours_of = [], {}
    for h in range(0, hours + 1, step):
        t = start + timedelta(hours=h)
        url = url_for(source, t)
        if url not in hours_of:
            hours_of[url] = []
            out.append((t, url))
        hours_of[url].append(t.hour)
    if source == "era5-ncar":   # one file a day: say which of the times it holds
        return [(f"{t:%Y-%m-%d} (holds {', '.join(f'{h:02d}' for h in hours_of[u])} UTC)", u)
                for t, u in out]
    return [(f"{t:%Y-%m-%d %H}Z", u) for t, u in out]


def exists(url, timeout=30.0):
    """True if the archive has url, False if it says it doesn't; raises OSError if it can't
    be reached."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "erftools-skill"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 300
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return False
        raise OSError(f"{url}: HTTP {e.code}") from e


def cds_reachable(timeout=30.0):
    """True if the CDS answers at all (any HTTP status), False if it can't be reached (DNS,
    network, outage)."""
    req = urllib.request.Request(CDS_PROBE, headers={"User-Agent": "erftools-skill"})
    try:
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True
    except OSError:
        return False


def latest_era5_ncar(timeout=30.0):
    """The last day of NCAR's copy of ERA5 (pressure levels), from the AWS listing."""
    def listing(query):
        url = f"{NCAR_ERA5}/?list-type=2&{query}"
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode()

    # the month folders, from a recent start so that the listing (1000 at most) holds the last
    after = f"e5.oper.an.pl/{datetime.now(timezone.utc).year - 3}"
    months = re.findall(r"<Prefix>(e5\.oper\.an\.pl/\d{6}/)</Prefix>",
                        listing(f"prefix=e5.oper.an.pl/&delimiter=/&start-after={after}"))
    if not months:
        raise OSError("NCAR's ERA5 listing has no month folders")
    keys = re.findall(r"<Key>([^<]*128_130_t[^<]*)</Key>",
                      listing(f"prefix={months[-1]}e5.oper.an.pl.128_130_t"))
    if not keys:
        raise OSError(f"NCAR's ERA5 listing has no files in {months[-1]}")
    day = re.search(r"\.(\d{8})00_\d{8}23\.nc$", keys[-1]).group(1)
    return datetime.strptime(day, "%Y%m%d")


def parse_time(text):
    for fmt in ("%Y-%m-%dT%H", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%d_%H", "%Y%m%d%H"):
        try:
            t = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if t.minute:
            break
        return t
    raise argparse.ArgumentTypeError(f"{text!r}: give a whole hour, YYYY-MM-DDTHH")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("source", choices=SOURCES)
    p.add_argument("start", nargs="?", type=parse_time, help="the case's time (UTC), YYYY-MM-DDTHH")
    p.add_argument("--hours", type=int, default=0, help="hours after the start to check (default 0)")
    p.add_argument("--interval", type=int, help="hours between times (default: 1; 3 for gfs; 6 for gfs-final)")
    p.add_argument("--latest", action="store_true", help="era5-ncar: print the last day NCAR has")
    p.add_argument("--timeout", type=float, default=30.0, help="seconds per request (default 30)")
    args = p.parse_args(argv)

    try:
        if args.latest:
            if args.source != "era5-ncar":
                p.error("--latest is for era5-ncar")
            print(f"NCAR's copy of ERA5 goes to {latest_era5_ncar(args.timeout):%Y-%m-%d}")
            if args.start is None:
                return 0
        if args.source == "era5-cds":
            ok = cds_reachable(args.timeout)
            print(f"the CDS {'answers' if ok else 'CANNOT BE REACHED'}  {CDS_PROBE}")
            if args.start is not None:
                newest = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=CDS_LAG_DAYS)
                if args.start + timedelta(hours=args.hours) > newest:
                    print(f"note: the CDS has ERA5 to about {CDS_LAG_DAYS} days ago "
                          f"({newest:%Y-%m-%d}); later times may not be there yet")
            print("whether the CDS has the data needs an account: not checked")
            return 0 if ok else 2
        if args.start is None:
            p.error("give the start time")
        try:
            checks = wanted(args.source, args.start, args.hours, args.interval)
        except ValueError as e:
            p.error(str(e))
        missing = 0
        for label, url in checks:
            ok = exists(url, args.timeout)
            missing += not ok
            print(f"{'ok     ' if ok else 'MISSING'}  {label}  {url}")
    except OSError as e:
        print(f"can't reach the archive: {e}", file=sys.stderr)
        return 2
    print(f"{len(checks) - missing} of {len(checks)} files present")
    if args.source == "era5-ncar":
        print("(checked on NCAR's AWS copy; erftools reads NCAR's THREDDS server first, and "
              "falls back to AWS)")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
