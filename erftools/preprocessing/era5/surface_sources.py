"""ERA5 surface fields from either source, in one form.

Two sources give the same ERA5 fields:

- ``"cds"``: the Copernicus Climate Data Store (needs an account and ``~/.cdsapirc``); erftools
  downloads GRIB files (era5_surf_<time>.grib) and reads them with pygrib.
- ``"ncar"``: NSF NCAR's copy of ERA5 (dataset ds633.0, https://doi.org/10.5065/BH6N-5N20),
  no account needed; erftools reads the subset it needs straight from the global netCDF files
  and saves it (era5_surf_<time>.nc).  The files are read through NCAR's THREDDS server, which
  sends only the subset, or failing that from the public copy on AWS (s3://nsf-ncar-era5), which
  sends whole compressed fields.  It lags CDS by a few months.

Either way the fields come back as a dict (see surface_fields): the time, ascending latitudes
and longitudes (degrees, longitudes in [-180, 180)), and each field as a (lat, lon) masked
array, masked where ERA5 has no value (SST over land).

The sources' precisions differ: CDS's GRIB is packed (integers scaled to each field's range),
NCAR's netCDF is single precision.  The same hour from the two agrees to about 1e-6 relative;
some fields are identical, the rest differ in the last bits (notebooks/era5/README.md).
"""
import os
import time as time_mod
from datetime import datetime, timedelta

import numpy as np

# erftools' names for the surface fields, and ERA5's
SURFACE_FIELDS = {
    "sea_surf_temp": "sea_surface_temperature",   # K
    "surf_sen_hf": "surface_sensible_heat_flux",  # J m-2, accumulated over the hour
    "surf_lat_hf": "surface_latent_heat_flux",    # J m-2, accumulated over the hour
    "fric_vel": "friction_velocity",              # m s-1
    "ls_mask": "land_sea_mask",                   # 0-1
    "surf_pres": "surface_pressure",              # Pa
}
# their GRIB short names (pygrib's grb.shortName); the long names change (CDS now calls the
# fluxes "Time-integrated surface sensible heat net flux", ...), the short names don't
GRIB_NAMES = {
    "sea_surf_temp": "sst",
    "surf_sen_hf": "sshf",
    "surf_lat_hf": "slhf",
    "fric_vel": "zust",
    "ls_mask": "lsm",
    "surf_pres": "sp",
}
FILL_ABOVE = 1.0e19   # ERA5's fill value is 9.999e20 in both sources


def surface_fields(time, lats, lons, fields):
    """The source-independent form: lats and lons are made ascending (longitudes in
    [-180, 180), or continuous past 180 for an area that crosses it) and each field, (lat, lon)
    or (level, lat, lon), reordered to match and masked where it has no value (masked, NaN or
    fill)."""
    from erftools.utils.latlon import continuous_lons
    lats = np.asarray(lats, dtype=np.float64)
    lons = continuous_lons(lons)
    jo, io = np.argsort(lats), np.argsort(lons)
    out = {"time": time, "lats": lats[jo], "lons": lons[io]}
    for name, f in fields.items():
        f = np.ma.asarray(f, dtype=np.float64)
        f = np.ma.masked_where(~np.isfinite(f.filled(np.nan)) | (np.abs(f.filled(0.0)) > FILL_ABOVE), f)
        out[name] = f[..., jo, :][..., io]
    return out


# ------------------------------------------------------------------------------------------
# CDS: GRIB
# ------------------------------------------------------------------------------------------

def read_surface_grib(path):
    """The surface fields in a GRIB file downloaded from CDS."""
    import pygrib
    fields, lats, lons, time = {}, None, None, None
    with pygrib.open(path) as grbs:
        for grb in grbs:
            name = next((k for k, g in GRIB_NAMES.items() if g == grb.shortName), None)
            if name is None:
                continue
            if name == "sea_surf_temp":
                # an analysis field, so its date and time are the valid time (the fluxes and
                # friction velocity carry their forecast's start)
                time = datetime(grb.year, grb.month, grb.day, grb.hour, getattr(grb, "minute", 0))
            if lats is None:
                lat2, lon2 = grb.latlons()
                lats, lons = lat2[:, 0], lon2[0, :]
            fields[name] = grb.values   # a masked array where the field has a bitmap (SST)
    missing = [k for k in SURFACE_FIELDS if k not in fields]
    if missing:
        raise ValueError(f"{path}: no {', '.join(missing)}")
    return surface_fields(time, lats, lons, fields)


# ------------------------------------------------------------------------------------------
# NCAR (ds633.0 on AWS): netCDF, read remotely
# ------------------------------------------------------------------------------------------

# The same files from two places, tried in turn: NCAR's THREDDS server (OPeNDAP; sends only the
# subset asked for) and the public copy on AWS (read by byte ranges; each hour of a field is one
# compressed global chunk, some 70 MB for a pressure-level field)
NCAR_URLS = ("https://thredds.rda.ucar.edu/thredds/dodsC/files/g/d633000",
             "https://nsf-ncar-era5.s3.amazonaws.com")
# erftools name -> (stream, parameter code, netCDF variable)
NCAR_VARS = {
    "sea_surf_temp": ("an.sfc", "128_034_sstk", "SSTK"),
    "surf_pres": ("an.sfc", "128_134_sp", "SP"),
    "surf_sen_hf": ("fc.sfc.accumu", "128_146_sshf", "SSHF"),
    "surf_lat_hf": ("fc.sfc.accumu", "128_147_slhf", "SLHF"),
    "fric_vel": ("fc.sfc.instan", "228_003_zust", "ZUST"),
    "ls_mask": ("invariant", "128_172_lsm", "LSM"),
}


def _fmt(t):
    return t.strftime("%Y%m%d%H")


def ncar_forecast_step(time):
    """The forecast that gives the value valid at time: ERA5's forecasts start at 06 and 18 UTC
    and NCAR keeps hours 1 to 12 of each.  Returns (initial time, forecast hour)."""
    step = (time.hour - 6) % 12 or 12
    return time - timedelta(hours=step), step


def ncar_file(name, time):
    """The NCAR file holding erftools field name at time, and the time to look up in it (the
    valid time, or for forecast fields the forecast's initial time)."""
    stream, code, _ = NCAR_VARS[name]
    if stream == "invariant":
        start = datetime(1979, 1, 1)
        return f"e5.oper.invariant/197901/e5.oper.invariant.{code}.ll025sc.{_fmt(start)}_{_fmt(start)}.nc", start
    if stream == "an.sfc":
        first = time.replace(day=1, hour=0)
        nxt = (first + timedelta(days=32)).replace(day=1)
        last = nxt - timedelta(hours=1)
        return (f"e5.oper.an.sfc/{first:%Y%m}/e5.oper.an.sfc.{code}.ll025sc."
                f"{_fmt(first)}_{_fmt(last)}.nc", time)
    # forecast fields: half-month files by initial time, [1st 06 UTC, 16th 06 UTC) and
    # [16th 06 UTC, 1st of the next month 06 UTC)
    init, _ = ncar_forecast_step(time)
    mid = init.replace(day=16, hour=6)
    if init < init.replace(day=1, hour=6):     # before the month's first forecast
        prev = (init.replace(day=1) - timedelta(days=1))
        start, end = prev.replace(day=16, hour=6), init.replace(day=1, hour=6)
    elif init < mid:
        start, end = init.replace(day=1, hour=6), mid
    else:
        start, end = mid, (init.replace(day=1) + timedelta(days=32)).replace(day=1, hour=6)
    return (f"e5.oper.{stream}/{start:%Y%m}/e5.oper.{stream}.{code}.ll025sc."
            f"{_fmt(start)}_{_fmt(end)}.nc", init)


def _area_indices(lat, lon, area):
    """Index ranges of the ERA5 global grid (latitudes 90 to -90, longitudes 0 to 359.75)
    inside area = [lat_max, lon_min, lat_min, lon_max], ends included as CDS includes them;
    longitudes as one or two (if the area crosses 0 degrees) slices."""
    lat_max, lon_min, lat_min, lon_max = area
    eps = 1.0e-6
    j = np.where((lat <= lat_max + eps) & (lat >= lat_min - eps))[0]
    want = np.arange(lon_min, lon_max + eps, lon[1] - lon[0])
    i = np.rint((want % 360.0) / (lon[1] - lon[0])).astype(int) % lon.size
    breaks = np.where(np.diff(i) != 1)[0]
    pieces = np.split(i, breaks + 1)
    return slice(j[0], j[-1] + 1), [slice(p[0], p[-1] + 1) for p in pieces]


def ncar_open(path, time, base_urls=NCAR_URLS, tries=3, wait=10.0):
    """The NCAR file path (as ncar_file gives it), opened from the first of base_urls that has
    it; FileNotFoundError if none does.  THREDDS turns connections away when it's busy, so it is
    tried a few times, wait seconds apart, before the next server."""
    return ncar_read(path, time, lambda ds: ds, base_urls, tries, wait, close=False)


# The errors of a server that fails partway: netCDF4 raises OSError when a file can't be
# opened, and RuntimeError ("NetCDF: Access failure") when a busy THREDDS server drops a read
NCAR_READ_ERRORS = (OSError, RuntimeError)


def ncar_read(path, time, read, base_urls=NCAR_URLS, tries=3, wait=10.0, close=True):
    """read(ds) of the NCAR file path, from the first of base_urls where both the open and the
    read succeed; FileNotFoundError if none does.  THREDDS turns connections away when it's
    busy, at the open or during a read, so each try opens the file again; it is tried a few
    times, wait seconds apart, before the next server (AWS, read once)."""
    import netCDF4
    errors = []
    for url in base_urls:
        aws = "amazonaws" in url
        for attempt in range(1 if aws else tries):
            if attempt:
                time_mod.sleep(wait)
            try:
                ds = netCDF4.Dataset(f"{url}/{path}" + ("#mode=bytes" if aws else ""))
            except NCAR_READ_ERRORS as e:
                errors.append(f"{url}: {e}")
                continue
            try:
                result = read(ds)
            except NCAR_READ_ERRORS as e:
                errors.append(f"{url}: {e} (reading)")
                _close(ds)
                continue
            if close:
                _close(ds)
            return result
    raise FileNotFoundError(
        f"can't read {path} (for {time:%Y-%m-%d %H:%M}) from NCAR's ERA5 copy ("
        + "; ".join(errors) + ").  It lags CDS by a few months, so recent dates need "
        "source='cds'")


def _close(ds):
    try:
        ds.close()
    except Exception:   # a dataset whose server has gone away may not close cleanly
        pass


def _times(var_name, ds):
    import netCDF4
    t = ds[var_name]
    return [datetime(*d.timetuple()[:6]) for d in netCDF4.num2date(t[:], t.units)]


def read_surface_ncar(time, area, base_urls=NCAR_URLS):
    """The surface fields at time (a datetime, on the hour) inside area = [lat_max, lon_min,
    lat_min, lon_max], read from NCAR's copy of ERA5."""
    fields, lats, lons = {}, None, None
    for name, (stream, _, var) in NCAR_VARS.items():
        path, key = ncar_file(name, time)

        def read(ds):
            jsl, isl = _area_indices(ds["latitude"][:], ds["longitude"][:], area)
            if stream.startswith("fc."):
                n = _times("forecast_initial_time", ds).index(key)
                step = list(ds["forecast_hour"][:]).index(ncar_forecast_step(time)[1])
                lead = (n, step)
            elif stream == "invariant":
                lead = (0,)
            else:
                lead = (_times("time", ds).index(key),)
            field = np.ma.concatenate([ds[var][lead + (jsl, s)] for s in isl], axis=1)
            return (field, ds["latitude"][jsl],
                    np.concatenate([ds["longitude"][s] for s in isl]))

        fields[name], la, lo = ncar_read(path, time, read, base_urls)
        if lats is None:
            lats, lons = la, lo
    return surface_fields(time, lats, lons, fields)


def save_fields(f, path, names, dtype="f8"):
    """Save the fields names of f (as from read_surface_ncar, or with "levels" as from
    read_pressure_ncar) as netCDF, written under a temporary name so an interrupted save isn't
    taken for a complete one."""
    import netCDF4
    with netCDF4.Dataset(path + ".part", "w") as ds:
        dims = ("latitude", "longitude")
        if "levels" in f:
            ds.createDimension("level", f["levels"].size)
            ds.createVariable("level", "f8", ("level",))[:] = f["levels"]
            ds["level"].units = "hPa"
            dims = ("level",) + dims
        ds.createDimension("latitude", f["lats"].size)
        ds.createDimension("longitude", f["lons"].size)
        ds.time = f["time"].strftime("%Y-%m-%d %H:%M")
        ds.source = "ERA5 from NSF NCAR ds633.0 (https://doi.org/10.5065/BH6N-5N20)"
        ds.createVariable("latitude", "f8", ("latitude",))[:] = f["lats"]
        ds.createVariable("longitude", "f8", ("longitude",))[:] = f["lons"]
        for name in names:
            v = ds.createVariable(name, dtype, dims, fill_value=9.999e20, zlib=True, complevel=1)
            v[:] = f[name]
    os.replace(path + ".part", path)


def read_fields(path, names):
    """The fields names saved by save_fields, in the form of surface_fields (with "levels" if
    they have levels)."""
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        time = datetime.strptime(ds.time, "%Y-%m-%d %H:%M")
        fields = {name: ds[name][:] for name in names}
        out = surface_fields(time, ds["latitude"][:], ds["longitude"][:], fields)
        if "level" in ds.variables:
            out["levels"] = np.asarray(ds["level"][:], dtype=np.float64)
        return out


def save_surface_fields(f, path):
    """Save surface fields (as from read_surface_ncar) as netCDF."""
    save_fields(f, path, SURFACE_FIELDS)


def read_surface_netcdf(path):
    """Surface fields saved by save_surface_fields."""
    return read_fields(path, SURFACE_FIELDS)


def read_surface_file(path):
    """The surface fields in a file erftools downloaded: GRIB (CDS) or netCDF (NCAR)."""
    return read_surface_netcdf(path) if path.endswith(".nc") else read_surface_grib(path)
