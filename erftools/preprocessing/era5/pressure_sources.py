"""ERA5 pressure-level fields (the initial state and lateral forcing) from either source, in
one form.

The sources are those of surface_sources: ``"cds"`` (GRIB files era5_3d_<time>.grib, read with
pygrib) and ``"ncar"`` (NSF NCAR's copy, ds633.0, subset and saved as era5_3d_<time>.nc).

Either way the fields come back as a dict: the time, ascending latitudes and longitudes (as in
surface_fields), the pressure levels [hPa], ascending (top down), and each field as a
(level, lat, lon) masked array.

The sources' precisions differ: CDS's GRIB is packed (integers scaled to each field's range),
NCAR's netCDF is single precision.  The same hour from the two agrees to about 1e-6 relative;
some fields are identical, the rest differ in the last bits (notebooks/era5/README.md).
"""
from datetime import datetime

import numpy as np

from erftools.preprocessing.era5.surface_sources import (
    _area_indices, _times, ncar_read, read_fields, save_fields, surface_fields, NCAR_URLS)

# The fields the ERF initial-state writer uses, by GRIB short name (the same in CDS's GRIB and,
# upper-cased, in NCAR's netCDF), with NCAR's parameter code and grid (u and v are on their own)
PRESSURE_FIELDS = {
    "z": ("128_129_z", "sc"),        # geopotential, m2 s-2
    "t": ("128_130_t", "sc"),        # temperature, K
    "u": ("128_131_u", "uv"),        # m s-1
    "v": ("128_132_v", "uv"),        # m s-1
    "w": ("128_135_w", "sc"),        # vertical velocity, Pa s-1
    "q": ("128_133_q", "sc"),        # specific humidity, kg kg-1
    "r": ("128_157_r", "sc"),        # relative humidity, %
    "vo": ("128_138_vo", "sc"),      # relative vorticity, s-1
    "clwc": ("128_246_clwc", "sc"),  # specific cloud liquid water content, kg kg-1
    "crwc": ("128_075_crwc", "sc"),  # specific rain water content, kg kg-1
}


def pressure_fields(time, levels, lats, lons, fields):
    """The source-independent form, with the levels ascending."""
    levels = np.asarray(levels, dtype=np.float64)
    ko = np.argsort(levels)
    out = surface_fields(time, lats, lons, {k: np.ma.asarray(f)[ko] for k, f in fields.items()})
    out["levels"] = levels[ko]
    return out


def read_pressure_grib(path):
    """The pressure-level fields in a GRIB file downloaded from CDS."""
    import pygrib
    by_level, lats, lons, time = {k: {} for k in PRESSURE_FIELDS}, None, None, None
    with pygrib.open(path) as grbs:
        for grb in grbs:
            if grb.shortName not in by_level:
                continue
            if time is None:
                time = datetime(grb.year, grb.month, grb.day, grb.hour, getattr(grb, "minute", 0))
            if lats is None:
                lat2, lon2 = grb.latlons()
                lats, lons = lat2[:, 0], lon2[0, :]
            by_level[grb.shortName][grb.level] = grb.values
    levels = sorted(by_level["t"])
    bad = [k for k, f in by_level.items() if not f or sorted(f) != levels]
    if bad:
        raise ValueError(f"{path}: {', '.join(bad)} missing, or not on the levels of t")
    fields = {k: np.ma.stack([f[lev] for lev in levels]) for k, f in by_level.items()}
    return pressure_fields(time, levels, lats, lons, fields)


def ncar_pressure_file(name, time):
    """The NCAR file holding field name (a PRESSURE_FIELDS key) at time: one file per day."""
    code, grid = PRESSURE_FIELDS[name]
    day = f"{time:%Y%m%d}"
    return (f"e5.oper.an.pl/{time:%Y%m}/e5.oper.an.pl.{code}.ll025{grid}."
            f"{day}00_{day}23.nc")


def read_pressure_ncar(time, area, base_urls=NCAR_URLS):
    """The pressure-level fields at time (a datetime, on the hour) inside area = [lat_max,
    lon_min, lat_min, lon_max], read from NCAR's copy of ERA5."""
    fields, levels, lats, lons = {}, None, None, None
    for name in PRESSURE_FIELDS:
        def read(ds):
            jsl, isl = _area_indices(ds["latitude"][:], ds["longitude"][:], area)
            n = _times("time", ds).index(time)
            var = ds[name.upper()]
            return (np.ma.concatenate([var[n, :, jsl, s] for s in isl], axis=2),
                    ds["level"][:], ds["latitude"][jsl],
                    np.concatenate([ds["longitude"][s] for s in isl]))

        fields[name], lv, la, lo = ncar_read(ncar_pressure_file(name, time), time, read,
                                             base_urls)
        if lats is None:
            levels, lats, lons = lv, la, lo
    return pressure_fields(time, levels, lats, lons, fields)


def save_pressure_fields(f, path):
    """Save pressure-level fields (as from read_pressure_ncar) as netCDF; single precision, as
    NCAR stores them."""
    save_fields(f, path, PRESSURE_FIELDS, dtype="f4")


def read_pressure_netcdf(path):
    """Pressure-level fields saved by save_pressure_fields."""
    return read_fields(path, PRESSURE_FIELDS)


def read_pressure_file(path):
    """The pressure-level fields in a file erftools downloaded: GRIB (CDS) or netCDF (NCAR)."""
    return read_pressure_netcdf(path) if path.endswith(".nc") else read_pressure_grib(path)
