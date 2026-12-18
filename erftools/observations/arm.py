"""plot_arm: time series and a station map from the data of a DOE ARM surface station.

The data are the netCDF files (.cdf or .nc) of one ARM datastream, as getARMFiles downloads
them (see README.md).  By default it plots the variables of the surface-meteorology
datastreams such as sgpmetE13.b1 that are in the files: the accumulated precipitation, the
wind speed, the temperature and the relative humidity; --variables picks others.

    plot_arm ARMData/
    plot_arm ARMData/ --variables temp_mean,pres --outdir Plots --map-box-km 600
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

from erftools.xarray_io import NETCDF4

# The variables plotted by default, from the surface-meteorology datastreams (*met*.b1)
DEFAULT_VARIABLES = ("tbrg_precip_total_corr", "wspd_arith_mean", "temp_mean", "rh_mean")
# Precipitation per sample, plotted as the total since the first time
ACCUMULATED = ("tbrg_precip_total_corr",)
KM_PER_DEGREE = 111.0


def find_files(data_dir):
    """The ARM netCDF files in data_dir, sorted by name (ARM names carry the date)."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.cdf")) +
                   glob.glob(os.path.join(data_dir, "*.nc")))
    if not files:
        raise FileNotFoundError(f"no ARM .cdf or .nc files in {data_dir}")
    return files


def read_arm(files):
    """The ARM files joined along time; the variables without a time dimension (the station's
    lat, lon and alt) come from the first file."""
    parts = [xr.open_dataset(f, engine=NETCDF4) for f in files]
    if len(parts) == 1:
        return parts[0]
    ds = xr.concat(parts, dim="time", data_vars="minimal", coords="minimal",
                   compat="override", combine_attrs="override")
    return ds.sortby("time")


def station(ds):
    """The station's name (the datastream, as sgpmetE13.b1), latitude, longitude and altitude."""
    name = ds.attrs.get("datastream")
    if not name:
        name = (ds.attrs.get("site_id", "") + ds.attrs.get("facility_id", "")) or "ARM station"
    return {"name": name,
            "lat": float(np.ravel(ds["lat"].values)[0]),
            "lon": float(np.ravel(ds["lon"].values)[0]),
            "alt": float(np.ravel(ds["alt"].values)[0]) if "alt" in ds else float("nan")}


def choose_variables(ds, requested):
    """(the requested variables that are in ds with a time dimension, the rest)."""
    have = [v for v in requested if v in ds.data_vars and "time" in ds[v].dims]
    return have, [v for v in requested if v not in have]


def series(ds, var):
    """The time series to plot for var: accumulated for precipitation."""
    da = ds[var]
    if var in ACCUMULATED:
        da = da.cumsum("time", skipna=True).assign_attrs(da.attrs)
        da.attrs["long_name"] = "Accumulated " + da.attrs.get("long_name", var).lower()
    return da


def plot_series(ds, var, stn, outdir):
    """Plot var against time into outdir/<var>.png (<var>_accumulated.png for precipitation)
    and return the path."""
    import matplotlib.pyplot as plt
    da = series(ds, var)
    t = pd.to_datetime(ds["time"].values)
    units = da.attrs.get("units", "")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t, da.values)
    ax.set_title(f"{da.attrs.get('long_name', var)}, {stn['name']}\n"
                 f"{t[0]:%Y-%m-%d} to {t[-1]:%Y-%m-%d}")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel(f"{var} ({units})" if units else var)
    ax.grid(True)
    fig.autofmt_xdate()
    path = os.path.join(outdir, var + ("_accumulated" if var in ACCUMULATED else "") + ".png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def map_extent(lat, lon, box_km):
    """[lon_min, lon_max, lat_min, lat_max] of a box box_km across centered on (lat, lon)."""
    half_lat = 0.5 * box_km / KM_PER_DEGREE
    half_lon = half_lat / np.cos(np.deg2rad(lat))
    return [lon - half_lon, lon + half_lon, lat - half_lat, lat + half_lat]


def plot_station_map(stn, outdir, box_km):
    """A map of a box box_km across around the station, with state and national borders and
    coastlines, into outdir/ARM_station_location.png; return the path."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    lat, lon = stn["lat"], stn["lon"]
    fig = plt.figure(figsize=(7, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(map_extent(lat, lon, box_km), crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.STATES, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.8)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.plot(lon, lat, marker="*", markersize=18, transform=ccrs.PlateCarree())
    ax.text(lon, lat, "  " + stn["name"], transform=ccrs.PlateCarree(), fontsize=12)
    ax.set_title(f"{stn['name']}: lat {lat:.3f}, lon {lon:.3f}, {stn['alt']:.0f} m\n"
                 f"{box_km:g} km box")
    path = os.path.join(outdir, "ARM_station_location.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="plot_arm", description=__doc__.split("\n\n")[0])
    p.add_argument("data_dir", help="directory of the ARM .cdf or .nc files of one datastream")
    p.add_argument("--variables",
                   help="comma-separated variables to plot (default: "
                        + ",".join(DEFAULT_VARIABLES) + ", those the files have)")
    p.add_argument("--outdir", default="ARMPlots", help="where the PNGs go (default ARMPlots)")
    p.add_argument("--map-box-km", type=float, default=1000.0,
                   help="width of the map around the station [km] (default 1000)")
    p.add_argument("--no-map", action="store_true", help="skip the map (it needs cartopy)")
    p.add_argument("--list", action="store_true",
                   help="list the files' variables and stop")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    files = find_files(args.data_dir)
    print(f"Reading {len(files)} ARM file(s) from {args.data_dir}")
    ds = read_arm(files)
    stn = station(ds)
    print(f"{stn['name']}: lat {stn['lat']:.5f}, lon {stn['lon']:.5f}, alt {stn['alt']:.1f} m")

    if args.list:
        for v in ds.data_vars:
            if "time" in ds[v].dims:
                a = ds[v].attrs
                print(f"  {v}: {a.get('long_name', '')} ({a.get('units', '')})")
        return

    requested = args.variables.split(",") if args.variables else list(DEFAULT_VARIABLES)
    have, missing = choose_variables(ds, [v.strip() for v in requested if v.strip()])
    if missing:
        print(f"Not in these files, skipped: {', '.join(missing)} (plot_arm --list shows "
              "what they have)")
    if not have:
        raise SystemExit("plot_arm: none of the variables asked for are in the files")

    os.makedirs(args.outdir, exist_ok=True)
    for var in have:
        print("Saved", plot_series(ds, var, stn, args.outdir))
    if not args.no_map:
        print("Saved", plot_station_map(stn, args.outdir, args.map_box_km))


if __name__ == "__main__":
    main()
