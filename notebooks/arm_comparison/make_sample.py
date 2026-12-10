"""Write a constructed sample for the examples in this directory: one day of an ERF station file and two ARM files, in the layouts
ERF and ARM use, with made-up values. Nothing here is ERF output or ARM data; the files say so in their headers and attributes.

    python make_sample.py            # writes sample/ beside this file

sample/Output_Stations/M1.dat         an ERF station file (erf-station-v1), as the station keys in inputs_station_M1 make ERF write it
sample/ARM_met/gucmetM1.b1.20211224.000000.cdf        one-minute surface meteorology, laid out as ARM's gucmetM1.b1
sample/ARM_pluvio/gucwbpluvio2M1.a1.20211224.000000.nc  one-minute Pluvio precipitation, laid out as ARM's gucwbpluvio2M1.a1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

DAY = pd.Timestamp('2021-12-24T00:00:00')
SITE = {'lat': 38.956158, 'lon': -106.987856, 'alt': 2886.0}     # the location of ARM's SAIL M1 site
NOTE = 'constructed sample for erftools notebooks/arm_comparison: made-up values in the ARM file layout, not ARM data'


def storm(hours, total, centre, width):
    """An accumulation rising smoothly to `total` around hour `centre`."""
    return total / (1.0 + np.exp(-(hours - centre) / width))


def station(path, step_s=300):
    """One day of 300 s station output: precip_total_accum (2-D, no height), and temp and wind_speed at 10 m above the terrain."""
    t = np.arange(0, 86400, step_s)
    h = t / 3600.0
    precip = storm(h, 28.0, 9.0, 2.0) - storm(0.0, 28.0, 9.0, 2.0)
    temp = 268.0 + 4.0 * np.sin(2 * np.pi * (h - 9.0) / 24.0)
    wind = 6.0 + 3.0 * np.exp(-((h - 8.0) / 3.0) ** 2)
    lines = ['# ERF station time series', '# format: erf-station-v1 00000000',
             f'# {NOTE}', '# station: M1', '# column 1: time [s]',
             "# column 2: UTC timestamp (%Y-%m-%d %H:%M:%S, with 'T' where the format has a space, so the column is one field)"]
    where = f"at requested lat={SITE['lat']} long={SITE['lon']} (sampled lat={SITE['lat']} long={SITE['lon']}) at x=16000 y=16000"
    lines.append(f'# column 3: precip_total_accum [kg/m^2] {where}')
    for c, (name, unit) in enumerate((('temp', 'K'), ('wind_speed', 'm/s')), 4):
        lines.append(f'# column {c}: {name} [{unit}] {where}, height=10 m above local terrain')
    for i in range(len(t)):
        stamp = (DAY + pd.Timedelta(seconds=int(t[i]))).strftime('%Y-%m-%dT%H:%M:%S')
        lines.append(f'{t[i]:.1f} {stamp} {precip[i]:.6g} {temp[i]:.6g} {wind[i]:.6g}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')


def arm_file(path, data, datastream):
    times = pd.date_range(DAY + pd.Timedelta(minutes=1), periods=1440, freq='1min')   # each stamp ends its minute
    ds = xr.Dataset({k: ('time', np.asarray(v, np.float32)) for k, v in data.items()}, coords={'time': times},
                    attrs={'datastream': datastream, 'comment': NOTE})
    for k, v in SITE.items():
        ds[k] = np.float32(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--out', default=str(Path(__file__).resolve().parent / 'sample'))
    out = Path(p.parse_args(argv).out)
    station(out / 'Output_Stations' / 'M1.dat')
    h = np.arange(1, 1441) / 60.0
    rng = np.random.default_rng(2021)
    gauge = storm(h, 32.0, 7.0, 1.5)
    gauge[(h > 14.0) & (h < 18.5)] = np.nan                             # a gap, as real gauges have
    previous = np.concatenate([[storm(0.0, 32.0, 7.0, 1.5)], gauge[:-1]])
    per_minute = gauge - previous                                        # the amount in each minute
    per_minute[np.isnan(previous) & ~np.isnan(gauge)] = 0.0              # the first minute after the gap: what fell in it is lost
    per_minute[np.isnan(gauge)] = -9999.0                                # ARM's missing value
    bucket = 150.0 + np.cumsum(np.where(per_minute > 0, per_minute, 0.0))
    bucket[np.isnan(gauge)] = -9999.0
    arm_file(out / 'ARM_pluvio' / 'gucwbpluvio2M1.a1.20211224.000000.nc', {'accum_nrt': per_minute, 'pluvio_bucket_nrt': bucket},
             'gucwbpluvio2M1.a1')
    arm_file(out / 'ARM_met' / 'gucmetM1.b1.20211224.000000.cdf',
             {'temp_mean': -6.0 + 5.0 * np.sin(2 * np.pi * (h - 9.5) / 24.0) + rng.normal(0, 0.2, h.size),
              'wspd_vec_mean': np.clip(3.0 + 2.0 * np.exp(-((h - 8.0) / 3.0) ** 2) + rng.normal(0, 0.4, h.size), 0, None)},
             'gucmetM1.b1')
    print(f'wrote the constructed sample under {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
