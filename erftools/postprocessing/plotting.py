"""Plots of ERF output, alone or beside observations: a station series against an ARM surface station, a Taylor diagram of
several such pairs, and a horizontal and a vertical slice of a plotfile.

Each plot writes a PNG and a JSON sidecar beside it. The sidecar holds the input files with their sha256, the station, the
variable, the heights and the key numbers. The key numbers are also printed in the title, because a reader (a person or a
model) reads printed numbers reliably and small plotted values poorly.

Station values that are ERF's fill (exact, or smeared by the station sampler) or outside a field's physical range are masked as
missing and counted in the sidecar. A field mostly masked is flagged in the title and caveats, never replaced by another field. A
wrong value that looks physical is not caught.

    python -m erftools.postprocessing.plotting station Station_M1.txt ARMData/ --variable precipitation --outdir Plots
    python -m erftools.postprocessing.plotting taylor --point Station_M1.txt ARMData/ temperature --outdir Plots
    python -m erftools.postprocessing.plotting slices plt03600 --variable theta --k 24 --j 100 --outdir Plots

The station and Taylor plots need matplotlib (erftools' dev extra). The slices also need yt, which erftools does not install,
because they read the plotfile through erftools.postprocessing.Plotfile. Worked examples: notebooks/arm_comparison/.
"""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PAIR_WINDOW_S = 150
COLUMN = re.compile(r'^# column (\d+): (\w+)')
HEIGHT = re.compile(r', height=(-?\d+(?:\.\d+)?) m above local terrain')
SAMPLED = re.compile(r'below the first cell center, so sampled there, at height=(-?\d+(?:\.\d+)?) m')


class Variable:
    """One quantity to compare: the station fields that can give it, in order, and the ARM variable it is compared with.

    `model` lists the ERF station field names that give it (the first one the file has is used), or a pair of field names whose
    horizontal magnitude gives it. `obs_kind` says how the ARM variable is read: 'sample' (an instantaneous or averaged value), or
    'interval' (an amount over each sampling interval, summed into an accumulation)."""

    def __init__(self, label, unit, model, height, arm, arm_height, accumulate, obs_kind='sample', kelvin=False, caveats=()):
        self.label, self.unit, self.model, self.height = label, unit, model, height
        self.arm, self.arm_height, self.accumulate, self.obs_kind, self.kelvin = arm, arm_height, accumulate, obs_kind, kelvin
        self.caveats = dict(caveats)


# ERF's station field names are those of its 3-D plotfile variables and its 2-D diagnostics (Docs: Inputs, Station Time Series):
# temp is in kelvin; wind_speed is the horizontal speed, magvel the full 3-D speed; precip_total_accum is the 2-D diagnostic of
# the accumulated surface precipitation (liquid-water equivalent, kg/m^2 = mm), precip_accum the 3-D variable of the same total, and
# rain_accum rain only. A 2-D field has no height in the file.
VARIABLES = {
    'wind_speed_10m': Variable('10 m wind speed', 'm/s', ['wind_speed', ('u_east', 'v_north'), ('x_velocity', 'y_velocity'), 'magvel'], 10,
                               'wspd_vec_mean', 10, False,
                               caveats={'magvel': 'magvel is the 3-D speed, including the vertical velocity, not the horizontal wind'}),
    'temperature': Variable('air temperature', 'degC', ['temperature_2m', 'temp'], 10, 'temp_mean', 2, False, kelvin=True),
    # ARM's Pluvio accum_nrt is the precipitation over each sampling interval, so it is summed. The gauge's bucket content,
    # pluvio_bucket_nrt, is the other choice (--arm-variable): already cumulative, but it drops when the bucket is emptied.
    'precipitation': Variable('accumulated precipitation', 'mm', ['precip_total_accum', 'precip_accum', 'rain_accum'], 10,
                              'accum_nrt', None, True, obs_kind='interval',
                              caveats={'precip_accum': 'precip_accum is a surface accumulation that the station samples at its height',
                                       'rain_accum': 'rain_accum is rain only: in the cold season it misses snow and graupel'}),
}
# A 2-D field whose name gives its height (ERF's 2-D diagnostics carry no height in the station header).
FIELD_HEIGHT = {'temperature_2m': 2}
MISSING = -999.0          # what ERF writes for a 2-D diagnostic it cannot compute here, and for wind_dir when calm
# A backstop for station files written before erf-model/ERF#4388 (merged 2026-10-23), whose station sampler interpolated a 2-D fill with
# valid neighbours, so it arrived as, e.g., -998.67; since #4388 the sampler skips missing neighbours.
FILL_BAND = 2.0
# Physical ranges of ERF station fields, in the file's units (K, m/s, mm); a value outside is masked as missing. None: no bound.
PLAUSIBLE = {'temp': (180.0, 340.0), 'temperature_2m': (180.0, 340.0),
             'wind_speed': (0.0, 100.0), 'magvel': (0.0, 100.0),
             'u_east': (-100.0, 100.0), 'v_north': (-100.0, 100.0), 'x_velocity': (-100.0, 100.0), 'y_velocity': (-100.0, 100.0),
             # an accumulation can sit a hair below zero from interpolation or round-off: that is kept, not a hole in the series
             'precip_total_accum': (-1e-6, None), 'precip_accum': (-1e-6, None), 'rain_accum': (-1e-6, None)}
MOSTLY = 0.5              # a column with more than this share masked is flagged


def bounds_text(lo, hi):
    """A physical range in words: '180..340', 'at least 0', 'at most 100', or None for no range."""
    if lo is not None and hi is not None:
        return f'{lo:g}..{hi:g}'
    if lo is not None:
        return f'at least {lo:g}'
    if hi is not None:
        return f'at most {hi:g}'
    return None


def outside_text(lo, hi):
    """How a value fails the range: 'outside 180..340', 'below 0', 'above 100', or None for no range."""
    if lo is not None and hi is not None:
        return f'outside {lo:g}..{hi:g}'
    if lo is not None:
        return f'below {lo:g}'
    if hi is not None:
        return f'above {hi:g}'
    return None


MASKING = (f'Masked as missing: ERF\'s fill value {MISSING:g} (and values within {FILL_BAND:g} of it, where the station sampler mixed it '
           'with valid cells), and values outside each field\'s physical range ('
           + '; '.join(f'{k} {bounds_text(lo, hi)}' for k, (lo, hi) in PLAUSIBLE.items())
           + f'). Only values within {FILL_BAND:g} of {MISSING:g} count as fill: a fill mixed in with more weight (half {MISSING:g} and half '
           '280 K arrives as about -360) is counted as out of range, and a column of those is an ERF output to check, not a field to fall '
           'through. A wrong value that looks physical, such as a uniformly cold 2 m temperature, is not detected.')
ARM_KINDS = {'accum_nrt': 'interval', 'pluvio_bucket_nrt': 'sample', 'tbrg_precip_total_corr': 'interval'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_station(path):
    """An ERF station file: its station name, times (s since the epoch, from the UTC column) and columns keyed by (field, height
    above terrain in m; None for a 2-D field). A column ERF marks NOT AVAILABLE is left out.

    Values that are ERF's fill (within FILL_BAND of MISSING) or outside the field's PLAUSIBLE range are set to NaN, and counted in
    'masked': {(field, height): {'fill', 'out_of_range', 'n'}}. Only values within 2 of -999 count as fill: a fill the station sampler mixed
    with more weight (about -360 for half -999 and half 280 K) is counted as out of range when it leaves the field's range, and is not masked
    at all for a field with no range."""
    lines = Path(path).read_text().splitlines()
    head = [line for line in lines if line.startswith('#')]
    if not any(line.startswith('# format: erf-station-v1') for line in head):
        raise ValueError(f'{path}: not an ERF station file (no "# format: erf-station-v1" line)')
    name = next(line.split(':', 1)[1].strip() for line in head if line.startswith('# station:'))
    index, utc, sampled = {}, None, {}
    for line in head:
        m = COLUMN.match(line)
        if not m:
            continue
        if m.group(2) == 'UTC':
            utc = int(m.group(1)) - 1
        elif m.group(2) != 'time' and 'NOT AVAILABLE' not in line:
            hm = HEIGHT.search(line)
            h = float(hm.group(1)) if hm else None
            key = (m.group(2), int(h) if h is not None and h.is_integer() else h)
            index[key] = int(m.group(1)) - 1
            low = SAMPLED.search(line)
            if low:                    # ERF samples a height below the first cell centre at that centre, and says so in the header
                sampled[key] = float(low.group(1))
    if utc is None:
        raise ValueError(f'{path}: no UTC timestamp column (set the station timestamp option in the ERF inputs)')
    rows = [line.split() for line in lines if line.strip() and not line.startswith('#')]
    time = np.array([datetime.fromisoformat(r[utc]).replace(tzinfo=timezone.utc).timestamp() for r in rows])
    cols = {k: np.array([float(r[i]) for r in rows]) for k, i in index.items()}
    masked = {}
    for key, values in cols.items():
        fill = np.abs(values - MISSING) <= FILL_BAND
        lo, hi = PLAUSIBLE.get(key[0], (None, None))
        out = np.zeros(len(values), bool)
        if lo is not None:
            out |= values < lo
        if hi is not None:
            out |= values > hi
        out &= ~fill
        values[fill | out] = np.nan
        masked[key] = {'fill': int(fill.sum()), 'out_of_range': int(out.sum()), 'n': int(len(values))}
    return {'station': name, 'time': time, 'columns': cols, 'sampled_heights': sampled, 'masked': masked}


def model_column(station, variable):
    """(values, the field or fields used, its height in m or None for a 2-D field) of `variable` from the station's columns: the
    first of its field names the file has."""
    v = VARIABLES[variable]
    cols = station['columns']
    for field in v.model:
        if isinstance(field, tuple):
            if all((f, v.height) in cols for f in field):
                speed = np.hypot(*(cols[(f, v.height)] for f in field))
                if np.isfinite(speed).any():   # an all-missing pair falls through to the next candidate
                    return speed, '+'.join(field), v.height
                _refuse_implausible(station, [(f, v.height) for f in field])
        else:
            for key in ((field, v.height), (field, None)):              # (field, None): a 2-D diagnostic, one value, no height
                if key in cols and np.isfinite(cols[key].astype(float)).any():
                    return cols[key].astype(float), field, v.height if key[1] is not None else FIELD_HEIGHT.get(field)
            _refuse_implausible(station, [(field, v.height), (field, None)])
    names = ', '.join('+'.join(f) if isinstance(f, tuple) else f for f in v.model)
    raise KeyError(f"the station file has none of {names} at {v.height} m; add one to the station's field list")


def _refuse_implausible(station, keys):
    """An all-missing column falls through to the next field only when ERF wrote it as fill (the field is not available here). One with
    values outside the physical range is an ERF output to look at, not to replace silently."""
    for key in keys:
        m = station.get('masked', {}).get(key)
        if m and m['out_of_range']:
            lo, hi = PLAUSIBLE[key[0]]
            raise ValueError(f"{key[0]}: all {m['n']} values are fill or outside its physical range ({bounds_text(lo, hi)}): "
                             f"{m['out_of_range']} {outside_text(lo, hi)}; "
                             'it is not replaced by another field: check the ERF output')


def masked_counts(station, variable, field):
    """{station field: {'fill', 'out_of_range', 'n'}} for the field or fields `model_column` used."""
    v, out = VARIABLES[variable], {}
    for f in field.split('+'):
        key = next((k for k in ((f, v.height), (f, None)) if k in station.get('masked', {})), None)
        if key is not None:
            out[f] = station['masked'][key]
    return out


def mostly_masked(counts):
    """One warning per field with more than half its values masked."""
    out = []
    for f, c in counts.items():
        k = c['fill'] + c['out_of_range']
        if c['n'] and k > MOSTLY * c['n']:
            why = outside_text(*PLAUSIBLE.get(f, (None, None)))
            parts = f"{c['fill']} fill, {c['out_of_range']} {why}" if why else f"{c['fill']} fill; {f} has no physical range set"
            out.append(f"WARNING: {f}: {k} of {c['n']} values masked ({parts}); "
                       'the series is mostly missing and was not replaced by another field: check the ERF output')
    return out


def arm_series(ds, var):
    """(times in s since the epoch, values) of one ARM variable, with ARM's missing values (-9999) as NaN."""
    values = np.asarray(ds[var].values, dtype=float)
    values[values <= -9990] = np.nan
    times = np.asarray(ds['time'].values).astype('datetime64[ns]').astype(np.int64) / 1e9
    return times, values


def paired(station, arm_times, arm_values, variable, arm_variable=None):
    """Model and observed values at the model's times, in the variable's unit, and the field used.

    A sample variable is paired with the mean of the ARM samples within +/-150 s of each model time. An accumulation is paired by the
    interval-end rule: an ARM sample's stamp is the end of its interval, so the observed accumulation at a model time is the one up to
    the last stamp at or before it, within the window; interval amounts are summed first. Accumulations start from zero at the
    first paired time."""
    v = VARIABLES[variable]
    model, field, _ = model_column(station, variable)
    if v.kelvin:
        model = model - 273.15
    kind = ARM_KINDS.get(arm_variable or v.arm, v.obs_kind)
    values = arm_values
    if kind == 'interval':
        values = np.cumsum(np.where(np.isfinite(arm_values), arm_values, 0.0))
        values[~np.isfinite(arm_values)] = np.nan
    obs = np.full(len(station['time']), np.nan)
    for i, t in enumerate(station['time']):
        if v.accumulate:
            near = (arm_times > t - PAIR_WINDOW_S) & (arm_times <= t) & np.isfinite(values)
            if near.any():
                obs[i] = values[np.flatnonzero(near)[-1]]
        else:
            near = (arm_times >= t - PAIR_WINDOW_S) & (arm_times < t + PAIR_WINDOW_S) & np.isfinite(values)
            if near.any():
                obs[i] = values[near].mean()
    ok = np.isfinite(model) & np.isfinite(obs)
    t, model, obs = station['time'][ok], model[ok], obs[ok]
    if v.accumulate and len(t):
        model, obs = model - model[0], obs - obs[0]
    return t, model, obs, field


def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _outdir(outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def line_breaks(paired_times, model_times):
    """True where a model time lies strictly between a paired time and the previous one (an omitted observation); False first."""
    p = np.asarray(paired_times, float)
    m = np.sort(np.asarray(model_times, float))
    out = np.zeros(len(p), bool)
    if len(p) > 1:
        # a model time strictly inside (prev, cur) exists iff the count below cur exceeds the count up to prev
        out[1:] = np.searchsorted(m, p[1:], side='left') > np.searchsorted(m, p[:-1], side='right')
    return out


def station_series(station_file, arm_files, variable, outdir='.', run_id=None, arm_variable=None):
    """Plot an ERF station series against an ARM station: <outdir>/station_vs_arm_<station>_<variable>.png and its .json sidecar.
    Returns the sidecar record."""
    from erftools.observations.arm import read_arm                # the same ARM reader plot_arm uses
    if variable not in VARIABLES:
        raise ValueError(f'variable must be one of {", ".join(VARIABLES)}')
    v = VARIABLES[variable]
    arm_var = arm_variable or v.arm
    station = read_station(station_file)
    ds = read_arm(arm_files)
    if arm_var not in ds:
        raise KeyError(f'the ARM files have no {arm_var}')
    arm_t, arm_v = arm_series(ds, arm_var)
    t, model, obs, field = paired(station, arm_t, arm_v, variable, arm_var)
    if not len(t):
        raise ValueError(f'no model time has ARM data within {PAIR_WINDOW_S} s')
    diff = model - obs
    stats = {'n': int(len(t)), 'model_times': int(len(station['time'])), 'bias': float(diff.mean()),
             'rmse': float(np.sqrt((diff ** 2).mean())), 'model_max': float(model.max()), 'observed_max': float(obs.max())}
    if v.accumulate:
        stats.update(model_total=float(model[-1]), observed_total=float(obs[-1]))
    missing = 0
    if v.accumulate and ARM_KINDS.get(arm_var, v.obs_kind) == 'interval':
        # paired() sums a missing interval as zero, so say how many the totals treat as dry
        missing = int(((arm_t > t[0]) & (arm_t <= t[-1]) & ~np.isfinite(arm_v)).sum())
        stats['observed_missing_intervals'] = missing
    title = (f"{station['station']} {v.label}: bias {stats['bias']:+.4g} {v.unit}, RMSE {stats['rmse']:.4g} {v.unit}, n={stats['n']}\n"
             + (f"model total {stats['model_total']:.4g} {v.unit}, observed total {stats['observed_total']:.4g} {v.unit}" if v.accumulate else
                f"model max {stats['model_max']:.4g} {v.unit}, observed max {stats['observed_max']:.4g} {v.unit}"))
    _, _, model_h = model_column(station, variable)
    caveats = ["the model terrain height at the station can differ from the site's surface height"]
    if v.arm_height is not None and model_h is not None and v.arm_height != model_h:
        caveats.insert(0, f'height mismatch: model at {model_h} m above its terrain, ARM at {v.arm_height} m above ground')
    if field in v.caveats:
        caveats.insert(0, v.caveats[field])
    if missing:
        caveats.insert(0, f"{missing} of the gauge's intervals between the first and last paired times have no value; "
                          'they are counted as no precipitation')
    low = sorted({station.get('sampled_heights', {}).get((f, model_h)) for f in field.split('+')} - {None})
    if low:
        caveats.insert(0, f'requested {model_h} m is below the first cell centre: ERF sampled at {low[0]:g} m')
    masked = masked_counts(station, variable, field)
    warnings = mostly_masked(masked)
    caveats[:0] = warnings
    if warnings:
        title += '\n' + '; '.join(w.split(';')[0] for w in warnings)
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    hours = (t - t[0]) / 3600.0
    gap = line_breaks(t, station['time'])
    broken = lambda y: np.insert(y.astype(float), np.flatnonzero(gap), np.nan)  # noqa: E731  no line across a gap
    obs_label = f'ARM {arm_var}' + (f' ({v.arm_height} m)' if v.arm_height else '')
    # Name the height ERF really sampled when it differs from the requested one.
    if low:
        model_label = f'ERF {field} (sampled at {low[0]:g} m, requested {model_h} m)'
    else:
        model_label = f'ERF {field}' + (f' ({model_h} m)' if model_h is not None else '')
    ax.plot(broken(hours), broken(obs), color='black', label=obs_label)
    # The model's own series, from the first paired time on (an accumulation from zero there): it has no gaps, and its stretch
    # through a gauge gap is part of the comparison even though the statistics leave it out.
    full_t, full = station['time'], model_column(station, variable)[0] - (273.15 if v.kelvin else 0.0)
    keep = (full_t >= t[0]) & np.isfinite(full)
    full_t, full = full_t[keep], full[keep]
    if v.accumulate:
        full = full - full[0]
    ax.plot((full_t - t[0]) / 3600.0, full, color='tab:red', label=model_label)
    ax.set_xlabel(f'hours after {datetime.fromtimestamp(t[0], timezone.utc):%Y-%m-%d %H:%M} UTC')
    ax.set_ylabel(f'{v.label} [{v.unit}]')
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    png = _outdir(outdir) / f"station_vs_arm_{station['station']}_{variable}.png"
    fig.savefig(png, dpi=110, bbox_inches='tight')
    plt.close(fig)
    record = {'kind': 'station_vs_arm', 'run_id': run_id, 'station': station['station'], 'variable': variable, 'unit': v.unit,
              'model_field': field, 'arm_variable': arm_var, 'title': title, 'stats': stats,
              'heights': {'model_m': model_h, 'model_sampled_m': low[0] if low else model_h, 'observed_m': v.arm_height},
              'legend': {'observed': obs_label, 'model': model_label},
              'caveats': caveats, 'masked': masked, 'masking': MASKING,
              'pairing': ('interval end: the observed accumulation up to the last stamp at or before each model time, '
                          f'within {PAIR_WINDOW_S} s' if v.accumulate else f'observed mean within +/-{PAIR_WINDOW_S} s of each model time'),
              'inputs': [{'name': Path(f).name, 'sha256': sha256(f)} for f in [station_file, *arm_files]]}
    png.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def taylor_stats(model, obs):
    """The standard-deviation ratio, the correlation and the centred RMS difference normalised by the observed standard deviation
    (so the observed point is at radius 1, angle 0, and the distance to it is the centred RMS)."""
    model, obs = np.asarray(model, float), np.asarray(obs, float)
    so, sm = obs.std(), model.std()
    if so == 0:
        raise ValueError('the observed series is constant: no Taylor point')
    corr = float(np.corrcoef(model, obs)[0, 1]) if sm > 0 else 0.0
    crmse = float(np.sqrt((((model - model.mean()) - (obs - obs.mean())) ** 2).mean()))
    return {'std_ratio': float(sm / so), 'correlation': corr, 'centered_rmse': crmse / so, 'n': int(len(obs))}


def taylor(specs, outdir='.', run_id=None):
    """A Taylor diagram of [(station_file, [arm files], variable)], paired as station_series pairs them: <outdir>/taylor[_<run_id>].png
    and its .json sidecar. Returns the sidecar record."""
    from erftools.observations.arm import read_arm
    rows, inputs = [], {}
    for station_file, arm_files, variable in specs:
        st = read_station(station_file)
        t, model, obs, field = paired(st, *arm_series(read_arm(arm_files), VARIABLES[variable].arm), variable)
        if not len(t):
            # empty arrays give NaN standard deviations that would slip past the zero check in taylor_stats
            raise ValueError(f'no model time has ARM data within {PAIR_WINDOW_S} s ({Path(station_file).name}, {variable})')
        counts = masked_counts(st, variable, field)
        rows.append({'station': st['station'], 'variable': variable, 'model_field': field, **taylor_stats(model, obs), 'masked': counts,
                     'warnings': mostly_masked(counts)})
        for f in [station_file, *arm_files]:
            inputs[(Path(f).name, sha256(f))] = None      # keyed by both so same-named files with different contents stay separate
    title = 'Taylor diagram' + (f', run {run_id}' if run_id else '') + '\n' + '\n'.join(
        f"{i + 1}. {p['station']} {p['variable']}: R={p['correlation']:.2f}, sd ratio {p['std_ratio']:.2f}, "
        f"centred RMS {p['centered_rmse']:.2f} (n={p['n']})" + ''.join(f"; {w.split(';')[0]}" for w in p['warnings']) for i, p in enumerate(rows))
    plt = _pyplot()
    fig = plt.figure(figsize=(7.5, 7.5 + 0.25 * len(rows)))
    ax = fig.add_subplot(111, projection='polar')
    # a negative correlation needs the second quadrant, otherwise it would look better than it is
    angle_range = [0, 180] if any(p['correlation'] < 0 for p in rows) else [0, 90]
    ax.set_thetamin(angle_range[0])
    ax.set_thetamax(angle_range[1])
    ticks = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0)          # the angle is arccos(correlation)
    if angle_range[1] == 180:
        ticks = (-1.0, -0.8, -0.6, -0.4, -0.2) + ticks
    ax.set_thetagrids(np.degrees(np.arccos(ticks)), labels=[f'{c:g}' for c in ticks])
    ax.set_rlim(0, max(1.5, max(p['std_ratio'] for p in rows) * 1.15))
    ax.plot([0], [1.0], marker='*', markersize=14, color='black', label='observed (sd ratio 1, R 1)')
    for i, p in enumerate(rows):
        theta = float(np.arccos(np.clip(p['correlation'], -1.0, 1.0)))
        ax.plot([theta], [p['std_ratio']], marker='o', markersize=8, label=f"{p['station']} {p['variable']}")
        ax.annotate(str(i + 1), (theta, p['std_ratio']), textcoords='offset points', xytext=(5, 5), fontsize=8)
    fig.text(0.98, 0.02, 'radius: standard deviation ratio (model / observed); angle: correlation', ha='right', fontsize=8)
    ax.set_title(title, fontsize=8, loc='left')
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, -0.32), fontsize=7)
    fig.tight_layout()
    png = _outdir(outdir) / ('taylor' + (f'_{run_id}' if run_id else '') + '.png')
    fig.savefig(png, dpi=110, bbox_inches='tight')
    plt.close(fig)
    record = {'kind': 'taylor', 'run_id': run_id, 'title': title, 'angle_axis': 'correlation',
              'radius_axis': 'standard deviation ratio (model / observed)', 'points': rows,
              'inputs': [{'name': n, 'sha256': h} for n, h in inputs],
              'angle_range_deg': angle_range, 'masking': MASKING}
    png.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


# ERF's terrain-following geometry. An ERF plotfile's Header describes a uniform grid (dz = domain height / nz), which is what a
# generic AMReX reader assumes. With terrain or a stretched grid, ERF also writes the cell-centre height as the variable z_phys, and
# a nodal MultiFab Nu_nd (Level_0/Nu_nd_*) whose components amrexvec_nu_x, _y, _z are each node's displacement from that uniform
# grid: x and y are 0, and z is z_phys_nd - k*dz (ERF Source/IO/ERF_Plotfile.cpp, WriteMultiLevelPlotfileWithTerrain). The
# functions below take numpy arrays, whichever reader produced them, indexed (x, y, z) like AMReX's own arrays.

def node_heights(nu_z, dz):
    """Node heights above sea level (nx+1, ny+1, nz+1) from amrexvec_nu_z and the Header's uniform dz: k*dz + nu_z. Nothing is
    added for the domain's bottom: nu_z is z_phys_nd - k*dz, and z_phys_nd already includes geometry.prob_lo.
    k counts from 0 at the first node of the array, so pass level 0's full column and level 0's dz; a finer level or a sliced
    array needs its own dz and k offset."""
    nu_z = np.asarray(nu_z, float)
    return dz * np.arange(nu_z.shape[2])[None, None, :] + nu_z


def cell_heights(z_nodes):
    """Cell-centre heights (nx, ny, nz): the mean of each cell's eight corner nodes."""
    z = np.asarray(z_nodes, float)
    return 0.125 * sum(z[a:z.shape[0] - 1 + a, b:z.shape[1] - 1 + b, c:z.shape[2] - 1 + c]
                       for a in (0, 1) for b in (0, 1) for c in (0, 1))


def layer_thickness(z_nodes):
    """Each cell's thickness (nx, ny, nz), from the mean of its four corner columns: dz varies with k on a stretched grid."""
    z = np.asarray(z_nodes, float)
    columns = 0.25 * (z[:-1, :-1] + z[1:, :-1] + z[:-1, 1:] + z[1:, 1:])
    return np.diff(columns, axis=2)


def at_height(field, z_cells, height, ground=None):
    """field (nx, ny, nz) at one height, interpolated linearly in z along each column: above sea level, or above the ground when
    ground (node heights of the surface, (nx+1, ny+1)) is given. NaN where the height is below the lowest or above the highest
    cell centre of the column. Over terrain a constant-k level follows the ground; this does not."""
    field, z_cells = np.asarray(field, float), np.asarray(z_cells, float)
    target = np.full(field.shape[:2], float(height))
    if ground is not None:
        g = np.asarray(ground, float)
        target = target + 0.25 * (g[:-1, :-1] + g[1:, :-1] + g[:-1, 1:] + g[1:, 1:])
    out = np.full(field.shape[:2], np.nan)
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            out[i, j] = np.interp(target[i, j], z_cells[i, j], field[i, j], left=np.nan, right=np.nan)
    return out


def terrain_section(ax, field, z_nodes, x_nodes, j, physical=True, **kw):
    """Draw the vertical section of field (nx, ny, nz) along x at row j on ax: at physical height (the nodes between y-nodes j and
    j+1), or, with physical=False, by k index as a generic reader would. Returns the QuadMesh."""
    z = np.asarray(z_nodes, float)
    x = np.asarray(x_nodes, float)
    if physical:
        zs = 0.5 * (z[:, j, :] + z[:, j + 1, :])                   # (nx+1, nz+1)
    else:
        zs = np.arange(z.shape[2])[None, :] * np.ones(len(x))[:, None]
    xs = x[:, None] * np.ones(z.shape[2])[None, :]
    return ax.pcolormesh(xs.T, zs.T, np.asarray(field, float)[:, j, :].T, shading='flat', **kw)


class PlotfileCheckFailed(ValueError):
    """The values read do not match the minimum and maximum AMReX's writer recorded."""


def writer_minmax(plotfile, ncomp):
    """Per component, the minimum and maximum over all FABs of level 0, from the min and max blocks AMReX's writer puts in Cell_H."""
    lines = (Path(plotfile) / 'Level_0' / 'Cell_H').read_text().splitlines()
    blocks = [i for i, line in enumerate(lines) if re.fullmatch(r'\d+,\d+', line)]
    if len(blocks) != 2:
        raise PlotfileCheckFailed('Level_0/Cell_H has no min and max blocks')
    nfab = int(lines[blocks[0]].split(',')[0])
    rows = lambda b: np.array([[float(x) for x in lines[b + 1 + i].rstrip(',').split(',')] for i in range(nfab)])  # noqa: E731
    lo, hi = rows(blocks[0]), rows(blocks[1])
    if lo.shape != (nfab, ncomp):
        raise PlotfileCheckFailed(f'Level_0/Cell_H has {lo.shape[1]} components, the Header {ncomp}')
    return lo.min(axis=0), hi.max(axis=0)


def slices(plotfile, variable, outdir='.', k=None, j=None, run_id=None, check=True):
    """A horizontal (level k) and a vertical (row j) slice of one variable of level 0 of a plotfile, read through
    erftools.postprocessing.Plotfile (yt): <outdir>/slices_<variable>_<plotfile>.png and its .json sidecar. With check (the default),
    the field's minimum and maximum must equal the ones AMReX's writer recorded in Level_0/Cell_H, so a misread fails instead of
    plotting. Returns the sidecar record."""
    from erftools.postprocessing import Plotfile                # needs yt
    plotfile = Path(plotfile)
    head = (plotfile / 'Header').read_text().splitlines()
    finest = int(head[2 + int(head[1]) + 2])                    # version, ncomp, the names, dimension, time, then finest level
    if finest > 0:
        raise ValueError(f'{plotfile.name} is refined (finest level {finest}); slices reads unrefined plotfiles only, because '
                         'erftools.postprocessing.Plotfile masks the level-0 cells under finer grids')
    ds = Plotfile(str(plotfile)).to_xarray(level=0)
    if variable not in ds:
        raise KeyError(f'{plotfile.name} has no {variable} (it has {", ".join(sorted(ds.data_vars))})')
    da = ds[variable].isel(t=0) if 't' in ds[variable].dims else ds[variable]
    data = np.transpose(np.asarray(da.transpose('x', 'y', 'z').values, float), (2, 1, 0))     # (z, y, x)
    if check:
        names = (plotfile / 'Header').read_text().splitlines()
        ncomp = int(names[1])
        lo, hi = writer_minmax(plotfile, ncomp)
        c = names[2:2 + ncomp].index(variable)
        if not (np.isclose(data.min(), lo[c], rtol=0, atol=0) and np.isclose(data.max(), hi[c], rtol=0, atol=0)):
            raise PlotfileCheckFailed(f'{variable}: read min/max {data.min()!r}/{data.max()!r}, the writer recorded {lo[c]!r}/{hi[c]!r}')
    nz, ny, nx = data.shape
    k = nz // 2 if k is None else int(k)
    j = ny // 2 if j is None else int(j)
    if not (0 <= k < nz and 0 <= j < ny):
        raise IndexError(f'k must be in 0..{nz - 1} and j in 0..{ny - 1}')
    horiz, vert = data[k], data[:, j, :]
    time = float(ds['t'].values[0]) if 't' in ds.coords else float('nan')
    title = (f"{variable} at t={time:.0f} s" + (f', run {run_id}' if run_id else '') + f"\nhorizontal k={k}: min {horiz.min():.4g} "
             f"max {horiz.max():.4g}; vertical j={j}: min {vert.min():.4g} max {vert.max():.4g}")
    plt = _pyplot()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, arr, name, ylabel in ((a1, horiz, f'level k={k}', 'j'), (a2, vert, f'row j={j}', 'k')):
        im = ax.imshow(arr, origin='lower', aspect='auto', cmap='viridis')
        ax.set_title(name, fontsize=9)
        ax.set_xlabel('i')
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    png = _outdir(outdir) / f'slices_{variable}_{plotfile.name}.png'
    fig.savefig(png, dpi=110, bbox_inches='tight')
    plt.close(fig)
    files = ['Header', 'Level_0/Cell_H', *sorted(f'Level_0/{p.name}' for p in (plotfile / 'Level_0').glob('Cell_D_*'))]
    record = {'kind': 'plotfile_slices', 'run_id': run_id, 'variable': variable, 'title': title, 'plotfile': plotfile.name,
              'time_s': time, 'slice': {'k': k, 'j': j}, 'shape_zyx': [nz, ny, nx], 'writer_minmax_checked': bool(check),
              'horizontal': {'min': float(horiz.min()), 'max': float(horiz.max())},
              'vertical': {'min': float(vert.min()), 'max': float(vert.max())},
              'inputs': [{'name': f, 'sha256': sha256(plotfile / f)} for f in files]}
    png.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def main(argv=None):
    from erftools.observations.arm import find_files
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='kind', required=True)
    s = sub.add_parser('station', help='an ERF station series against an ARM station')
    s.add_argument('station_file')
    s.add_argument('arm_dir')
    s.add_argument('--variable', default='temperature', choices=sorted(VARIABLES))
    s.add_argument('--arm-variable', help='another ARM variable for the same quantity, e.g. pluvio_bucket_nrt')
    t = sub.add_parser('taylor', help='a Taylor diagram of several station series against ARM stations')
    t.add_argument('--point', nargs=3, action='append', required=True, metavar=('STATION_FILE', 'ARM_DIR', 'VARIABLE'))
    c = sub.add_parser('slices', help='a horizontal and a vertical slice of a plotfile (needs yt)')
    c.add_argument('plotfile')
    c.add_argument('--variable', required=True)
    c.add_argument('--k', type=int)
    c.add_argument('--j', type=int)
    c.add_argument('--no-check', action='store_true', help="skip the check against the writer's min and max")
    for q in (s, t, c):
        q.add_argument('--outdir', default='.')
        q.add_argument('--run-id')
    a = p.parse_args(argv)
    if a.kind == 'station':
        record = station_series(a.station_file, find_files(a.arm_dir), a.variable, a.outdir, a.run_id, a.arm_variable)
    elif a.kind == 'taylor':
        for _, _, v in a.point:
            if v not in VARIABLES:
                p.error(f'variable must be one of {", ".join(VARIABLES)}')
        record = taylor([(st, find_files(d), v) for st, d, v in a.point], a.outdir, a.run_id)
    else:
        record = slices(a.plotfile, a.variable, a.outdir, a.k, a.j, a.run_id, check=not a.no_check)
    print(record['title'].replace('\n', '; '))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
