"""Whether an ensemble has converged as batches of runs are added, judged on Taylor diagrams.

One diagram per (variable, observational data source). For each batch the runs so far give a Taylor point for the ensemble mean and one for
each level of each axis (an axis is whatever the runs vary: a scheme, a forcing, a terrain source). Between batches each shared point moves
by some distance on the normalised Taylor plane. A diagram has settled when, in each of the last two batches, no point moved by the tolerance
or more, no new point appeared and the axis leading the spread (largest main-effect share, eta squared) stayed the same. The readout stops
when every diagram has settled, at the cap, or when the batches run out, and names the slowest diagram.

The series come from the caller: for an ERF station file, read_station and model_column in .plotting give the values of a variable at the
station times. The tolerance and cap have no default.
"""
import math

from .plotting import taylor_stats

MEAN = 'ensemble mean'


class ConvergenceError(ValueError):
    def __init__(self, code, message):
        super().__init__(f'{code}: {message}')
        self.code = code


def taylor_point(model, obs):
    """taylor_stats of one series against the observations, with its place on the normalised Taylor plane (x = ratio * r, y = ratio * sqrt(1 - r^2))."""
    s = taylor_stats(model, obs)
    r = max(-1.0, min(1.0, s['correlation']))
    return dict(s, x=s['std_ratio'] * r, y=s['std_ratio'] * math.sqrt(1.0 - r * r))


def _mean(xs):
    return sum(xs) / len(xs)


def ensemble_points(series, obs, levels, runs):
    """({label: Taylor point}, number of times used) for the ensemble mean of `runs` and for the mean over each 'axis=level' group.
    series: {run: {time: value}}; obs: {time: value}; levels: {run: {axis: level}}. Only times every run and the observations have are used."""
    times = sorted(set(obs).intersection(*(set(series[r]) for r in runs)))
    if len(times) < 2:
        raise ConvergenceError('no_common_times', f'{len(times)} times in common between the observations and the runs')
    groups = {MEAN: list(runs)}
    for r in runs:
        for axis, level in levels[r].items():
            groups.setdefault(f'{axis}={level}', []).append(r)
    ref = [obs[t] for t in times]
    points = {}
    for label, members in groups.items():
        points[label] = dict(taylor_point([_mean([series[r][t] for r in members]) for t in times], ref), n_runs=len(members))
    return points, len(times)


def spread_shares(values, levels):
    """{axis: main-effect share of the between-run variance of `values` ({run: value})}, eta squared."""
    runs = list(values)
    m = _mean([values[r] for r in runs])
    total = sum((values[r] - m) ** 2 for r in runs)
    axes = sorted({a for r in runs for a in levels[r]})
    out = {}
    for axis in axes:
        groups = {}
        for r in runs:
            groups.setdefault(levels[r].get(axis), []).append(values[r])
        between = sum(len(g) * (_mean(g) - m) ** 2 for g in groups.values())
        out[axis] = between / total if total > 0 else 0.0
    return out


def movement(before, after):
    """(largest shift of a point in both, its label, labels new in `after`), shifts measured on the Taylor plane. (None, None, new) if none is shared."""
    shifts = {k: math.hypot(p['x'] - before[k]['x'], p['y'] - before[k]['y']) for k, p in after.items() if k in before}
    new = sorted(set(after) - set(before))
    if not shifts:
        return None, None, new
    label = max(shifts, key=shifts.get)
    return shifts[label], label, new


def settled(entries, k, tolerance):
    """Whether one diagram has settled at batch index k (0-based): batches k and k-1 each moved less than the tolerance, with no new point and no
    change of leading axis. `entries` are that diagram's entries, batch by batch."""
    if k < 2:
        return False
    for x in (entries[k], entries[k - 1]):
        if x['moved_max'] is None or x['moved_max'] >= tolerance or x['new_points'] or x['leading_axis_changed']:
            return False
    return True


def batch_readout(batches, diagrams, levels, *, tolerance, cap):
    """The readout of an ensemble grown batch by batch.

    batches: [[run, ...], ...], the runs each batch adds (a run named again is counted once; a batch must add at least one new run).
    diagrams: {name: {'obs': {time: value}, 'series': {run: {time: value}}, 'aggregate': 'sum' or 'mean'}}; the aggregate turns a run's series
    into the one value its spread shares are computed on (a total for accumulated quantities, a mean otherwise).
    levels: {run: {axis: level}}.
    tolerance: the largest movement that still counts as settled is just below it (0 never settles). cap: the most batches to read.

    Returns {'tolerance', 'cap', 'batches': [{batch, n_runs, added, duplicates, diagrams: {name: entry}, all_converged}],
    'stop': {reason ('converged', 'cap' or 'no more runs'), batch, n_runs, slowest}}.
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not tolerance >= 0:
        raise ConvergenceError('bad_tolerance', f'{tolerance!r}: the tolerance must be a number, not negative')
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ConvergenceError('bad_cap', f'{cap!r}: the cap must be a whole number of batches, at least 1')
    for name, d in diagrams.items():
        if d.get('aggregate') not in ('sum', 'mean'):
            raise ConvergenceError('bad_aggregate', f"{name}: aggregate must be 'sum' or 'mean'")
    members, out, history = [], [], []
    stop = None
    for b, added in enumerate(batches, start=1):
        if b > cap:
            break
        duplicates = [r for r in added if r in members]
        fresh = list(dict.fromkeys(r for r in added if r not in members))
        if not fresh:
            raise ConvergenceError('no_new_run', f'batch {b} adds no new run: a batch that adds nothing cannot count toward convergence')
        for r in fresh:
            missing = [n for n, d in diagrams.items() if r not in d['series']] + ([] if r in levels else ['levels'])
            if missing:
                raise ConvergenceError('missing_run', f'run {r!r} has no entry in {", ".join(missing)}')
        members += fresh
        entry = dict(batch=b, n_runs=len(members), added=list(added), duplicates=duplicates, diagrams={})
        for name, d in diagrams.items():
            points, n_times = ensemble_points(d['series'], d['obs'], levels, members)
            agg = sum if d['aggregate'] == 'sum' else _mean
            shares = spread_shares({r: agg(list(d['series'][r].values())) for r in members}, levels)
            leading = max(shares, key=shares.get) if shares else None
            before = out[-1]['diagrams'][name] if out else None
            if before is None:
                moved, most, new, changed = None, None, [], False
            else:
                moved, most, new = movement(before['points'], points)
                changed = leading != before['leading_axis']
            entry['diagrams'][name] = dict(n_times=n_times, points=points, moved_max=moved, moved_most=most, new_points=new, shares=shares,
                                           leading_axis=leading, leading_axis_changed=changed)
        history.append(entry['diagrams'])
        for name, x in entry['diagrams'].items():
            x['converged'] = settled([h[name] for h in history], b - 1, tolerance)
        entry['all_converged'] = all(x['converged'] for x in entry['diagrams'].values())
        out.append(entry)
        if entry['all_converged']:
            stop = 'converged'
            break
        if b == cap:
            stop = 'cap'
            break
    if not out:
        raise ConvergenceError('no_new_run', 'no batch given')
    last = out[-1]
    unsettled = {n: x for n, x in last['diagrams'].items() if not x['converged']} or last['diagrams']
    slowest = max(unsettled, key=lambda n: math.inf if unsettled[n]['moved_max'] is None else unsettled[n]['moved_max'])
    return dict(tolerance=tolerance, cap=cap, batches=out,
                stop=dict(reason=stop or 'no more runs', batch=last['batch'], n_runs=last['n_runs'], slowest=slowest))
