"""Whether an ensemble has converged as batches of runs are added, judged on Taylor diagrams.

One diagram per (variable, observational data source). For each batch the runs so far give a Taylor point for the ensemble mean and one for
each level of each axis (an axis is whatever the runs vary: a scheme, a forcing, a terrain source). Between batches each shared point moves
by some distance on the normalised Taylor plane. A diagram has settled when, in each of the last two batches, no point moved by the tolerance
or more, no new point appeared, no time dropped out of the common times (a new run with a missing sample moves every point) and the axis
leading the spread (largest main-effect share, eta squared) stayed the same. The readout stops
when every diagram has settled, at the cap, or when the batches run out, and names the slowest diagram.

The series come from the caller: for an ERF station file, read_station and model_column in .plotting give the values of a variable at the
station times. The tolerance and cap have no default.

For ERF ensembles, ensemble_axes reads the axes and each run's levels from its inputs keys (read_inputs), naming the microphysics, boundary-layer
and land axes; factorial_members and write_member_inputs lay out the members of a microphysics and boundary-layer ensemble as inputs files.
The two halves share a module because they describe one ensemble: the members written here are read back by ensemble_axes for the levels
batch_readout needs. The generic half imports nothing ERF-specific; the ERF half imports erftools.inputs, erftools.erfparms and erftools.provenance only when called.
"""
import math
import os
import warnings
from pathlib import Path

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


def _finite(v):
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def common_times(series, obs, runs):
    """The sorted times at which the observations and every one of `runs` have a finite value: a missing sample (NaN, as plotting's
    readers leave it) counts as not had."""
    have = [{t for t, v in s.items() if _finite(v)} for s in (obs, *(series[r] for r in runs))]
    return sorted(set.intersection(*have))


def ensemble_points(series, obs, levels, runs):
    """({label: Taylor point}, number of times used) for the ensemble mean of `runs` and for the mean over each 'axis=level' group.
    series: {run: {time: value}}; obs: {time: value}; levels: {run: {axis: level}}. Only times every run and the observations have, with
    finite values, are used (common_times)."""
    times = common_times(series, obs, runs)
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


NO_SPREAD = 1e-20         # a spread whose square is at most this fraction of the values' own is agreement: runs that differ by about one
                          # part in 1e10 or less (rounding, nondeterministic sums) explain nothing, and shares of it would be noise over noise


def spread_shares(values, levels):
    """{axis: main-effect share of the between-run variance of `values` ({run: value})}, eta squared. Every share is 0 when the runs agree to
    within NO_SPREAD: the shares of a spread that is only rounding would be noise divided by noise, and could take any value."""
    runs = list(values)
    m = _mean([values[r] for r in runs])
    total = sum((values[r] - m) ** 2 for r in runs)
    if total <= NO_SPREAD * sum(values[r] ** 2 for r in runs):
        total = 0.0
    axes = sorted({a for r in runs for a in levels[r]})
    out = {}
    for axis in axes:
        groups = {}
        for r in runs:
            groups.setdefault(levels[r].get(axis), []).append(values[r])
        between = sum(len(g) * (_mean(g) - m) ** 2 for g in groups.values())
        out[axis] = between / total if total > 0 else 0.0
    return out


NO_SHARE = 1e-12          # a share at or below this is rounding noise: ordinary float data never gives an exact 0


def leading_axis(shares, previous, margin):
    """The axis leading the spread: None if no axis explains any of it (every share at most NO_SHARE, as when the runs agree); else the largest
    share, except that the previous leader keeps the lead unless another axis's share passes its own by more than `margin`, so a near-tie does
    not swap the lead between batches by noise. A previous leader whose share is at most NO_SHARE does not keep it. An exact tie keeps the
    previous leader, and with no previous leader goes to the first axis alphabetically."""
    if not shares or max(shares.values()) <= NO_SHARE:
        return None
    top = max(sorted(shares), key=shares.get)
    if previous in shares and shares[previous] > NO_SHARE and shares[top] - shares[previous] <= margin:
        return previous
    return top


def movement(before, after):
    """(largest shift of a point in both, its label, labels new in `after`), shifts measured on the Taylor plane. (None, None, new) if none is shared."""
    shifts = {k: math.hypot(p['x'] - before[k]['x'], p['y'] - before[k]['y']) for k, p in after.items() if k in before}
    new = sorted(set(after) - set(before))
    if not shifts:
        return None, None, new
    label = max(shifts, key=shifts.get)
    return shifts[label], label, new


def settled(entries, k, tolerance):
    """Whether one diagram has settled at batch index k (0-based): batches k and k-1 each moved less than the tolerance, with no new point, no
    dropped common time and no change of leading axis. A movement that is not a finite number never counts as settled. `entries` are that
    diagram's entries, batch by batch."""
    if k < 2:
        return False
    for x in (entries[k], entries[k - 1]):
        moved = x['moved_max']
        if (moved is None or not _finite(moved) or moved >= tolerance or x['new_points'] or x.get('times_dropped')
                or x['leading_axis_changed']):
            return False
    return True


# ---- ERF ensembles: axes from inputs keys, members as inputs files -----------------------------------------------------------------------------

ERF_AXES = {'erf.moisture_model': 'microphysics', 'erf.pbl_type': 'boundary_layer', 'erf.land_surface_model': 'land'}
UNSET = '<unset>'


def read_inputs(path):
    """{key: value} of an ERF inputs file, read with erftools' parser (erftools.inputs.parse_input), which reads it as ERF does in all but the
    few forms its docstring lists: a '#' inside double quotes is kept, the files named by FILE = <name> are read in, and a key set twice
    where ERF would abort raises ValueError. A list value is joined with single spaces."""
    from erftools.inputs import parse_input
    pp = parse_input(path)
    return {k: ' '.join(v) if isinstance(v, list) else v for k, v in pp.items()}


def _value(keys, k, known):
    v = str(keys[k]) if k in keys else UNSET
    return v.lower() if k in known else v


def ensemble_axes(runs, known=ERF_AXES):
    """(axes, identifiers, levels) of runs given as {run: {inputs key: value}}.

    A key whose value varies across the runs is an axis. Keys that split the runs the same way are one axis: a known key (ERF_AXES, by default
    microphysics, boundary layer and land) names it, else the first key alphabetically, and the others are listed as folded. An unknown key that
    differs in every run (more than two runs) is an identifier, such as an output name, not an axis; a known key never is, since one run per
    scheme is a fresh first batch. The known keys' values are compared lower-cased, as ERF reads them case-insensitively; other values as written.
    axes: {name: {'key', 'folded'}}; levels: {run: {axis name: value (lower-cased for a known key), or '<unset>'}}.

    Call it on the whole ensemble, every run of every batch, not on the runs so far: with two runs every key that varies splits them the same
    way, so all of them fold into one axis, and an identifier is told from an axis only with more than two runs.
    """
    names = list(runs)
    keys = sorted({k for r in names for k in runs[r]})
    parts, identifiers = {}, []
    for k in keys:
        vals = [_value(runs[r], k, known) for r in names]
        if len(set(vals)) < 2:
            continue
        if k not in known and len(names) > 2 and len(set(vals)) == len(names):
            identifiers.append(k)
            continue
        first = {}
        parts.setdefault(tuple(first.setdefault(v, len(first)) for v in vals), []).append(k)
    axes = {}
    for group in parts.values():
        lead = next((k for k in known if k in group), group[0])
        axes[known.get(lead, lead)] = dict(key=lead, folded=[k for k in group if k != lead])
    levels = {r: {a: _value(runs[r], ax['key'], known) for a, ax in axes.items()} for r in names}
    return axes, identifiers, levels


def factorial_members(choices):
    """{member name: {key: value}}, every combination of `choices` ({inputs key: [values]}); the name joins the lower-cased values with '_'.
    Microphysics schemes are checked against erftools.erfparms.moisture_models. Choices that would give two combinations one name (values
    differing only in case, or underscores that line up, as in ['x_y', 'x'] with ['z', 'y_z']) are refused."""
    from itertools import product
    from erftools.erfparms import moisture_models
    for k, vals in choices.items():
        if len(set(vals)) < 2:
            raise ConvergenceError('one_choice', f'{k}: an axis needs at least two choices, got {vals!r}')
        if k == 'erf.moisture_model':
            bad = [v for v in vals if v.lower() not in moisture_models]
            if bad:
                raise ConvergenceError('unknown_scheme', f"{k}: {', '.join(bad)} not among ERF's moisture models")
    keys = list(choices)
    members = {}
    for combo in product(*(choices[k] for k in keys)):
        name = '_'.join(str(v).lower() for v in combo)
        if name in members:
            raise ConvergenceError('duplicate_member', f'{name}: {members[name]} and {dict(zip(keys, combo))} would share this member name')
        members[name] = dict(zip(keys, combo))
    return members


def _code(line):
    """(the line up to a '#' outside double quotes, whether a comment was cut there)."""
    quoted = False
    for i, ch in enumerate(line):
        if ch == '"':
            quoted = not quoted
        elif ch == '#' and not quoted:
            return line[:i], True
    return line, False


def _live_key(line):
    """The key a line sets, or None: text after '#' is a comment, so a commented-out key or a '=' inside a comment sets nothing, and neither
    does a '=' inside double quotes."""
    code, quoted = _code(line)[0], False
    for i, ch in enumerate(code):
        if ch == '"':
            quoted = not quoted
        elif ch == '=' and not quoted:
            return code[:i].strip() or None
    return None


def _goes_on(line):
    """Whether ERF reads the next line as part of this line's definition (AMReX ParmParse does not count this line break): the line ends in
    a backslash standing between tokens (after a space, '=', a closing quote or a closing bracket), or it ends in a comment, whose line break
    AMReX consumes. A backslash attached to a value is part of that value."""
    line = line.rstrip('\r')
    return _code(line)[1] or (line.endswith('\\') and (len(line) == 1 or line[-2] in ' \t=")]}'))


def _text(v):
    return ' '.join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)


def write_member_inputs(base, members, outdir):
    """Write <outdir>/<member>/inputs for each member: the base inputs file with each of the member's keys set (its definition replaced by one
    line, or added at the end if the base lacks it). A list or tuple value is written space-separated. Refused before anything is written: a
    member name that is empty, holds '/' or starts with '.', and a base that sets one of the replaced keys more than once (ERF aborts on
    duplicate keys), and a base with a double-quoted value that runs across lines (legal in AMReX, but this writer reads line by line).
    Refuses to overwrite a member file, also before anything is written (FileExistsError naming every member whose file, or a file where its
    folder goes, is already there), so a refusal leaves no partial set. Returns {member: path}.

    A replaced definition runs over the lines ERF reads as part of it: after a line ending in a backslash or in a comment, the next line
    that holds values and no `key =`; comment-only lines in between neither end it nor count, and go with it only if more values follow.
    A blank line or the next `key =` ends it.

    A member whose inputs name erftools' provenance file (erf.job_info_extra = erftools_provenance.txt, as ERFInputs.write
    adds) gets its own copy in its folder, where ERF looks for it: the erftools commit and preparation record, then the member's
    name and overrides. Any other erf.job_info_extra file is read from the member's folder too; it is not copied, and a warning
    says so.

    One line per key is assumed: a base line holding two definitions (`a = 1 b = 2`, legal in AMReX) is not split, so overriding its second key
    appends that key a second time. Continuation lines are dropped with a replaced key, judged a little more leniently than ERF reads them: a
    backslash followed by a comment counts as a continuation here, where ERF refuses the base file. The files written never hold that pattern.
    """
    lines = Path(base).read_text().splitlines()
    for name in members:
        if not name or '/' in name or '\\' in name or name.startswith('.'):
            raise ConvergenceError('bad_member_name', f'{name!r}: a member name must be one plain folder name')
    open_quote = [i + 1 for i, line in enumerate(lines) if _code(line)[0].count('"') % 2]
    if open_quote:
        raise ConvergenceError('quote_across_lines', f'{Path(base).name} line {open_quote[0]}: a double-quoted value that runs onto the next '
                                                     'line, which this writer does not follow')
    live = [_live_key(line) for line in lines]
    wanted = {k for overrides in members.values() for k in overrides}
    twice = sorted(k for k in wanted if live.count(k) > 1)
    if twice:
        raise ConvergenceError('duplicate_key', f"{Path(base).name} sets {', '.join(twice)} more than once")
    taken = sorted(name for name in members if (Path(outdir) / name / 'inputs').exists()
                   or ((Path(outdir) / name).exists() and not (Path(outdir) / name).is_dir()))
    if taken:                                              # all or nothing: no member is written when any one's file or folder is taken
        raise FileExistsError(f"{', '.join(taken)}: a member's inputs file, or a file where its folder goes, is already in {outdir}")
    extra_key = 'erf.job_info_extra'
    base_extra = next((_code(line)[0].split('=', 1)[1].split()[0].strip('"') for line, key in zip(lines, live)
                       if key == extra_key and _code(line)[0].split('=', 1)[1].split()), None)
    out = {}
    for name, overrides in members.items():
        text, held, skipping, done = [], [], False, set()
        for line, key in zip(lines, live):
            if skipping:                                   # inside a replaced definition
                code, comment = _code(line)
                if key is None and code.strip():           # more of its values: dropped, with any comment lines held before them
                    held, skipping = [], _goes_on(line)
                    continue
                if key is None and comment:                # a comment-only line: held until we know whether values follow
                    held.append(line)
                    continue
                text += held                               # a blank line or the next key ends it
                held, skipping = [], False
            if key in overrides:
                text.append(f'{key} = {_text(overrides[key])}')
                done.add(key)
                skipping = _goes_on(line)
            else:
                text.append(line)
        text += held
        text += [f'{k} = {_text(v)}' for k, v in overrides.items() if k not in done]
        p = Path(outdir) / name / 'inputs'
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, 'x') as f:
            f.write('\n'.join(text) + '\n')
        _member_extra(p.parent, name, overrides, _text(overrides[extra_key]) if extra_key in overrides else base_extra)
        out[name] = p
    return out


def _member_extra(folder, name, overrides, extra):
    """The erf.job_info_extra file of one member, which ERF reads from the member's folder: erftools' provenance file is
    written there, with the member's name and overrides after the record; another file is not copied, and a warning says so."""
    from erftools import provenance
    if extra is None:
        return
    if os.path.normpath(extra) == provenance.PROVENANCE_FILE:
        provenance.write_provenance_file(folder, extra_lines=[f'erftools member: {name}'] + [
            f'erftools member override {k}: {_text(v)}' for k, v in overrides.items()])
    elif not os.path.isabs(extra):
        warnings.warn(f'{name}: erf.job_info_extra = {extra} is read from the member folder {folder}, and write_member_inputs '
                      'does not copy it there')


AGGREGATES = {'sum': sum, 'total': lambda xs: xs[-1] - xs[0], 'mean': _mean}     # each over a run's values at the common times, in time order


def batch_readout(batches, diagrams, levels, *, tolerance, cap, lead_margin=0.0):
    """The readout of an ensemble grown batch by batch.

    batches: [[run, ...], ...], the runs each batch adds (a run named again is counted once; a batch must add at least one new run).
    diagrams: {name: {'obs': {time: value}, 'series': {run: {time: value}}, 'aggregate': 'sum', 'total' or 'mean'}}; the aggregate turns a
    run's series, over the same common times as the Taylor points, into the one value its spread shares are computed on: 'sum' adds amounts
    over intervals, 'total' takes the last minus the first value of an accumulated (cumulative) series, such as plotting.model_column gives
    for precipitation, and 'mean' averages anything else.
    levels: {run: {axis: level}}.
    tolerance: the largest movement that still counts as settled is just below it (0 never settles). cap: the most batches to read.
    lead_margin: how far another axis's share must pass the leading axis's before the lead moves (leading_axis); 0, the default, moves it on
    any larger share. Each entry reports the leading axis (None while no axis explains any spread), the runner-up and lead_gap, the leader's
    share minus the runner-up's (negative when the margin holds the lead against a larger share), and times_dropped, the common times lost
    since the last batch. The lead is compared with the last batch that had one: a different leader after a gap is a change; losing the lead
    is a change once, in the first batch with no leader, so a diagram whose runs come to agree can still settle; the first leader of all is
    not a change.

    Returns {'tolerance', 'cap', 'batches': [{batch, n_runs, added, duplicates, diagrams: {name: entry}, all_converged}],
    'stop': {reason ('converged', 'cap' or 'no more runs'), batch, n_runs, slowest}}.
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not tolerance >= 0:
        raise ConvergenceError('bad_tolerance', f'{tolerance!r}: the tolerance must be a number, not negative')
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ConvergenceError('bad_cap', f'{cap!r}: the cap must be a whole number of batches, at least 1')
    if isinstance(lead_margin, bool) or not isinstance(lead_margin, (int, float)) or not 0 <= lead_margin < 1:
        raise ConvergenceError('bad_lead_margin', f'{lead_margin!r}: the lead margin must be a share, at least 0 and below 1')
    for name, d in diagrams.items():
        if d.get('aggregate') not in AGGREGATES:
            raise ConvergenceError('bad_aggregate', f"{name}: aggregate must be 'sum', 'total' or 'mean'")
    members, out, history, last_leader = [], [], [], {}
    stop = None
    for b, added in enumerate(batches, start=1):                        # the loop ends at the cap below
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
            times, agg = common_times(d['series'], d['obs'], members), AGGREGATES[d['aggregate']]
            shares = spread_shares({r: agg([d['series'][r][t] for t in times]) for r in members}, levels)
            before = out[-1]['diagrams'][name] if out else None
            previous = last_leader.get(name)                 # the last leader, carried through batches with no spread
            leading = leading_axis(shares, previous, lead_margin)
            if leading is not None:
                last_leader[name] = leading
            others = [s for a, s in shares.items() if a != leading]
            runner_up = max((a for a in sorted(shares) if a != leading), key=shares.get, default=None) if leading else None
            gap = shares[leading] - max(others, default=0.0) if leading else None
            if before is None:
                moved, most, new, changed, dropped = None, None, [], False, 0
            else:
                moved, most, new = movement(before['points'], points)
                if leading is None:                          # losing the lead is a change once: later batches with no spread are not
                    changed = before['leading_axis'] is not None
                else:                                        # a different leader from the last one is; the very first leader is not
                    changed = previous is not None and leading != previous
                dropped = before['n_times'] - n_times        # a new run lacking a sample shrinks every series' common times: every point moves
            entry['diagrams'][name] = dict(n_times=n_times, times_dropped=dropped, points=points, moved_max=moved, moved_most=most,
                                           new_points=new, shares=shares, leading_axis=leading, runner_up=runner_up, lead_gap=gap,
                                           leading_axis_changed=changed)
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
