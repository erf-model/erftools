"""Tests of erftools.postprocessing.convergence on synthetic ensembles: Taylor points of the ensemble mean and of each axis level, their
movement as batches of runs are added, the spread shares by axis, and the convergence test.

TDD: written before the module.

    python tests/postprocessing/test_convergence.py
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from erftools.postprocessing import convergence as cv

HOURS = list(range(24))


def obs():
    return {h: 1.0 + 0.5 * math.sin(h / 2) for h in HOURS}


def run(scale=1.0, phase=0.0):
    return {h: scale * (1.0 + 0.5 * math.sin((h + phase) / 2)) for h in HOURS}


SCHEMES = {'a': 0.8, 'b': 1.2, 'c': 1.0}
RUNS = {f'{s}_{p}': run(SCHEMES[s], 0.5 if p == 'y' else 0.0) for s in SCHEMES for p in ('x', 'y')}
LEVELS = {name: {'scheme': name.split('_')[0], 'boundary_layer': name.split('_')[1]} for name in RUNS}


def diagrams(series=None):
    return {'precipitation vs gauge': dict(obs=obs(), series=series or RUNS, aggregate='sum')}


class Points(unittest.TestCase):
    def test_a_run_identical_to_the_observations_sits_at_the_reference(self):
        p = cv.taylor_point(list(obs().values()), list(obs().values()))
        self.assertAlmostEqual(p['correlation'], 1.0)
        self.assertAlmostEqual(p['std_ratio'], 1.0)
        self.assertAlmostEqual(p['x'], 1.0)
        self.assertAlmostEqual(p['y'], 0.0, places=6)

    def test_the_point_is_placed_by_its_correlation_and_ratio(self):
        model = [2 * v for v in obs().values()]
        p = cv.taylor_point(model, list(obs().values()))
        self.assertAlmostEqual(p['x'], 2.0, places=6)

    def test_points_for_the_mean_and_each_level(self):
        pts, n = cv.ensemble_points(RUNS, obs(), LEVELS, list(RUNS))
        self.assertEqual(n, 24)
        self.assertEqual(set(pts), {'ensemble mean', 'scheme=a', 'scheme=b', 'scheme=c', 'boundary_layer=x', 'boundary_layer=y'})

    def test_only_common_times_are_used(self):
        o = obs()
        for h in (3, 4, 5):
            del o[h]
        _, n = cv.ensemble_points(RUNS, o, LEVELS, list(RUNS))
        self.assertEqual(n, 21)

    def test_no_common_time_is_refused(self):
        with self.assertRaises(cv.ConvergenceError) as cm:
            cv.ensemble_points(RUNS, {100: 1.0, 101: 2.0}, LEVELS, list(RUNS))
        self.assertEqual(cm.exception.code, 'no_common_times')


class Shares(unittest.TestCase):
    def test_the_axis_that_sets_the_amount_leads(self):
        totals = {n: sum(s.values()) for n, s in RUNS.items()}
        shares = cv.spread_shares(totals, LEVELS)
        self.assertEqual(max(shares, key=shares.get), 'scheme')

    def test_an_additive_balanced_design_shares_sum_to_one(self):
        effect = {'a': -2.0, 'b': 3.0, 'c': -1.0, 'x': 0.5, 'y': -0.5}
        shares = cv.spread_shares({n: effect[lv['scheme']] + effect[lv['boundary_layer']] for n, lv in LEVELS.items()}, LEVELS)
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)
        self.assertAlmostEqual(shares['boundary_layer'], 1.5 / 29.5, places=9)    # 6 runs x 0.5^2 of 2 x (4 + 9 + 1) + 1.5

    def test_no_spread_gives_zero_shares(self):
        self.assertEqual(cv.spread_shares({n: 1.0 for n in LEVELS}, LEVELS), {'boundary_layer': 0.0, 'scheme': 0.0})


class Movement(unittest.TestCase):
    def test_the_largest_shift_of_a_shared_point_and_the_new_points(self):
        before = {'ensemble mean': dict(x=1.0, y=0.0), 'scheme=a': dict(x=0.5, y=0.5)}
        after = {'ensemble mean': dict(x=1.0, y=0.1), 'scheme=a': dict(x=0.5, y=0.2), 'scheme=b': dict(x=1.2, y=0.1)}
        moved, label, new = cv.movement(before, after)
        self.assertAlmostEqual(moved, 0.3)
        self.assertEqual(label, 'scheme=a')
        self.assertEqual(new, ['scheme=b'])


def entry(moved, new=(), changed=False):
    return dict(moved_max=moved, new_points=list(new), leading_axis_changed=changed)


class Settled(unittest.TestCase):
    def test_two_clean_batches_settle(self):
        self.assertTrue(cv.settled([entry(None), entry(0.01), entry(0.01)], 2, 0.1))

    def test_each_condition_blocks(self):
        for later in ([entry(0.01, new=['x']), entry(0.01)], [entry(0.01), entry(0.01, new=['x'])],
                      [entry(0.01, changed=True), entry(0.01)], [entry(0.01), entry(0.01, changed=True)],
                      [entry(0.1), entry(0.01)], [entry(0.01), entry(0.1)]):
            self.assertFalse(cv.settled([entry(None)] + later, 2, 0.1), later)

    def test_the_first_two_batches_never_settle(self):
        self.assertFalse(cv.settled([entry(None), entry(0.0)], 1, 0.1))


class Readout(unittest.TestCase):
    BATCHES = [['a_x', 'b_y', 'c_x'], ['a_y', 'b_x'], ['c_y']]

    def test_one_entry_per_batch_and_diagram_with_movement_after_the_first(self):
        r = cv.batch_readout(self.BATCHES, diagrams(), LEVELS, tolerance=0.1, cap=4)
        self.assertEqual([b['n_runs'] for b in r['batches']], [3, 5, 6])
        d = r['batches'][0]['diagrams']['precipitation vs gauge']
        self.assertIsNone(d['moved_max'])
        self.assertIsNotNone(r['batches'][1]['diagrams']['precipitation vs gauge']['moved_max'])

    def test_a_generous_tolerance_converges_at_the_third_batch(self):
        r = cv.batch_readout(self.BATCHES, diagrams(), LEVELS, tolerance=10.0, cap=4)
        self.assertEqual((r['stop']['reason'], r['stop']['batch']), ('converged', 3))

    def test_the_cap_stops_it(self):
        r = cv.batch_readout(self.BATCHES, diagrams(), LEVELS, tolerance=0.0, cap=2)
        self.assertEqual((r['stop']['reason'], r['stop']['batch']), ('cap', 2))

    def test_running_out_of_runs_stops_it(self):
        r = cv.batch_readout(self.BATCHES, diagrams(), LEVELS, tolerance=0.0, cap=4)
        self.assertEqual(r['stop']['reason'], 'no more runs')
        self.assertEqual(r['stop']['slowest'], 'precipitation vs gauge')

    def test_a_batch_that_adds_no_new_run_is_refused(self):
        for batches in ([['a_x', 'b_y', 'c_x'], ['a_x']], [['a_x', 'b_y', 'c_x'], []]):
            with self.assertRaises(cv.ConvergenceError) as cm:
                cv.batch_readout(batches, diagrams(), LEVELS, tolerance=0.1, cap=4)
            self.assertEqual(cm.exception.code, 'no_new_run')

    def test_a_run_with_no_series_is_refused(self):
        with self.assertRaises(cv.ConvergenceError) as cm:
            cv.batch_readout([['a_x', 'zz']], diagrams(), LEVELS, tolerance=0.1, cap=4)
        self.assertEqual(cm.exception.code, 'missing_run')

    def test_the_tolerance_and_cap_are_required_and_checked(self):
        with self.assertRaises(TypeError):
            cv.batch_readout(self.BATCHES, diagrams(), LEVELS)
        for tol, cap, code in ((-0.1, 4, 'bad_tolerance'), (0.1, 0, 'bad_cap')):
            with self.assertRaises(cv.ConvergenceError) as cm:
                cv.batch_readout(self.BATCHES, diagrams(), LEVELS, tolerance=tol, cap=cap)
            self.assertEqual(cm.exception.code, code)

    def test_several_diagrams_must_all_settle(self):
        d = diagrams()
        d['wind vs anemometer'] = dict(obs={h: 2.0 + math.sin(h / 3) for h in HOURS},
                                       series={n: {h: 2.0 + math.sin(h / 3) + (0.5 if n.endswith('y') else 0) * math.cos(h)
                                                   for h in HOURS} for n in RUNS}, aggregate='mean')
        r = cv.batch_readout(self.BATCHES, d, LEVELS, tolerance=0.0, cap=4)
        self.assertEqual(set(r['batches'][-1]['diagrams']), {'precipitation vs gauge', 'wind vs anemometer'})
        self.assertFalse(r['batches'][-1]['all_converged'])
        moved = {n: x['moved_max'] for n, x in r['batches'][-1]['diagrams'].items()}
        self.assertNotAlmostEqual(*moved.values(), places=6)
        self.assertEqual(r['stop']['slowest'], max(moved, key=moved.get))      # the one that moved most last

    def test_one_settled_diagram_does_not_stop_it_and_the_other_is_the_slowest(self):
        d = diagrams()
        d['still vs gauge'] = dict(obs=obs(), series={n: run() for n in RUNS}, aggregate='mean')     # every run the same: no point ever moves
        r = cv.batch_readout(self.BATCHES, d, LEVELS, tolerance=1e-6, cap=4)    # r of 1 - eps puts identical points 1e-8 apart
        last = r['batches'][-1]
        self.assertTrue(last['diagrams']['still vs gauge']['converged'])
        self.assertFalse(last['diagrams']['precipitation vs gauge']['converged'])
        self.assertFalse(last['all_converged'])
        self.assertEqual((r['stop']['reason'], r['stop']['slowest']), ('no more runs', 'precipitation vs gauge'))

    def test_the_axis_that_sets_the_amount_is_the_leading_axis(self):
        r = cv.batch_readout(self.BATCHES, diagrams(), LEVELS, tolerance=0.1, cap=4)
        self.assertEqual(r['batches'][-1]['diagrams']['precipitation vs gauge']['leading_axis'], 'scheme')

    def test_one_common_time_is_refused(self):
        with self.assertRaises(cv.ConvergenceError) as cm:
            cv.ensemble_points(RUNS, {0: 1.0, 100: 2.0}, LEVELS, list(RUNS))
        self.assertEqual(cm.exception.code, 'no_common_times')


class Plane(unittest.TestCase):
    def test_an_uncorrelated_series_sits_on_the_y_axis_at_its_ratio(self):
        t = [2 * math.pi * i / 48 for i in range(48)]
        p = cv.taylor_point([3 * math.cos(x) for x in t], [math.sin(x) for x in t])
        self.assertAlmostEqual(p['correlation'], 0.0, places=9)
        self.assertAlmostEqual(p['x'], 0.0, places=9)
        self.assertAlmostEqual(p['y'], 3.0, places=9)

    def test_the_point_is_at_its_ratio_from_the_origin(self):
        p = cv.taylor_point([v + 0.3 * math.cos(h) for h, v in obs().items()], list(obs().values()))
        self.assertAlmostEqual(math.hypot(p['x'], p['y']), p['std_ratio'], places=9)


class Missing(unittest.TestCase):
    """A missing sample is NaN (as plotting.model_column and arm_series leave it); it must not make the points NaN, and a NaN movement is
    not a settled one."""
    def test_a_nan_movement_does_not_settle(self):
        for moved in (math.nan, math.inf):
            self.assertFalse(cv.settled([entry(None), entry(moved), entry(moved)], 2, 0.1), moved)
            self.assertFalse(cv.settled([entry(None), entry(0.01), entry(moved)], 2, 0.1), moved)

    def test_times_with_a_missing_sample_are_left_out(self):
        o, runs = obs(), {n: dict(s) for n, s in RUNS.items()}
        o[3] = math.nan
        runs['a_x'][4] = math.nan
        runs['b_y'][5] = float('nan')
        pts, n = cv.ensemble_points(runs, o, LEVELS, list(runs))
        self.assertEqual(n, 21)
        self.assertTrue(all(math.isfinite(p['x']) and math.isfinite(p['y']) for p in pts.values()))

    def test_missing_observations_do_not_report_convergence(self):
        o = obs()
        for h in (3, 4, 5):
            o[h] = math.nan
        r = cv.batch_readout(Readout.BATCHES, {'precipitation vs gauge': dict(obs=o, series=RUNS, aggregate='sum')}, LEVELS,
                             tolerance=0.0, cap=4)
        self.assertEqual(r['stop']['reason'], 'no more runs')
        self.assertEqual(r['batches'][-1]['diagrams']['precipitation vs gauge']['n_times'], 21)


class DroppedTimes(unittest.TestCase):
    """A new run that lacks a sample shrinks the common times for every series, the observations included, so every point moves though the
    ensemble did not change: that batch reports how many times it dropped and does not count as settled, like a batch with a new point."""
    def readout(self, tolerance):
        runs = {n: dict(s) for n, s in RUNS.items()}
        runs['c_y'][7] = math.nan                                   # the third batch's one run lacks hour 7
        return cv.batch_readout(Readout.BATCHES, {'precipitation vs gauge': dict(obs=obs(), series=runs, aggregate='sum')}, LEVELS,
                                tolerance=tolerance, cap=4)

    def test_the_batch_that_drops_times_reports_it(self):
        r = self.readout(10.0)
        self.assertEqual([b['diagrams']['precipitation vs gauge']['n_times'] for b in r['batches']], [24, 24, 23])
        self.assertEqual([b['diagrams']['precipitation vs gauge']['times_dropped'] for b in r['batches']], [0, 0, 1])

    def test_a_batch_that_drops_times_does_not_settle(self):
        r = self.readout(10.0)                                      # any movement is within this tolerance
        self.assertFalse(r['batches'][-1]['diagrams']['precipitation vs gauge']['converged'])
        self.assertEqual(r['stop']['reason'], 'no more runs')

    def test_dropped_times_block_settling_in_either_batch(self):
        dropped = dict(entry(0.01), times_dropped=2)
        self.assertFalse(cv.settled([entry(None), dropped, entry(0.01)], 2, 0.1))
        self.assertFalse(cv.settled([entry(None), entry(0.01), dropped], 2, 0.1))
        self.assertTrue(cv.settled([entry(None), dict(entry(0.01), times_dropped=0), entry(0.01)], 2, 0.1))


SAME_ON_SHARED = {'r1': {0: 1.0, 1: 2.0, 2: 3.0}, 'r2': {0: 1.0, 1: 2.0}}
TWO_LEVELS = {'r1': {'scheme': 'a'}, 'r2': {'scheme': 'b'}}


class Aggregates(unittest.TestCase):
    """The spread shares are computed on the same times as the Taylor points, and an accumulated series has a 'total' aggregate."""
    def shares(self, series, aggregate):
        r = cv.batch_readout([list(series)], {'d': dict(obs={0: 0.0, 1: 1.0, 2: 3.0}, series=series, aggregate=aggregate)}, TWO_LEVELS,
                             tolerance=0.1, cap=1)
        return r['batches'][0]['diagrams']['d']['shares']

    def test_shares_use_only_the_common_times(self):
        for aggregate in ('sum', 'mean'):
            self.assertEqual(self.shares(SAME_ON_SHARED, aggregate), {'scheme': 0.0}, aggregate)

    def test_an_accumulated_series_is_compared_by_its_total(self):
        # cumulative values: both runs end with 10 more than they started, only the timing differs
        self.assertEqual(self.shares({'r1': {0: 0.0, 1: 10.0, 2: 10.0}, 'r2': {0: 0.0, 1: 0.0, 2: 10.0}}, 'total'), {'scheme': 0.0})
        self.assertEqual(self.shares({'r1': {0: 0.0, 1: 10.0, 2: 10.0}, 'r2': {0: 0.0, 1: 0.0, 2: 20.0}}, 'total'), {'scheme': 1.0})

    def test_the_total_is_the_last_minus_the_first_in_time_order(self):
        # dict order is not time order
        self.assertEqual(self.shares({'r1': {2: 15.0, 0: 5.0, 1: 9.0}, 'r2': {1: 1.0, 0: 0.0, 2: 10.0}}, 'total'), {'scheme': 0.0})

    def test_an_unknown_aggregate_is_still_refused(self):
        with self.assertRaises(cv.ConvergenceError) as cm:
            cv.batch_readout([['a_x', 'b_y']], {'d': dict(obs=obs(), series=RUNS, aggregate='max')}, LEVELS, tolerance=0.1, cap=1)
        self.assertEqual(cm.exception.code, 'bad_aggregate')


if __name__ == '__main__':
    unittest.main()
