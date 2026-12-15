"""Tests of the ERF side of erftools.postprocessing.convergence: ensemble axes read from ERF inputs keys, and the members of a microphysics
and boundary-layer ensemble written as inputs files. Synthetic inputs only.

TDD: written before the code.

    python tests/postprocessing/test_convergence_erf.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from erftools.postprocessing import convergence as cv

BASE = """# a small test case
amr.n_cell = 32 32 16
erf.fixed_dt = 2.0
erf.moisture_model = kessler   # replaced per member
erf.pbl_type = None
erf.plot_file_1 = plt
"""


def keys(micro, pbl, **extra):
    return {'amr.n_cell': '32 32 16', 'erf.moisture_model': micro, 'erf.pbl_type': pbl, **extra}


class ReadInputs(unittest.TestCase):
    def test_keys_are_read_with_erfs_parser_and_lists_joined(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'inputs'
            p.write_text(BASE)
            k = cv.read_inputs(p)
        self.assertEqual(k['erf.moisture_model'], 'kessler')
        self.assertEqual(k['amr.n_cell'], '32 32 16')
        self.assertNotIn('#', ''.join(k.values()))

    def test_erftools_inputs_parses_at_module_level_and_the_method_agrees(self):
        from erftools import inputs
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'inputs'
            p.write_text(BASE)
            module = inputs.parse_input(p)
            method = inputs.ERFInputs.__new__(inputs.ERFInputs).parse_input(p)
        self.assertEqual(module, method)
        self.assertEqual(module['amr.n_cell'], ['32', '32', '16'])


class Axes(unittest.TestCase):
    RUNS = {'r1': keys('Morrison', 'MYNN25'), 'r2': keys('WSM6', 'MYNN25'), 'r3': keys('Morrison', 'YSU'), 'r4': keys('WSM6', 'YSU')}

    def test_known_erf_keys_are_named_and_levels_lower_cased(self):
        axes, identifiers, levels = cv.ensemble_axes(self.RUNS)
        self.assertEqual(set(axes), {'microphysics', 'boundary_layer'})
        self.assertEqual(axes['microphysics'], dict(key='erf.moisture_model', folded=[]))
        self.assertEqual(identifiers, [])
        self.assertEqual(levels['r2'], {'microphysics': 'wsm6', 'boundary_layer': 'mynn25'})

    def test_a_key_that_does_not_vary_is_not_an_axis(self):
        axes, _, _ = cv.ensemble_axes(self.RUNS)
        self.assertNotIn('amr.n_cell', axes)

    def test_keys_that_split_the_runs_the_same_way_are_one_axis_named_by_the_known_key(self):
        runs = {n: dict(k, **{'aaa.flag': 'x' if k['erf.pbl_type'] == 'YSU' else 'y'}) for n, k in self.RUNS.items()}
        axes, _, levels = cv.ensemble_axes(runs)
        self.assertEqual(axes['boundary_layer'], dict(key='erf.pbl_type', folded=['aaa.flag']))
        self.assertNotIn('aaa.flag', axes)
        self.assertEqual(set(levels['r1']), {'microphysics', 'boundary_layer'})

    def test_an_unknown_key_unique_to_each_run_is_an_identifier(self):
        runs = {n: dict(k, **{'erf.plot_file_1': f'plt_{n}'}) for n, k in self.RUNS.items()}
        axes, identifiers, _ = cv.ensemble_axes(runs)
        self.assertEqual(identifiers, ['erf.plot_file_1'])
        self.assertNotIn('erf.plot_file_1', axes)

    def test_with_two_runs_an_unknown_key_that_differs_is_an_axis(self):
        axes, identifiers, _ = cv.ensemble_axes({'r1': keys('morrison', 'YSU', **{'erf.terrain_source': 'a'}),
                                                 'r2': keys('morrison', 'YSU', **{'erf.terrain_source': 'b'})})
        self.assertEqual((list(axes), identifiers), (['erf.terrain_source'], []))

    def test_a_known_key_unique_to_each_run_is_still_an_axis(self):
        runs = {'r1': keys('morrison', 'YSU'), 'r2': keys('wsm6', 'YSU'), 'r3': keys('kessler', 'YSU')}
        axes, identifiers, _ = cv.ensemble_axes(runs)
        self.assertIn('microphysics', axes)
        self.assertEqual(identifiers, [])

    def test_an_unknown_varied_key_is_an_axis_under_its_own_name(self):
        runs = {n: dict(k, **{'erf.terrain_source': 'a' if n in ('r1', 'r4') else 'b'}) for n, k in self.RUNS.items()}
        axes, _, levels = cv.ensemble_axes(runs)
        self.assertEqual(axes['erf.terrain_source'], dict(key='erf.terrain_source', folded=[]))
        self.assertEqual(levels['r1']['erf.terrain_source'], 'a')

    def test_an_unset_key_is_its_own_level(self):
        runs = dict(self.RUNS, r5={'amr.n_cell': '32 32 16', 'erf.moisture_model': 'kessler'})
        _, _, levels = cv.ensemble_axes(runs)
        self.assertEqual(levels['r5']['boundary_layer'], '<unset>')

    def test_the_levels_drive_the_readout(self):
        _, _, levels = cv.ensemble_axes(self.RUNS)
        obs = {h: float(h % 5) for h in range(12)}
        series = {n: {h: (1.2 if levels[n]['microphysics'] == 'wsm6' else 0.9) * v + 0.1 * (n == 'r3') for h, v in obs.items()} for n in self.RUNS}
        r = cv.batch_readout([['r1', 'r4'], ['r2'], ['r3']], {'rain vs gauge': dict(obs=obs, series=series, aggregate='sum')}, levels,
                             tolerance=0.1, cap=4)
        self.assertIn('microphysics=wsm6', r['batches'][0]['diagrams']['rain vs gauge']['points'])


class Members(unittest.TestCase):
    def test_a_full_factorial_of_microphysics_and_boundary_layer(self):
        m = cv.factorial_members({'erf.moisture_model': ['Morrison', 'wsm6'], 'erf.pbl_type': ['MYNN25', 'YSU']})
        self.assertEqual(len(m), 4)
        self.assertEqual(m['morrison_ysu'], {'erf.moisture_model': 'Morrison', 'erf.pbl_type': 'YSU'})

    def test_an_unknown_microphysics_scheme_is_refused(self):
        with self.assertRaises(cv.ConvergenceError) as cm:
            cv.factorial_members({'erf.moisture_model': ['morrison', 'not_a_scheme']})
        self.assertEqual(cm.exception.code, 'unknown_scheme')

    def test_an_axis_with_one_choice_is_refused(self):
        with self.assertRaises(cv.ConvergenceError) as cm:
            cv.factorial_members({'erf.moisture_model': ['morrison', 'wsm6'], 'erf.pbl_type': ['YSU']})
        self.assertEqual(cm.exception.code, 'one_choice')

    def test_member_inputs_replace_the_key_and_keep_the_rest(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'inputs'
            base.write_text(BASE)
            members = cv.factorial_members({'erf.moisture_model': ['morrison', 'wsm6'], 'erf.pbl_type': ['MYNN25', 'YSU']})
            paths = cv.write_member_inputs(base, members, Path(d) / 'members')
            self.assertEqual(set(paths), set(members))
            k = cv.read_inputs(paths['wsm6_mynn25'])
            text = paths['wsm6_mynn25'].read_text()
            axes, _, levels = cv.ensemble_axes({n: cv.read_inputs(p) for n, p in paths.items()})
        self.assertEqual((k['erf.moisture_model'], k['erf.pbl_type'], k['erf.fixed_dt']), ('wsm6', 'MYNN25', '2.0'))
        self.assertEqual(text.count('erf.moisture_model'), 1)
        self.assertEqual(set(axes), {'microphysics', 'boundary_layer'})

    def test_a_key_the_base_lacks_is_added(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'inputs'
            base.write_text(BASE)
            paths = cv.write_member_inputs(base, cv.factorial_members({'erf.land_surface_model': ['None', 'NOAHMP']}), Path(d) / 'm')
            self.assertEqual(cv.read_inputs(paths['noahmp'])['erf.land_surface_model'], 'NOAHMP')

    def test_an_existing_member_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'inputs'
            base.write_text(BASE)
            members = cv.factorial_members({'erf.moisture_model': ['morrison', 'wsm6']})
            cv.write_member_inputs(base, members, Path(d) / 'm')
            with self.assertRaises(FileExistsError):
                cv.write_member_inputs(base, members, Path(d) / 'm')


TRICKY = """amr.n_cell = 64 \\
             64 \\
             64
# erf.pbl_type = YSU
erf.x = 1 # erf.pbl_type = YSU
erf.moisture_model = kessler \\
                     # a continuation that ends in a comment
geometry.prob_lo = 0 0 \\  # a comment after the backslash
                   0
erf.y = 2  # a comment that ends in a backslash \\
erf.fixed_dt = 2.0
"""


def write(base_text, members):
    d = tempfile.TemporaryDirectory()
    base = Path(d.name) / 'inputs'
    base.write_text(base_text)
    return d, base, Path(d.name) / 'm'


class MemberText(unittest.TestCase):
    def test_continuations_comments_and_commented_keys(self):
        d, base, out = write(TRICKY, None)
        with d:
            members = {'one': {'amr.n_cell': '32 32 16', 'erf.pbl_type': 'MYNN25', 'erf.moisture_model': 'wsm6', 'geometry.prob_lo': '0 0 -1',
                               'erf.y': 3}}
            p = cv.write_member_inputs(base, members, out)['one']
            text, k = p.read_text(), cv.read_inputs(p)
        self.assertEqual(text, 'amr.n_cell = 32 32 16\n# erf.pbl_type = YSU\nerf.x = 1 # erf.pbl_type = YSU\nerf.moisture_model = wsm6\n'
                               'geometry.prob_lo = 0 0 -1\nerf.y = 3\nerf.fixed_dt = 2.0\nerf.pbl_type = MYNN25\n')
        self.assertEqual((k['amr.n_cell'], k['erf.pbl_type'], k['erf.moisture_model'], k['erf.x'], k['erf.fixed_dt'], k['geometry.prob_lo'],
                          k['erf.y']), ('32 32 16', 'MYNN25', 'wsm6', '1', '2.0', '0 0 -1', '3'))
    def test_a_list_value_is_written_space_separated(self):
        d, base, out = write(BASE, None)
        with d:
            p = cv.write_member_inputs(base, {'one': {'amr.n_cell': [32, 32, 16], 'erf.fixed_dt': 1.5}}, out)['one']
            k = cv.read_inputs(p)
        self.assertEqual((k['amr.n_cell'], k['erf.fixed_dt']), ('32 32 16', '1.5'))

    def test_a_member_name_that_leaves_the_folder_is_refused(self):
        for name in ('../escape', 'a/b', '.hidden', '..', ''):
            d, base, out = write(BASE, None)
            with d:
                with self.assertRaises(cv.ConvergenceError) as cm:
                    cv.write_member_inputs(base, {name: {'erf.pbl_type': 'YSU'}}, out)
                self.assertEqual(cm.exception.code, 'bad_member_name', name)
                self.assertFalse((out.parent / 'escape').exists())

    def test_a_base_that_sets_a_replaced_key_twice_is_refused(self):
        d, base, out = write(BASE + 'erf.moisture_model = sam\n', None)
        with d:
            with self.assertRaises(cv.ConvergenceError) as cm:
                cv.write_member_inputs(base, {'one': {'erf.moisture_model': 'wsm6'}}, out)
            self.assertEqual(cm.exception.code, 'duplicate_key')
            self.assertFalse(out.exists())


class Case(unittest.TestCase):
    def test_values_that_differ_only_in_case_are_one_level(self):
        axes, _, levels = cv.ensemble_axes({'r1': keys('Kessler', 'YSU'), 'r2': keys('kessler', 'YSU')})
        self.assertNotIn('microphysics', axes)

    def test_mixed_case_falls_in_one_partition(self):
        runs = {'r1': keys('Kessler', 'YSU'), 'r2': keys('kessler', 'MYNN25'), 'r3': keys('wsm6', 'YSU'), 'r4': keys('WSM6', 'MYNN25')}
        axes, _, levels = cv.ensemble_axes(runs)
        self.assertEqual(set(axes), {'microphysics', 'boundary_layer'})
        self.assertEqual({lv['microphysics'] for lv in levels.values()}, {'kessler', 'wsm6'})


if __name__ == '__main__':
    unittest.main()
