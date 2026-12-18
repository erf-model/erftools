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

    def test_each_member_gets_the_provenance_file_its_inputs_name(self):
        # ERF reads erf.job_info_extra from the run directory, the member's folder, so the file must be there
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'inputs'
            base.write_text(BASE + 'erf.job_info_extra = erftools_provenance.txt\n')
            members = cv.factorial_members({'erf.moisture_model': ['morrison', 'wsm6'], 'erf.pbl_type': ['MYNN25', 'YSU']})
            paths = cv.write_member_inputs(base, members, Path(d) / 'members')
            for name, p in paths.items():
                with self.subTest(member=name):
                    prov = p.parent / 'erftools_provenance.txt'
                    self.assertTrue(prov.is_file())
                    text = prov.read_text().splitlines()
                    self.assertTrue(text[0].startswith(('erftools commit:', 'erftools: not recorded')))
                    self.assertIn(f'erftools member: {name}', text)
                    for k, v in members[name].items():
                        self.assertIn(f'erftools member override {k}: {v}', text)

    def test_a_member_without_the_provenance_line_gets_no_file(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'inputs'
            base.write_text(BASE)
            paths = cv.write_member_inputs(base, cv.factorial_members({'erf.pbl_type': ['MYNN25', 'YSU']}), Path(d) / 'm')
            self.assertFalse(any((p.parent / 'erftools_provenance.txt').exists() for p in paths.values()))

    def test_another_extra_file_is_not_copied_and_a_warning_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'inputs'
            base.write_text(BASE + 'erf.job_info_extra = my_workflow.txt\n')
            with self.assertWarnsRegex(UserWarning, 'my_workflow.txt.*does not copy it'):
                paths = cv.write_member_inputs(base, cv.factorial_members({'erf.pbl_type': ['MYNN25', 'YSU']}), Path(d) / 'm')
            self.assertFalse(any((p.parent / 'erftools_provenance.txt').exists() for p in paths.values()))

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

    def test_one_existing_member_file_writes_none_of_the_others(self):
        with tempfile.TemporaryDirectory() as d:
            base, out = Path(d) / 'inputs', Path(d) / 'm'
            base.write_text(BASE)
            members = cv.factorial_members({'erf.moisture_model': ['kessler', 'morrison', 'wsm6']})
            (out / 'wsm6').mkdir(parents=True)
            (out / 'wsm6' / 'inputs').write_text('kept\n')            # the last member's file is already there
            with self.assertRaises(FileExistsError) as cm:
                cv.write_member_inputs(base, members, out)
            self.assertIn('wsm6', str(cm.exception))
            self.assertEqual(sorted(p.relative_to(out).as_posix() for p in out.rglob('*')), ['wsm6', 'wsm6/inputs'])
            self.assertEqual((out / 'wsm6' / 'inputs').read_text(), 'kept\n')

    def test_a_member_folder_that_is_a_file_writes_none_of_the_others(self):
        with tempfile.TemporaryDirectory() as d:
            base, out = Path(d) / 'inputs', Path(d) / 'm'
            base.write_text(BASE)
            out.mkdir()
            (out / 'wsm6').write_text('a file, not a folder\n')
            with self.assertRaises(FileExistsError):
                cv.write_member_inputs(base, cv.factorial_members({'erf.moisture_model': ['kessler', 'wsm6']}), out)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['wsm6'])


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
                               '                     # a continuation that ends in a comment\n'      # a comment line, kept: no value follows it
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


def member_text(base_text, overrides):
    d, base, out = write(base_text, None)
    with d:
        return cv.write_member_inputs(base, {'one': overrides}, out)['one'].read_text()


class Spans(unittest.TestCase):
    """Which lines belong to a replaced definition, by ERF's (AMReX ParmParse's) rules: a line ending in a backslash or in a comment goes on,
    a comment-only line neither ends nor counts, and a definition ends at the next `key =`."""
    def test_a_comment_line_inside_a_continuation_does_not_end_it(self):
        text = member_text('amr.n_cell = 32 \\\n# grid size\n32 16\nerf.x = 1\n', {'amr.n_cell': '64 64 32'})
        self.assertEqual(text, 'amr.n_cell = 64 64 32\nerf.x = 1\n')

    def test_a_line_ending_in_a_comment_goes_on(self):
        self.assertEqual(member_text('a = 1  # note\n2\nb = 3\n', {'a': 5}), 'a = 5\nb = 3\n')

    def test_a_definition_ends_at_the_next_key(self):
        self.assertEqual(member_text('a = 1 \\\nb = 2\n', {'a': 5}), 'a = 5\nb = 2\n')
        self.assertEqual(member_text('a = 1  # note\nb = 2\n', {'a': 5}), 'a = 5\nb = 2\n')

    def test_a_key_right_after_a_backslash_is_still_counted_as_a_duplicate(self):
        d, base, out = write('a = 1 \\\na = 2\n', None)
        with d:
            with self.assertRaises(cv.ConvergenceError) as cm:
                cv.write_member_inputs(base, {'one': {'a': 5}}, out)
            self.assertEqual(cm.exception.code, 'duplicate_key')

    def test_comment_lines_after_a_replaced_key_are_kept_unless_values_follow(self):
        self.assertEqual(member_text('a = 1  # replaced\n# the next section\nb = 2\n', {'a': 5}), 'a = 5\n# the next section\nb = 2\n')
        self.assertEqual(member_text('a = 1  # replaced\n\n# the next section\n3\n', {'a': 5}), 'a = 5\n\n# the next section\n3\n')

    def test_an_equals_sign_inside_quotes_is_not_a_key(self):
        self.assertEqual(member_text('a = "x" \\\n"b = 2"\nc = 3\n', {'a': 5}), 'a = 5\nc = 3\n')


    def test_a_backslash_attached_to_a_value_does_not_go_on(self):
        # AMReX keeps `1\\` as one token and counts the line break, so `2` is not part of a's definition (ERF refuses this base)
        self.assertEqual(member_text('a = 1\\\n2\n', {'a': 5}), 'a = 5\n2\n')

    def test_a_backslash_after_a_closing_bracket_or_quote_goes_on(self):
        for value in ('(1 2)', '[1, 2]', '{1}', '"x"'):
            self.assertEqual(member_text(f'a = {value}\\\n2\nb = 3\n', {'a': 5}), 'a = 5\nb = 3\n', value)

    def test_a_base_with_a_quoted_value_across_lines_is_refused(self):
        # ERF reads `"x` to the next closing quote on a later line; this writer works line by line, so it refuses rather than guess
        d, base, out = write('a = "x\nb = 2"\nc = 3\n', None)
        with d:
            with self.assertRaises(cv.ConvergenceError) as cm:
                cv.write_member_inputs(base, {'m': {'b': 9}}, out)
            self.assertEqual(cm.exception.code, 'quote_across_lines')
            self.assertFalse(out.exists())

    def test_any_line_that_leaves_a_quote_open_is_refused(self):
        # one line opening a quote is enough, whatever the later lines hold, and so is a quote left open at the end of the file;
        # a line with no `=` (a continued value) counts too
        for text in ('a = "x\nb = "y"\n', 'a = "x', 'a = \\\n"x\ny"\nb = 2\n'):
            d, base, out = write(text, None)
            with d:
                with self.assertRaises(cv.ConvergenceError) as cm:
                    cv.write_member_inputs(base, {'m': {'b': 9}}, out)
                self.assertEqual(cm.exception.code, 'quote_across_lines', text)
                self.assertFalse(out.exists())

    def test_a_quote_inside_a_comment_is_not_counted(self):
        self.assertEqual(member_text('a = 1  # say "hi\nb = 2\n', {'b': 9}), 'a = 1  # say "hi\nb = 9\n')

class MemberNames(unittest.TestCase):
    def test_combinations_that_would_share_a_name_are_refused(self):
        for choices in ({'a': ['x_y', 'x'], 'b': ['z', 'y_z']}, {'a': ['YSU', 'ysu'], 'b': ['1', '2']}):
            with self.assertRaises(cv.ConvergenceError) as cm:
                cv.factorial_members(choices)
            self.assertEqual(cm.exception.code, 'duplicate_member', choices)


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
