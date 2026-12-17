"""Tests of erftools.inputs.parse_input against AMReX ParmParse's rules for ERF inputs files: a backslash continues a definition only as the
last character of a line, a line ending in a comment continues too (the comment's line break is not counted), a definition runs until the
next `key =`, and any other value on a new line is an error.

TDD: written before the fix.

    python tests/test_parse_input.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from erftools import inputs


def parse(text):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'inputs'
        p.write_text(text)
        return inputs.parse_input(p)


class Continuation(unittest.TestCase):
    def test_a_continued_definition_has_a_clean_key_and_no_backslashes(self):
        self.assertEqual(parse('amr.n_cell = 64 \\\n             64 \\\n             64\nerf.x = 1\n'),
                         {'amr.n_cell': ['64', '64', '64'], 'erf.x': '1'})

    def test_a_comment_line_inside_a_continuation_is_skipped(self):
        self.assertEqual(parse('a = 1 \\\n    # a note\n    2\nb = 3\n'), {'a': ['1', '2'], 'b': '3'})

    def test_a_comment_line_after_a_continuation_does_not_swallow_the_next_definition(self):
        self.assertEqual(parse('erf.moisture_model = kessler \\\n    # a note\nerf.x = 1\n'), {'erf.moisture_model': 'kessler', 'erf.x': '1'})

    def test_a_backslash_inside_a_comment_does_not_continue(self):
        self.assertEqual(parse('erf.y = 2  # a path C:\\\nerf.z = 3\n'), {'erf.y': '2', 'erf.z': '3'})

    def test_a_line_ending_in_a_comment_continues_on_the_next(self):
        # AMReX's eat_garbage consumes a comment's line break without counting it; ERF runs this file with n_cell = 576 1 600
        self.assertEqual(parse('amr.n_cell = 576 1   # the third value is on the next line\n600\n'), {'amr.n_cell': ['576', '1', '600']})

    def test_a_backslash_inside_that_comment_changes_nothing(self):
        self.assertEqual(parse('a = 1  # note \\\n    2\n'), {'a': ['1', '2']})

    def test_a_comment_only_line_does_not_undo_the_line_break_before_it(self):
        with self.assertRaises(ValueError):
            parse('a = 1\n# note\n2\n')

    def test_a_blank_line_after_a_comment_breaks(self):
        with self.assertRaises(ValueError):
            parse('a = 1  # note\n\n2\n')

    def test_a_blank_line_ends_a_continuation(self):
        with self.assertRaises(ValueError):
            parse('a = 1 \\\n\n    2\n')

    def test_a_backslash_before_a_comment_is_a_stray_backslash(self):
        with self.assertRaises(ValueError) as cm:
            parse('geometry.prob_lo = 0 0 \\  # note\n                   0\n')
        self.assertIn('geometry.prob_lo', str(cm.exception))
        self.assertIn('last character', str(cm.exception))

    def test_a_backslash_right_before_a_comment_is_a_stray_backslash_too(self):
        with self.assertRaises(ValueError):
            parse('geometry.prob_lo = 0 0 \\# note\n0\n')

    def test_a_value_on_a_new_line_without_a_backslash_is_an_error(self):
        with self.assertRaises(ValueError) as cm:
            parse('amr.n_cell = 64 64\n  64\n')
        self.assertIn('amr.n_cell', str(cm.exception))
        self.assertIn('\\', str(cm.exception))

    def test_crlf_line_ends(self):
        self.assertEqual(parse('a = 1 \\\r\n 2\r\nb = 3\r\n'), {'a': ['1', '2'], 'b': '3'})


class Definitions(unittest.TestCase):
    def test_two_definitions_on_one_line(self):
        self.assertEqual(parse('a = 1 b = 2 3\n'), {'a': '1', 'b': ['2', '3']})

    def test_no_spaces_around_the_equals_sign(self):
        self.assertEqual(parse('a=1\nb =2 3\n'), {'a': '1', 'b': ['2', '3']})

    def test_a_quoted_value_with_spaces_is_one_value(self):
        self.assertEqual(parse('erf.title = "a b"\n'), {'erf.title': 'a b'})

    def test_a_hash_inside_quotes_is_not_a_comment(self):
        self.assertEqual(parse('erf.title = "run # 3"  # a comment\n'), {'erf.title': 'run # 3'})

    def test_quotes_are_stripped_from_each_value_of_a_list(self):
        self.assertEqual(parse('erf.names = "a b" "c" d\n'), {'erf.names': ['a b', 'c', 'd']})



class Tokens(unittest.TestCase):
    """AMReX reads a backslash as a continuation only between tokens, and a double-quoted value runs across lines to its closing quote."""
    def test_a_backslash_attached_to_a_value_is_part_of_it(self):
        self.assertEqual(parse('a = 1\\\n'), {'a': '1\\'})

    def test_so_a_value_on_the_next_line_is_an_error(self):
        with self.assertRaises(ValueError) as cm:
            parse('a = 1\\\n2\n')
        self.assertIn('a', str(cm.exception))

    def test_a_backslash_right_after_the_equals_sign_continues(self):
        self.assertEqual(parse('a =\\\n  1 2\n'), {'a': ['1', '2']})

    def test_a_quoted_value_runs_across_lines(self):
        self.assertEqual(parse('erf.title = "first\nsecond"\nb = 1\n'), {'erf.title': 'first\nsecond', 'b': '1'})

    def test_a_hash_inside_a_multiline_quoted_value_is_not_a_comment(self):
        self.assertEqual(parse('erf.title = "a\n# not a comment"\nb = 1\n'), {'erf.title': 'a\n# not a comment', 'b': '1'})

    def test_an_unclosed_quote_is_an_error(self):
        with self.assertRaises(ValueError):
            parse('erf.title = "first\nb = 1\n')

    def test_a_backslash_right_after_a_closing_bracket_continues(self):
        # AMReX ends a (...), [...] or {...} value at its closing bracket, so the backslash after it stands between tokens
        for value, vals in (('(1)', ['(1)', '2']), ('[1]', ['[1]', '2']), ('{1}', ['{1}', '2'])):
            self.assertEqual(parse(f'a = {value}\\\n2\n'), {'a': vals}, value)


    def test_a_hash_touching_a_value_ends_it(self):
        # unlike AMReX, which reads `1#x` as one value; erftools has always cut at the '#'
        self.assertEqual(parse('a = 1#x\nb = 2\n'), {'a': '1', 'b': '2'})

    def test_a_backslash_after_a_closing_bracket_mid_line_is_part_of_the_value(self):
        self.assertEqual(parse('a = (1)\\y\n'), {'a': '(1)\\y'})

    def test_a_value_that_only_ends_in_a_bracket_keeps_its_backslash(self):
        # AMReX reads `f(1)\` as one token, as it reads `1\`: a value on the next line is an error
        for value in ('f(1)', 'a[1]', 'x{1}'):
            with self.assertRaises(ValueError, msg=value):
                parse(f'a = {value}\\\n2\n')
            self.assertEqual(parse(f'a = {value}\\\nb = 2\n'), {'a': value + '\\', 'b': '2'}, value)


    def test_a_backslash_after_a_bracketed_value_with_spaces_continues(self):
        # AMReX reads `(1 2)` as one token, so the backslash after it joins the lines; this parser splits the value at its spaces
        for value, vals in (('(1 2)', ['(1', '2)', '3']), ('[1, 2]', ['[1,', '2]', '3']), ('{1 2}', ['{1', '2}', '3']),
                            ('((1) 2)', ['((1)', '2)', '3']), ('(1)(2)', ['(1)(2)', '3'])):
            self.assertEqual(parse(f'a = {value}\\\n3\n'), {'a': vals}, value)


    def test_a_closing_bracket_outside_a_bracketed_value_changes_nothing(self):
        # `f(1)` is a plain value: its `)` must not unbalance the next value, `(2)`, whose backslash continues
        self.assertEqual(parse('a = f(1) (2)\\\n3\n'), {'a': ['f(1)', '(2)', '3']})



def parse_files(files, top='inputs'):
    """parse_input of `top` in a folder holding `files` ({relative name: text})."""
    with tempfile.TemporaryDirectory() as d:
        for name, text in files.items():
            (Path(d) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(d) / name).write_text(text)
        return inputs.parse_input(Path(d) / top)


class FilesAndDuplicates(unittest.TestCase):
    """FILE = <name> includes, and keys set twice, as ERF reads them (ERF_InputsName.H): ERF aborts on a duplicate unless it overrides a
    setting from a file included earlier."""
    def test_an_included_file_is_read_in_its_place(self):
        self.assertEqual(parse_files({'inputs': 'a = 1\nFILE = common\nc = 3\n', 'common': 'b = 2\n'}), {'a': '1', 'b': '2', 'c': '3'})

    def test_a_key_from_an_earlier_include_may_be_overridden(self):
        self.assertEqual(parse_files({'inputs': 'FILE = inputs_base\nerf.fixed_dt = 2.0\n', 'inputs_base': 'erf.fixed_dt = 1.0\nb = 2\n'}),
                         {'erf.fixed_dt': '2.0', 'b': '2'})

    def test_an_override_reaches_through_nested_includes(self):
        files = {'inputs': 'FILE = mid\na = 3\n', 'mid': 'FILE = base\na = 2\n', 'base': 'a = 1\n'}
        self.assertEqual(parse_files(files), {'a': '3'})

    def test_a_key_set_twice_in_one_file_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'erf.fixed_dt is set again'):
            parse('erf.fixed_dt = 1.0\nerf.fixed_dt = 2.0\n')

    def test_a_key_set_and_then_included_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'a is set again'):
            parse_files({'inputs': 'a = 1\nFILE = later\n', 'later': 'a = 2\n'})

    def test_a_key_in_two_files_included_side_by_side_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'a is set again'):
            parse_files({'inputs': 'FILE = one\nFILE = two\n', 'one': 'a = 1\n', 'two': 'a = 2\n'})

    def test_unset_lets_a_key_be_set_again(self):
        self.assertEqual(parse('a = 1\nUNSET = a\na = 2\n'), {'a': '2'})
        self.assertEqual(parse('a = 1\nb = 2\nUNSET = a\n'), {'b': '2'})

    def test_an_include_is_found_next_to_the_file_that_names_it(self):
        files = {'deck/inputs': 'FILE = sub/common\n', 'deck/sub/common': 'FILE = more\n', 'deck/sub/more': 'a = 1\n'}
        self.assertEqual(parse_files(files, top='deck/inputs'), {'a': '1'})

    def test_a_file_that_includes_itself_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'includes itself'):
            parse_files({'inputs': 'FILE = other\n', 'other': 'FILE = inputs\n'})

    def test_a_file_with_two_values_is_an_ordinary_key(self):
        self.assertEqual(parse('FILE = a b\n'), {'FILE': ['a', 'b']})


class Unchanged(unittest.TestCase):
    """What parse_input did right before the fix, kept."""
    def test_comments_quotes_and_lists(self):
        self.assertEqual(parse("# header\nerf.plot_file_1 = 'plt'  # name\namr.n_cell = 32 32 16\nerf.fixed_dt = 2.0\n"),
                         {'erf.plot_file_1': 'plt', 'amr.n_cell': ['32', '32', '16'], 'erf.fixed_dt': '2.0'})

    def test_the_method_agrees(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'inputs'
            p.write_text('amr.n_cell = 64 \\\n 64 \\\n 64\n')
            self.assertEqual(inputs.ERFInputs.__new__(inputs.ERFInputs).parse_input(p), inputs.parse_input(p))


if __name__ == '__main__':
    unittest.main()
