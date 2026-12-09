"""erftools.postprocessing imports without yt (erftools does not install yt); Plotfile and Column, which read through yt, load on first
use and say so when yt is missing. Each check runs in a fresh interpreter with yt hidden, so the result does not depend on whether yt
is installed here.

    python tests/postprocessing/test_lazy_imports.py
"""
import os
import subprocess
import sys
import textwrap
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
HIDE_YT = "import sys; sys.modules['yt'] = None\n"     # an import of yt now raises ImportError


def run(code):
    return subprocess.run([sys.executable, '-c', HIDE_YT + textwrap.dedent(code)], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, 'PYTHONPATH': ROOT})


class TestWithoutYt(unittest.TestCase):
    def test_the_package_and_its_yt_free_parts_import(self):
        r = run("""
            import erftools.postprocessing as pp
            from erftools.postprocessing import DataLog, SurfaceHistory, AveragedProfiles, stagger_profile
            print('ok')
            """)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('ok', r.stdout)

    def test_plotfile_says_it_needs_yt(self):
        for name in ('Plotfile', 'Column'):
            r = run(f"""
                try:
                    from erftools.postprocessing import {name}
                except ImportError as e:
                    print('ImportError:', e)
                """)
            self.assertIn('ImportError:', r.stdout, r.stderr)
            self.assertIn('yt', r.stdout)

    def test_an_unknown_name_is_still_an_attribute_error(self):
        r = run("""
            import erftools.postprocessing as pp
            try:
                pp.NoSuchThing
            except AttributeError:
                print('attribute error')
            """)
        self.assertIn('attribute error', r.stdout, r.stderr)

    def test_dir_lists_the_lazy_names(self):
        r = run("import erftools.postprocessing as pp; print(sorted(set(['Plotfile', 'Column']) & set(dir(pp))))")
        self.assertIn("['Column', 'Plotfile']", r.stdout, r.stderr)


def _have_yt():
    try:
        import yt  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_have_yt(), 'needs yt')
class TestWithYt(unittest.TestCase):
    def test_the_lazy_names_are_the_submodules_objects(self):
        from erftools.postprocessing import Column, Plotfile, column, pltfiles
        self.assertIs(Plotfile, pltfiles.Plotfile)
        self.assertIs(Column, column.Column)

    def test_star_exports_them_as_before(self):
        names = {}
        exec('from erftools.postprocessing import *', names)
        self.assertTrue({'Plotfile', 'Column', 'DataLog', 'SurfaceHistory', 'AveragedProfiles'} <= set(names))


class TestStarWithoutYt(unittest.TestCase):
    def test_star_imports_without_yt_and_leaves_the_lazy_names_out(self):
        r = run("ns = {}; exec('from erftools.postprocessing import *', ns); print(sorted({'Plotfile', 'Column', 'DataLog'} & set(ns)))")
        self.assertIn("['DataLog']", r.stdout, r.stderr)


if __name__ == '__main__':
    unittest.main()
