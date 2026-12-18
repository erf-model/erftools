"""notebooks/erf_plotfile_geometry: the README lists every file there and names only files that exist; the README and the notebook
give the same ERF command; and every code cell of the notebook runs on a real ERF run of the command.

The run test needs that ERF output, which is not in the repository: set ERF_HILL_RUN to the directory holding plt00030 and
plt2d00030 (the README says how to make them). Without it the run test is skipped.

    ERF_HILL_RUN=/path/to/hill_run python tests/notebooks/test_erf_plotfile_geometry.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOPIC = ROOT / 'notebooks' / 'erf_plotfile_geometry'
README = (TOPIC / 'README.md').read_text() if (TOPIC / 'README.md').exists() else ''
NOTEBOOK = TOPIC / 'erf_plotfile_geometry.ipynb'


def cells(kind):
    nb = json.loads(NOTEBOOK.read_text())
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == kind]


def listed():
    section = README.split('## Files in this directory', 1)[-1].split('\n## ', 1)[0]
    return {m for m in re.findall(r'`([^`\s/]+\.(?:ipynb|py|md|txt|sh))`', section)}


def run_block(text):
    """The first ```bash block that runs ERF, with line continuations joined."""
    for block in re.findall(r'```bash\n(.*?)```', text, re.S):
        if 'inputs_hill' in block:
            return block.replace('\\\n', ' ').split()
    return None


class TestFiles(unittest.TestCase):
    def test_every_listed_file_exists_and_every_file_is_listed(self):
        self.assertTrue(README, 'no README.md')
        present = {p.name for p in TOPIC.iterdir() if p.is_file() and p.name != 'README.md'}
        self.assertEqual(sorted(present ^ listed()), [])

    def test_the_readme_and_the_notebook_give_the_same_erf_command(self):
        readme, notebook = run_block(README), run_block('\n'.join(cells('markdown')))
        self.assertIsNotNone(readme, 'no ERF command in the README')
        self.assertEqual(readme, notebook)

    def test_the_command_runs_the_regression_deck_with_the_stated_additions(self):
        cmd = ' '.join(run_block(README))
        self.assertIn('Exec/RegTests/AnelasticScalarAdvection/inputs_hill', cmd)
        for key in ('erf.moisture_model=Kessler', 'erf.les_type=Smagorinsky', 'zlo.type=surface_layer', 'erf.plot2d_vars_1='):
            self.assertIn(key, cmd)
            self.assertIn(f'`{key.split("=")[0]}', README.split('## The sample', 1)[1])            # each addition is explained

    def test_the_notebook_says_the_sample_is_not_in_the_repository(self):
        self.assertIn('not in the repository', README)


SAMPLE = os.environ.get('ERF_HILL_RUN')


@unittest.skipUnless(SAMPLE and (Path(SAMPLE) / 'plt00030').is_dir() and (Path(SAMPLE) / 'plt2d00030').is_dir(),
                     'set ERF_HILL_RUN to a run of the README command')
class TestRun(unittest.TestCase):
    def test_every_code_cell_runs_on_the_sample(self):
        code = '\n\n'.join(c for c in cells('code'))
        self.assertNotIn('%', ''.join(re.findall(r'^\s*%.*$', code, re.M)), 'no IPython magics: cells run as plain Python')
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / 'cells.py'
            script.write_text(code)
            env = {**os.environ, 'MPLBACKEND': 'Agg', 'ERF_HILL_RUN': str(Path(SAMPLE).resolve()),
                   'PYTHONPATH': str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')}
            r = subprocess.run([sys.executable, str(script)], cwd=d, env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
            self.assertIn('heights rebuilt from Nu_nd match z_phys', r.stdout)
            self.assertRegex(r.stdout, r'readers used: \S')


if __name__ == '__main__':
    unittest.main()
