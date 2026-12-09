"""notebooks/arm_comparison: its README lists every example file there and names only files that exist, and the example runs
offline as the README says, on the constructed sample.

    python tests/notebooks/test_arm_comparison.py
"""
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOPIC = ROOT / 'notebooks' / 'arm_comparison'
README = (TOPIC / 'README.md').read_text()


def listed():
    """The backquoted file names in the README's "Plots in this directory" section."""
    section = README.split('## Plots in this directory', 1)[1].split('\n## ', 1)[0]
    return {m for m in re.findall(r'`([^`\s]+)`', section) if '.' in m or m.startswith('inputs_')}


def commands():
    block = README.split('## Run it', 1)[1].split('```shell', 1)[1].split('```', 1)[0]
    return [shlex.split(line) for line in block.replace('\\\n', ' ').splitlines() if line.strip()]


class TestReadme(unittest.TestCase):
    def test_every_listed_file_exists(self):
        self.assertEqual(sorted(f for f in listed() if not (TOPIC / f).exists()), [])

    def test_every_example_file_is_listed(self):
        present = {p.name for p in TOPIC.iterdir() if p.is_file() and p.name != 'README.md'}
        self.assertEqual(sorted(present - listed()), [])

    def test_the_inputs_lines_quote_every_value_with_a_space(self):
        # ERF's inputs reader splits a value at spaces: start_datetime = 2021-12-24 00:00:00 reads as the date alone and ERF stops.
        for line in (TOPIC / 'inputs_station_M1').read_text().splitlines():
            key, _, value = line.split('#', 1)[0].partition('=')
            if key.strip() == 'start_datetime':
                self.assertRegex(value.strip(), r'^"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d"$')

    def test_the_sample_is_said_to_be_made_up(self):
        self.assertIn('**made up**', README)
        self.assertIn('not ARM data', README)


class TestRun(unittest.TestCase):
    def test_the_readme_commands_run_offline_and_write_each_plot(self):
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, 'PYTHONPATH': str(ROOT), 'MPLBACKEND': 'Agg'}
            for argv in commands():
                if argv[:2] == ['python', 'make_sample.py']:
                    argv = [sys.executable, str(TOPIC / 'make_sample.py'), '--out', str(Path(d) / 'sample')] + argv[2:]
                else:
                    argv = [sys.executable] + argv[1:]
                r = subprocess.run(argv, cwd=d, env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            plots = Path(d) / 'plots'
            names = sorted(p.name for p in plots.glob('*.png'))
            self.assertEqual(names, ['station_vs_arm_M1_precipitation.png', 'station_vs_arm_M1_temperature.png',
                                     'station_vs_arm_M1_wind_speed_10m.png', 'taylor.png'])
            rec = json.loads((plots / 'station_vs_arm_M1_precipitation.json').read_text())
            self.assertEqual((rec['model_field'], rec['arm_variable']), ('precip_total_accum', 'accum_nrt'))
            self.assertLess(rec['stats']['n'], rec['stats']['model_times'] - 50)      # the gauge's four-hour gap is not paired
            self.assertNotIn('ARM data', ' '.join(i['name'] for i in rec['inputs']))


if __name__ == '__main__':
    unittest.main()
