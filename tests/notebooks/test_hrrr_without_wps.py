"""notebooks/generate_inputs_from_hrrr_without_wps.ipynb, the experimental HRRR -> ERF route without WPS (route 5), checked offline:
- it says it is experimental and not yet verified, and every cell that downloads says how much;
- every erftools call it makes exists, with the keywords it passes;
- its grid cells give a geo_em grid (erftools.geog's GridSpec) that terrain_remap.check_geogrid_grid accepts for its ERF grid;
- its geo_em preset takes terrain from 3DEP;
- the repository README points to it.
Nothing is downloaded.

    python tests/notebooks/test_hrrr_without_wps.py
"""
import ast
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NOTEBOOK = ROOT / 'notebooks' / 'generate_inputs_from_hrrr_without_wps.ipynb'


def nb():
    return json.loads(NOTEBOOK.read_text())


def code_cells(tag=None):
    return [''.join(c['source']) for c in nb()['cells']
            if c['cell_type'] == 'code' and (tag is None or tag in c.get('metadata', {}).get('tags', []))]


class TestNotes(unittest.TestCase):
    def test_it_says_it_is_experimental_and_unverified(self):
        first = ''.join(nb()['cells'][0]['source'])
        self.assertIn('Experimental', first)
        self.assertIn('not yet verified', first)
        self.assertIn('#5511', first)

    def test_every_download_cell_states_its_size(self):
        cells = nb()['cells']
        downloads = [i for i, c in enumerate(cells) if 'download' in c.get('metadata', {}).get('tags', [])]
        self.assertGreaterEqual(len(downloads), 3)                          # geo_em sources, the first HRRR hour, the boundary hours
        for i in downloads:
            before = ''.join(cells[i - 1]['source']) + ''.join(cells[i]['source'])
            self.assertRegex(before, r'\d+(\.\d+)? ?(MB|GB)', f'cell {i} downloads without saying how much')

    def test_the_readme_points_to_it(self):
        self.assertIn('notebooks/generate_inputs_from_hrrr_without_wps.ipynb', (ROOT / 'README.md').read_text())


class TestCalls(unittest.TestCase):
    MODULES = {
        'terrain_remap': 'erftools.preprocessing.terrain_remap',
        'noahmp_input': 'erftools.preprocessing.noahmp_input',
        'hrrr_land': 'erftools.preprocessing.hrrr_land',
        'geog_presets': 'erftools.geog.presets',
        'geog_pipeline': 'erftools.geog.pipeline',
        'geog_writer': 'erftools.geog.writer',
    }
    SNAPSHOT_METHODS = {'clip', 'calculate', 'set_output_grid', 'to_wrfinput', 'to_wrfbdy'}

    def calls(self):
        for src in code_cells():
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Call):
                    yield node

    def test_every_module_call_exists_with_its_keywords(self):
        import importlib
        seen = set()
        for call in self.calls():
            f = call.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in self.MODULES:
                mod = importlib.import_module(self.MODULES[f.value.id])
                self.assertTrue(hasattr(mod, f.attr), f'{self.MODULES[f.value.id]} has no {f.attr}')
                fn = getattr(mod, f.attr)
                if callable(fn) and not isinstance(fn, type):
                    inspect.signature(fn).bind_partial(*[None] * len(call.args), **{k.arg: None for k in call.keywords if k.arg})
                seen.add(f'{f.value.id}.{f.attr}')
        for needed in ('terrain_remap.read_geogrid', 'terrain_remap.check_geogrid_grid', 'terrain_remap.remap_snapshot',
                       'terrain_remap.add_geogrid_land_fields', 'noahmp_input.add_noahmp_land_state',
                       'noahmp_input.check_noahmp_inputs', 'hrrr_land.read_hrrr_land', 'geog_pipeline.run',
                       'geog_writer.write_geo_em', 'geog_presets.get'):
            self.assertIn(needed, seen)

    def test_the_hrrr_calls_exist(self):
        from erftools.preprocessing import NativeHRRR
        from erftools.preprocessing.hrrr import combine_wrfbdy  # noqa: F401
        names = {c.func.attr for c in self.calls() if isinstance(c.func, ast.Attribute)}
        for m in self.SNAPSHOT_METHODS:
            self.assertIn(m, names)
            self.assertTrue(hasattr(NativeHRRR, m), m)
        self.assertIn('subset', inspect.signature(NativeHRRR.__init__).parameters)

    def test_the_preset_takes_terrain_from_3dep(self):
        from erftools.geog import presets
        src = '\n'.join(code_cells())
        self.assertIn("geog_presets.get('slope_limited_3dep')", src)
        self.assertIn('3dep', json.dumps(presets.get('slope_limited_3dep'), default=str).lower())


class TestGrid(unittest.TestCase):
    def test_the_geo_em_grid_matches_the_erf_grid(self):
        import numpy as np
        import xarray as xr
        from erftools.geog.grid import ModelGrid
        from erftools.preprocessing import terrain_remap
        ns = {'__name__': '__main__'}
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                for src in code_cells('offline'):
                    exec(compile(src, 'cell', 'exec'), ns)
                spec = json.loads(Path(ns['GRID_JSON']).read_text())
            finally:
                os.chdir(cwd)
        mg = ModelGrid(ns['geog_grid'])
        h = ns['geog_grid'].halo
        ny, nx = ns['geog_grid'].ny, ns['geog_grid'].nx
        patch = {'M': (slice(h, h + ny), slice(h, h + nx)), 'U': (slice(h, h + ny), slice(h, h + nx + 1)),
                 'V': (slice(h, h + ny + 1), slice(h, h + nx))}
        dims = {'M': ('south_north', 'west_east'), 'U': ('south_north', 'west_east_stag'), 'V': ('south_north_stag', 'west_east')}
        geo = xr.Dataset({f'{v}_{s}': (dims[s], np.asarray(mg.fields[f'{v}_{s}'], float)[patch[s]])
                          for s in 'MUV' for v in ('XLAT', 'XLONG')})
        rec = terrain_remap.check_geogrid_grid(geo, ns['grid'])
        self.assertTrue(rec['pass'], rec)
        self.assertEqual((spec['e_we'], spec['e_sn']), (nx + 1, ny + 1))


if __name__ == '__main__':
    unittest.main()
