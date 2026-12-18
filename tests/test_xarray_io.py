"""erftools opens files with a named xarray backend class, so xarray never imports every installed backend plugin to
choose one (erf-model/erftools#121: with cfgrib and metpy both installed, that sweep crashed the interpreter at exit). The
source scan covers every reader; read_arm is also run, its module being light to import (the preprocessing package pulls in
the GRIB stack).

    python tests/test_xarray_io.py
"""
import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from erftools.observations.arm import read_arm

PACKAGE = Path(__file__).resolve().parents[1] / 'erftools'
OPENERS = {'open_dataset', 'load_dataset', 'open_mfdataset', 'open_dataarray', 'load_dataarray', 'open_datatree'}


def no_sweep():
    """Make xarray's plugin sweep (list_engines) fail, so a call that would run it raises instead."""
    def sweep(*args, **kwargs):
        raise AssertionError('xarray loaded every backend plugin to choose an engine')
    return mock.patch('xarray.backends.plugins.list_engines', sweep)


class EveryOpenNamesItsBackend(unittest.TestCase):
    def test_every_xarray_open_in_erftools_passes_a_backend_class(self):
        bad = []
        for path in sorted(PACKAGE.rglob('*.py')):
            for node in ast.walk(ast.parse(path.read_text(), str(path))):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in OPENERS):
                    continue
                engine = next((k.value for k in node.keywords if k.arg == 'engine'), None)
                where = f'{path.relative_to(PACKAGE.parent)}:{node.lineno}'
                if engine is None:
                    bad.append(f'{where}: no engine (xarray loads every backend plugin to choose one)')
                elif isinstance(engine, ast.Constant):
                    bad.append(f'{where}: engine={engine.value!r}, a name, not the backend class')
        self.assertEqual(bad, [])


class NoPluginSweep(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def write(self, name, ds):
        path = os.path.join(self.d.name, name)
        ds.to_netcdf(path, engine='netcdf4')   # writing takes the name; it never sweeps the read plugins
        return path

    def test_the_check_catches_a_default_engine_open(self):
        path = self.write('t.nc', xr.Dataset({'t': ('time', np.ones(3))}, coords={'time': np.arange(3)}))
        with no_sweep(), self.assertRaises(AssertionError):
            xr.open_dataset(path)

    def test_read_arm_loads_no_other_plugin(self):
        ds = xr.Dataset({'temp_mean': ('time', np.arange(4.0)), 'lat': 36.6, 'lon': -97.5},
                        coords={'time': np.arange(4)})
        files = [self.write('a.nc', ds.isel(time=slice(0, 2))), self.write('b.nc', ds.isel(time=slice(2, 4)))]
        with no_sweep():
            out = read_arm(files)
        np.testing.assert_array_equal(out['temp_mean'].values, np.arange(4.0))


if __name__ == '__main__':
    unittest.main()
