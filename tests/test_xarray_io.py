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
# The engines erftools may pass: the backend classes of erftools.xarray_io. xarray_io itself, which defines them and routes
# cfgrib.open_datasets through them, is checked by running it (here and in tests/preprocessing/test_hrrr_subset.py).
BACKENDS = {'NETCDF4', 'cfgrib_engine'}
POLICY = PACKAGE / 'xarray_io.py'


def _backend(node):
    """Whether an engine= expression is one of erftools.xarray_io's backends: NETCDF4 or cfgrib_engine(), by name or
    as an attribute of the module."""
    if isinstance(node, ast.Call):
        node = node.func
    name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
    return name in BACKENDS


def no_sweep():
    """Make xarray's plugin sweep (list_engines) fail, so a call that would run it raises instead."""
    def sweep(*args, **kwargs):
        raise AssertionError('xarray loaded every backend plugin to choose an engine')
    return mock.patch('xarray.backends.plugins.list_engines', sweep)


class EveryOpenNamesItsBackend(unittest.TestCase):
    def test_every_xarray_open_in_erftools_passes_a_backend_class(self):
        bad = []
        for path in sorted(PACKAGE.rglob('*.py')):
            if path == POLICY:
                continue
            # bytes, so the file's own encoding (UTF-8) is used whatever the locale
            for node in ast.walk(ast.parse(path.read_bytes(), str(path))):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                    continue
                where = f'{path.relative_to(PACKAGE.parent)}:{node.lineno}'
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else None
                if owner in ('cfgrib', 'xarray_store') and node.func.attr in ('open_dataset', 'open_datasets'):
                    bad.append(f'{where}: {owner}.{node.func.attr} names the engine, so xarray loads every backend plugin; '
                               'use erftools.xarray_io.open_grib_datasets')
                    continue
                if node.func.attr not in OPENERS:
                    continue
                engine = next((k.value for k in node.keywords if k.arg == 'engine'), None)
                if engine is None:
                    bad.append(f'{where}: no engine (xarray loads every backend plugin to choose one)')
                elif not _backend(engine):
                    bad.append(f'{where}: engine={ast.unparse(engine)}, not one of erftools.xarray_io\'s backend classes')
        self.assertEqual(bad, [])

    def test_the_scan_refuses_a_name_bound_to_an_engine_string(self):
        engine = ast.parse("xr.open_dataset(p, engine=engine)").body[0].value.keywords[0].value
        self.assertFalse(_backend(engine))
        for ok in ('NETCDF4', 'xarray_io.NETCDF4', 'cfgrib_engine()'):
            self.assertTrue(_backend(ast.parse(ok).body[0].value), ok)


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
