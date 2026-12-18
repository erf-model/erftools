"""Tests of NativeHRRR's subset option: download only the records it reads, through Herbie's own search.

No network: Herbie runs for real, with priority=['local'], on a tiny wrfnat-like file and its .idx built with eccodes
(hrrr_grib_fixture.py) in Herbie's own save_dir layout. Herbie subsets a local file with the same .idx byte ranges it
requests from the archive, so the subset file is the one a download would write. Any socket connection fails the test.
Needs the grib extra (herbie-data, cfgrib, eccodes) and erftools' core dependencies.

    python -m pytest tests/preprocessing/test_hrrr_subset.py
"""
import contextlib
import functools
import io
import os
import socket
import sys
import tempfile
import unittest
import unittest.mock
from datetime import datetime
from pathlib import Path

try:
    import herbie  # noqa: F401
    import cfgrib  # noqa: F401
    import eccodes  # noqa: F401
except ImportError as missing:
    raise unittest.SkipTest(f'needs the grib extra: {missing}')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import xarray as xr
from herbie import Herbie

import hrrr_grib_fixture as fx
from erftools.preprocessing import hrrr

WHEN = datetime(2021, 12, 24, 12)
NAME = 'hrrr.t12z.wrfnatf00.grib2'


class _NoNetwork:
    def __enter__(self):
        self.saved = socket.socket.connect, socket.create_connection

        def refuse(*args, **kwargs):
            raise AssertionError('the test tried to reach the network')
        socket.socket.connect = refuse
        socket.create_connection = refuse
        return self

    def __exit__(self, *exc):
        socket.socket.connect, socket.create_connection = self.saved


class Case(unittest.TestCase):
    """A save_dir holding the fixture as Herbie stores HRRR, and a Herbie that reads only local files and records calls."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.save = Path(self.tmp.name)
        day = self.save / 'hrrr' / WHEN.strftime('%Y%m%d')
        day.mkdir(parents=True)
        self.grib = day / NAME
        self.idx = fx.write(self.grib)
        (day / (NAME + '.idx')).write_text(self.idx)
        self.calls = []
        test = self

        class Recorder(Herbie):
            def inventory(self, search=None, **kw):
                test.calls.append(('inventory', search))
                return super().inventory(search, **kw)

            def download(self, search=None, **kw):
                test.calls.append(('download', search))
                return super().download(search, **kw)
        self.patch = unittest.mock.patch.object(hrrr, 'Herbie', functools.partial(Recorder, priority=['local']))
        self.patch.start()
        self.net = _NoNetwork().__enter__()

    def tearDown(self):
        self.net.__exit__(None, None, None)
        self.patch.stop()
        self.tmp.cleanup()

    def downloads(self):
        return [search for kind, search in self.calls if kind == 'download']

    def drop_from_index(self, variable, level_suffix):
        """Rebuild the file and its .idx without the given records: an archive file that lacks them."""
        gone = [r for r in fx.records() if r[0] == variable and r[1].endswith(level_suffix)]
        self.left_out = getattr(self, 'left_out', []) + gone
        self.idx = fx.write(self.grib, self.left_out)
        (self.grib.parent / (NAME + '.idx')).write_text(self.idx)


class TestDefaultUnchanged(Case):
    def test_the_default_downloads_the_whole_file_as_before(self):
        h = hrrr.NativeHRRR(WHEN, save_dir=self.save)
        self.assertEqual(self.downloads(), [None])                 # one call, no search: the whole file
        self.assertNotIn('inventory', [kind for kind, _ in self.calls])
        self.assertIn('U', h.ds)

    def test_snow_and_canopy_water_keep_their_names_and_units(self):
        """The snow table moved into snowgribvars: the same names and scales as before (SNOWC from percent to a fraction)."""
        h = hrrr.NativeHRRR(WHEN, save_dir=self.save)
        raw = xr.open_dataset(self.grib, engine='cfgrib', backend_kwargs={'indexpath': ''},
                              filter_by_keys={'stepType': 'instant', 'typeOfLevel': 'surface'})
        for short, name, scale in (('sdwe', 'SNOW', 1.0), ('sde', 'SNOWH', 1.0), ('snowc', 'SNOWC', 0.01), ('cnwat', 'CANWAT', 1.0)):
            np.testing.assert_allclose(h.ds[name].values, raw[short].values * scale, err_msg=name)


class TestSubset(Case):
    def test_the_subset_asks_herbie_for_exactly_the_records_the_reader_needs(self):
        hrrr.NativeHRRR(WHEN, save_dir=self.save, subset=True)
        [search] = self.downloads()
        chosen = Herbie(WHEN, model='hrrr', product='nat', fxx=0, save_dir=self.save, priority=['local']).inventory(search)
        got = sorted(zip(chosen.variable, chosen.level))
        self.assertEqual(got, sorted(fx.NEEDED))                  # every needed record, and none of the extras
        self.assertFalse(set(fx.EXTRA) & set(got))

    def test_the_search_follows_varlist(self):
        self.assertIn('TMP', hrrr.native_search())
        self.assertNotIn('CLMR', hrrr.native_search(['HGT', 'TMP']))

    def test_the_reader_gives_the_same_fields_from_the_subset_as_from_the_whole_file(self):
        whole = hrrr.NativeHRRR(WHEN, save_dir=self.save)
        part = hrrr.NativeHRRR(WHEN, save_dir=self.save, subset=True)
        self.assertTrue(set(part.ds.data_vars) <= set(whole.ds.data_vars))
        # the whole file's only extra field is one the reader never uses (TKE on the hybrid levels)
        self.assertEqual(set(whole.ds.data_vars) - set(part.ds.data_vars), {'tke'})
        # nor are the extra hybrid fields a real 2021 wrfnat file holds (cloud cover, graupel, snow, TKE, ...): the subset
        # is exactly what the reader reads, and gaining a reader of one of these means adding it to native_search
        source = Path(hrrr.__file__).read_text()
        for name in ('tke', 'cc', 'grle', 'snmr', 'pmtc', 'pmtf'):
            self.assertNotIn(repr(name), source)
        for name in part.ds.data_vars:
            xr.testing.assert_identical(part.ds[name], whole.ds[name])
        np.testing.assert_array_equal(part.x1, whole.x1)
        np.testing.assert_array_equal(part.y1, whole.y1)

    def test_the_fields_the_erf_input_is_built_from_are_the_same_from_the_subset(self):
        """The notebook's steps (clip, then calculate: derived fields, the base state, the perturbations), on both files."""
        out = []
        for subset in (False, True):
            h = hrrr.NativeHRRR(WHEN, save_dir=self.save, subset=subset)
            x, y = h.x1, h.y1
            h.clip(x[0] + 1.0, x[-1] - 1.0, y[0] + 1.0, y[-1] - 1.0, inplace=True)
            with contextlib.redirect_stdout(io.StringIO()):
                h.calculate(check='warn')        # the synthetic fields are not in hydrostatic balance; both runs warn alike
            out.append(h.ds)
        whole, part = out
        for name in ('QVAPOR', 'T', 'THM', 'W', 'P_TOP', 'PB', 'P', 'ALB', 'AL', 'PHB', 'PH', 'MUB', 'MU', 'C1H', 'C4F',
                     'QCLOUD', 'QRAIN', 'U', 'V', 'HGT', 'PSFC', 'SST', 'LANDMASK', 'SNOW', 'SNOWH', 'SNOWC', 'CANWAT'):
            xr.testing.assert_identical(part[name], whole[name])
        self.assertEqual(set(whole.data_vars) - set(part.data_vars), {'tke'})

    def test_a_needed_record_missing_from_the_index_is_refused_before_any_download(self):
        self.drop_from_index('CLMR', 'hybrid level')
        with self.assertRaises(KeyError) as caught:
            hrrr.NativeHRRR(WHEN, save_dir=self.save, subset=True)
        self.assertIn('CLMR', str(caught.exception))
        self.assertEqual(self.downloads(), [])

    def test_an_index_that_spells_cloud_water_clwmr_is_read_as_with_clmr(self):
        # some HRRR hours name the hybrid cloud water CLWMR in the index (erftools#114); the GRIB records are the same
        whole = hrrr.NativeHRRR(WHEN, save_dir=self.save)
        (self.grib.parent / (NAME + '.idx')).write_text(self.idx.replace(':CLMR:', ':CLWMR:'))
        part = hrrr.NativeHRRR(WHEN, save_dir=self.save, subset=True)
        search = self.downloads()[-1]                             # the subset's download (the first is the whole file's)
        chosen = Herbie(WHEN, model='hrrr', product='nat', fxx=0, save_dir=self.save, priority=['local']).inventory(search)
        want = sorted(('CLWMR' if v == 'CLMR' else v, lev) for v, lev in fx.NEEDED)
        self.assertEqual(sorted(zip(chosen.variable, chosen.level)), want)
        xr.testing.assert_identical(part.ds['QCLOUD'], whole.ds['QCLOUD'])

    def test_missing_records_counts_either_spelling_of_cloud_water(self):
        inv = Herbie(WHEN, model='hrrr', product='nat', fxx=0, save_dir=self.save, priority=['local']).inventory()
        self.assertEqual(hrrr.missing_records(inv), [])
        clwmr = inv.assign(variable=inv.variable.replace('CLMR', 'CLWMR'))
        self.assertEqual(hrrr.missing_records(clwmr), [])
        neither = inv[inv.variable != 'CLMR']
        self.assertEqual(hrrr.missing_records(neither), ['CLMR:hybrid'])

    def test_the_hrrr_reads_load_no_other_xarray_plugin(self):
        # erftools#121: both GRIB reads pass cfgrib's backend class, so xarray never sweeps every installed plugin
        def sweep(*args, **kwargs):
            raise AssertionError('xarray loaded every backend plugin to choose an engine')
        with unittest.mock.patch('xarray.backends.plugins.list_engines', sweep):
            for subset in (False, True):
                self.assertIn('QCLOUD', hrrr.NativeHRRR(WHEN, save_dir=self.save, subset=subset).ds)

    def test_the_land_reader_loads_no_other_plugin_and_keeps_cfgrib_grouping(self):
        import cfgrib
        from erftools import xarray_io
        from erftools.preprocessing import hrrr_land
        keys = {'stepType': 'instant', 'typeOfLevel': 'surface'}
        plain = cfgrib.open_datasets(str(self.grib), backend_kwargs={'filter_by_keys': keys, 'indexpath': ''})

        def sweep(*args, **kwargs):
            raise AssertionError('xarray loaded every backend plugin to choose an engine')
        with unittest.mock.patch('xarray.backends.plugins.list_engines', sweep):
            ours = xarray_io.open_grib_datasets(str(self.grib), filter_by_keys=keys, indexpath='')
            land = hrrr_land.read_hrrr_land(str(self.grib))
        self.assertEqual(len(ours), len(plain))
        for a, b in zip(ours, plain):
            xr.testing.assert_identical(a, b)
        self.assertIn('HGT', land)
        from cfgrib import xarray_store
        self.assertEqual(xarray_store.open_dataset.__name__, 'open_dataset')   # cfgrib's own function is back

    def test_a_missing_required_surface_field_is_refused_too(self):
        self.drop_from_index('LAND', 'surface')
        with self.assertRaises(KeyError) as caught:
            hrrr.NativeHRRR(WHEN, save_dir=self.save, subset=True)
        self.assertIn('LAND', str(caught.exception))
        self.assertEqual(self.downloads(), [])

    def test_snow_and_canopy_water_are_optional_as_they_are_for_the_whole_file(self):
        for variable in ('WEASD', 'SNOD', 'SNOWC', 'CNWAT'):
            self.drop_from_index(variable, 'surface')
        h = hrrr.NativeHRRR(WHEN, save_dir=self.save, subset=True)
        self.assertNotIn('SNOW', h.ds)
        self.assertIn('PSFC', h.ds)


if __name__ == '__main__':
    unittest.main()
