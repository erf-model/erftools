"""Tests of erftools.postprocessing.plotting on constructed inputs in the real layouts:
- ERF station files as ERF's StationSampler writes them (the header lines follow Source/IO/ERF_StationSampler.cpp);
- ARM netCDF files with the variable names of the surface-meteorology (gucmetM1.b1) and Pluvio (gucwbpluvio2M1.a1) datastreams;
- tiny plotfiles in AMReX's on-disk format.
The slice tests need yt and xarray and are skipped without them.

    python tests/postprocessing/test_plotting.py
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from erftools.postprocessing import plotting as pl  # noqa: E402

T0 = pd.Timestamp('2021-12-24T00:00:00')
HEADER = ['# ERF station time series', '# format: erf-station-v1 0123abcd', '# station: M1', '# column 1: time [s]',
          "# column 2: UTC timestamp (%Y-%m-%d %H:%M:%S, with 'T' where the format has a space, so the column is one field)"]


TWO_D = {'precip_total_accum', 'precip_rain_accum', 'temperature_2m'}             # ERF's 2-D diagnostics: no height in the header


LOW = ' -- below the first cell center, so sampled there, at height=50 m when this file was started'


def station_file(path, fields, n=13, step_s=300, missing=(), low=()):
    """fields: {name: values (length n) or a function of the row index}; 3-D fields at 10 m above local terrain."""
    names = list(fields)
    lines = list(HEADER)
    for c, name in enumerate(names, 3):
        unit = {'temp': 'K', 'temperature_2m': 'K', 'precip_accum': 'mm', 'rain_accum': 'mm', 'precip_total_accum': 'kg/m^2'}.get(name, 'm/s')
        where = 'at x=100 y=200' + ('' if name in TWO_D else ', height=10 m above local terrain' + (LOW if name in low else ''))
        lines.append(f'# column {c}: {name} [{unit}] {where}'
                     + ('  [NOT AVAILABLE in this run: constant -999]' if name in missing else ''))
    lines.append('#')
    for i in range(n):
        t = T0 + pd.Timedelta(seconds=step_s * i)
        vals = [fields[f](i) if callable(fields[f]) else fields[f][i] for f in names]
        lines.append(f"{step_s * i} {t.strftime('%Y-%m-%dT%H:%M:%S')} " + ' '.join(repr(float(v)) for v in vals))
    Path(path).write_text('\n'.join(lines) + '\n')
    return path


def met_file(path, temps_c, wspd, drop=()):
    """One-minute surface meteorology, as gucmetM1.b1 lays it out."""
    times = pd.date_range(T0, periods=len(temps_c), freq='1min')
    t = np.array(temps_c, float)
    t[list(drop)] = -9999.0
    xr.Dataset({'temp_mean': ('time', t), 'wspd_vec_mean': ('time', np.array(wspd, float)), 'lat': 38.95, 'lon': -106.98, 'alt': 2886.0},
               coords={'time': times}, attrs={'datastream': 'gucmetM1.b1'}).to_netcdf(path)
    return path


def pluvio_file(path, per_minute, bucket_start=100.0):
    """One-minute Pluvio data, as gucwbpluvio2M1.a1 lays it out: accum_nrt the amount in each interval (the stamp is its end),
    pluvio_bucket_nrt the bucket's content."""
    times = pd.date_range(T0 + pd.Timedelta(minutes=1), periods=len(per_minute), freq='1min')
    amounts = np.array(per_minute, float)
    xr.Dataset({'accum_nrt': ('time', amounts), 'pluvio_bucket_nrt': ('time', bucket_start + np.cumsum(amounts)),
                'lat': 38.95, 'lon': -106.98, 'alt': 2886.0}, coords={'time': times}, attrs={'datastream': 'gucwbpluvio2M1.a1'}).to_netcdf(path)
    return path


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.met = str(met_file(self.d / 'gucmetM1.b1.20211224.000000.cdf', [1.0] * 61, [4.0] * 61))

    def tearDown(self):
        self.tmp.cleanup()

    def station(self, fields, **kw):
        return str(station_file(self.d / 'Station_M1.txt', fields, **kw))


class TestStationFile(Base):
    def test_the_columns_are_read_as_erf_writes_them(self):
        s = pl.read_station(self.station({'temp': lambda i: 275.0, 'wind_speed': lambda i: 5.0}))
        self.assertEqual(s['station'], 'M1')
        self.assertEqual(sorted(s['columns']), [('temp', 10), ('wind_speed', 10)])
        self.assertEqual(len(s['time']), 13)

    def test_a_column_marked_not_available_is_left_out(self):
        s = pl.read_station(self.station({'temp': lambda i: 275.0, 'rain_accum': lambda i: -999.0}, missing=('rain_accum',)))
        self.assertNotIn(('rain_accum', 10), s['columns'])

    def test_a_file_that_is_not_an_erf_station_file_is_refused(self):
        (self.d / 'other.txt').write_text('# something else\n1 2 3\n')
        with self.assertRaises(ValueError):
            pl.read_station(self.d / 'other.txt')


class TestWindNames(Base):
    """ERF's station field names (Docs: Inputs, Station Time Series): wind_speed is the horizontal speed; u_east and v_north its
    components; magvel the 3-D speed."""

    def bias(self, fields):
        return pl.station_series(self.station(fields), [self.met], 'wind_speed_10m', outdir=self.d)

    def test_wind_speed_is_read_by_its_erf_name(self):
        rec = self.bias({'wind_speed': lambda i: 5.0})
        self.assertEqual(rec['model_field'], 'wind_speed')
        self.assertAlmostEqual(rec['stats']['bias'], 1.0, places=6)        # 5 against 4

    def test_the_east_and_north_components_give_the_speed(self):
        rec = self.bias({'u_east': lambda i: 3.0, 'v_north': lambda i: 4.0})
        self.assertEqual(rec['model_field'], 'u_east+v_north')
        self.assertAlmostEqual(rec['stats']['bias'], 1.0, places=6)

    def test_wind_speed_is_preferred_to_magvel_and_magvel_carries_a_caveat(self):
        self.assertEqual(self.bias({'magvel': lambda i: 9.0, 'wind_speed': lambda i: 5.0})['model_field'], 'wind_speed')
        rec = self.bias({'magvel': lambda i: 5.0})
        self.assertEqual(rec['model_field'], 'magvel')
        self.assertIn('3-D speed', rec['caveats'][0])

    def test_a_station_without_any_wind_field_names_what_it_needs(self):
        with self.assertRaises(KeyError) as e:
            self.bias({'temp': lambda i: 275.0})
        self.assertIn('wind_speed', str(e.exception))


class TestTemperature(Base):
    def test_bias_in_celsius_and_the_numbers_in_the_title_and_sidecar(self):
        rec = pl.station_series(self.station({'temp': lambda i: 273.15 + 2.0 + 0.1 * i}), [self.met], 'temperature', outdir=self.d, run_id='r1')
        self.assertAlmostEqual(rec['stats']['bias'], np.mean([1.0 + 0.1 * i for i in range(13)]), places=6)
        self.assertEqual(rec['stats']['n'], 13)
        self.assertIn('bias +1.6', rec['title'])
        side = json.loads((self.d / 'station_vs_arm_M1_temperature.json').read_text())
        self.assertEqual([i['name'] for i in side['inputs']], ['Station_M1.txt', 'gucmetM1.b1.20211224.000000.cdf'])
        self.assertTrue(all(len(i['sha256']) == 64 for i in side['inputs']))
        self.assertIn('height mismatch', side['caveats'][0])
        self.assertTrue((self.d / 'station_vs_arm_M1_temperature.png').exists())

    def test_a_sample_just_after_a_model_time_is_paired(self):
        # ARM samples only one minute after each model time (00:01, 00:06, ..., 00:56): inside a +/-150 s window, outside a one-sided one.
        met_file(self.met, [1.0] * 61, [4.0] * 61, drop=[m for m in range(61) if m % 5 != 1])
        rec = pl.station_series(self.station({'temp': lambda i: 275.0}), [self.met], 'temperature', outdir=self.d)
        self.assertEqual(rec['stats']['n'], 12)

    def test_the_2m_diagnostic_is_preferred_and_matches_the_arm_height(self):
        rec = pl.station_series(self.station({'temp': lambda i: 280.0, 'temperature_2m': lambda i: 275.0}), [self.met], 'temperature',
                                outdir=self.d)
        self.assertEqual((rec['model_field'], rec['heights']['model_m']), ('temperature_2m', 2))
        self.assertFalse(any('height mismatch' in c for c in rec['caveats']))

    def test_a_2d_diagnostic_written_as_minus_999_falls_back(self):
        rec = pl.station_series(self.station({'temp': lambda i: 275.0, 'temperature_2m': lambda i: -999.0}), [self.met], 'temperature',
                                outdir=self.d)
        self.assertEqual(rec['model_field'], 'temp')

    def test_a_height_below_the_first_cell_centre_is_said_in_the_caveats_and_sidecar(self):
        # as ERF 837f10c0 writes it when height_agl is below the lowest cell centre (seen in a real run with 100 m cells)
        rec = pl.station_series(self.station({'temp': lambda i: 275.0}, low=('temp',)), [self.met], 'temperature', outdir=self.d)
        self.assertIn('requested 10 m is below the first cell centre: ERF sampled at 50 m', rec['caveats'][0])
        self.assertEqual((rec['heights']['model_m'], rec['heights']['model_sampled_m']), (10, 50.0))

    def test_a_height_at_or_above_the_first_cell_centre_has_no_such_caveat(self):
        rec = pl.station_series(self.station({'temp': lambda i: 275.0}), [self.met], 'temperature', outdir=self.d)
        self.assertFalse(any('first cell centre' in c for c in rec['caveats']))
        self.assertEqual(rec['heights']['model_sampled_m'], 10)

    def test_arm_missing_values_are_not_paired(self):
        met_file(self.met, [1.0] * 61, [4.0] * 61, drop=range(0, 3))       # the first model time has no ARM within 150 s
        rec = pl.station_series(self.station({'temp': lambda i: 275.0}), [self.met], 'temperature', outdir=self.d)
        self.assertEqual(rec['stats']['n'], 12)


class TestPrecipitation(Base):
    """An hour of model output every 5 min against one-minute Pluvio data; 0.1 mm in each observed minute, so 0.5 mm every 5 min."""

    def setUp(self):
        super().setUp()
        self.pluvio = str(pluvio_file(self.d / 'gucwbpluvio2M1.a1.20211224.000000.nc', [0.1] * 60))

    def plot(self, fields, **kw):
        return pl.station_series(self.station(fields), [self.pluvio], 'precipitation', outdir=self.d, **kw)

    def test_interval_amounts_are_summed_and_paired_by_the_interval_end(self):
        # The first observed stamp ends the minute 00:00-00:01, so model time 00:00 has no observation at or before it and is not
        # paired; from 00:05 to 01:00 the gauge gains 0.1 mm a minute (5.5 mm), the model 0.6 mm every 5 min (6.6 mm).
        rec = self.plot({'precip_accum': lambda i: 0.6 * i})
        self.assertEqual(rec['arm_variable'], 'accum_nrt')
        self.assertEqual(rec['stats']['n'], 12)
        self.assertAlmostEqual(rec['stats']['observed_total'], 5.5, places=6)
        self.assertAlmostEqual(rec['stats']['model_total'], 6.6, places=6)
        self.assertIn('interval end', rec['pairing'])

    def test_a_sample_stamped_after_the_model_time_is_not_used(self):
        # Halve the first 5-min interval's amounts: the 00:05 value must come from the stamp at 00:05, not from a later one.
        pluvio_file(self.pluvio, [0.05] * 5 + [0.1] * 55)
        rec = self.plot({'precip_accum': lambda i: 0.6 * i})
        self.assertAlmostEqual(rec['stats']['observed_total'], 5.5, places=6)     # 0.25 at 00:05, 5.75 at 01:00

    def test_the_bucket_content_is_the_other_choice_and_is_not_summed(self):
        rec = self.plot({'precip_accum': lambda i: 0.5 * i}, arm_variable='pluvio_bucket_nrt')
        self.assertEqual(rec['arm_variable'], 'pluvio_bucket_nrt')
        self.assertAlmostEqual(rec['stats']['observed_total'], 5.5, places=6)

    def test_the_2d_total_is_read_without_a_height_and_preferred(self):
        s = pl.read_station(self.station({'precip_total_accum': lambda i: 0.6 * i}))
        self.assertIn(('precip_total_accum', None), s['columns'])
        rec = self.plot({'precip_accum': lambda i: 0.0, 'precip_total_accum': lambda i: 0.6 * i})
        self.assertEqual(rec['model_field'], 'precip_total_accum')
        self.assertAlmostEqual(rec['stats']['model_total'], 6.6, places=6)
        self.assertIsNone(rec['heights']['model_m'])                         # a 2-D field has no height

    def test_precip_accum_is_preferred_and_rain_only_carries_a_caveat(self):
        self.assertEqual(self.plot({'rain_accum': lambda i: 0.0, 'precip_accum': lambda i: 0.5 * i})['model_field'], 'precip_accum')
        rec = self.plot({'rain_accum': lambda i: 0.5 * i})
        self.assertEqual(rec['model_field'], 'rain_accum')
        self.assertIn('rain only', rec['caveats'][0])

    def test_the_title_gives_the_totals(self):
        self.assertIn('model total 6.6 mm, observed total 5.5 mm', self.plot({'precip_accum': lambda i: 0.6 * i})['title'])


class TestTaylorStats(unittest.TestCase):
    def test_a_perfect_model_sits_on_the_observed_point(self):
        obs = np.sin(np.linspace(0, 6, 50))
        s = pl.taylor_stats(obs.copy(), obs)
        self.assertAlmostEqual(s['std_ratio'], 1.0)
        self.assertAlmostEqual(s['correlation'], 1.0)
        self.assertAlmostEqual(s['centered_rmse'], 0.0)

    def test_the_centred_rms_is_normalised_and_ignores_a_bias(self):
        obs = np.sin(np.linspace(0, 6, 50))
        s = pl.taylor_stats(2 * obs + 5.0, obs)
        self.assertAlmostEqual(s['std_ratio'], 2.0)
        self.assertAlmostEqual(s['correlation'], 1.0)
        self.assertAlmostEqual(s['centered_rmse'], 1.0)

    def test_the_law_of_cosines_holds(self):
        rng = np.random.default_rng(3)
        obs = rng.normal(size=200)
        s = pl.taylor_stats(0.6 * obs + rng.normal(scale=0.5, size=200), obs)
        self.assertAlmostEqual(s['centered_rmse'] ** 2, 1 + s['std_ratio'] ** 2 - 2 * s['std_ratio'] * s['correlation'], places=10)

    def test_a_constant_observation_is_refused(self):
        with self.assertRaises(ValueError):
            pl.taylor_stats([1.0, 2.0, 3.0], [4.0, 4.0, 4.0])


class TestTaylorPlot(Base):
    def test_one_point_per_station_and_variable_with_its_numbers_and_inputs(self):
        st = self.station({'temp': lambda i: 273.15 + 2.0 + 0.1 * i, 'wind_speed': lambda i: 4.0 + 0.2 * i})
        met_file(self.met, [1.0 + 0.05 * (i // 5) for i in range(61)], [4.0 + 0.04 * i for i in range(61)])
        rec = pl.taylor([(st, [self.met], 'temperature'), (st, [self.met], 'wind_speed_10m')], outdir=self.d, run_id='r1')
        self.assertEqual([(p['station'], p['variable']) for p in rec['points']], [('M1', 'temperature'), ('M1', 'wind_speed_10m')])
        self.assertTrue(all(p['n'] == 13 for p in rec['points']))
        self.assertIn('1. M1 temperature: R=', rec['title'])
        side = json.loads((self.d / 'taylor_r1.json').read_text())
        self.assertEqual(sorted(i['name'] for i in side['inputs']), ['Station_M1.txt', 'gucmetM1.b1.20211224.000000.cdf'])
        self.assertTrue((self.d / 'taylor_r1.png').exists())


def _have(*modules):
    try:
        for m in modules:
            __import__(m)
        return True
    except ImportError:
        return False


NAMES = ['density', 'theta', 'qv']


def write_plotfile(path, cells, boxes=None, header_minmax=None, time=3600.0, dx=(100.0, 100.0, 50.0)):
    """A single-level plotfile in AMReX's on-disk format: cells shaped (ncomp, nz, ny, nx); boxes [(lo, hi)] in (x, y, z) cells."""
    nc, nz, ny, nx = cells.shape
    lvl = path / 'Level_0'
    lvl.mkdir(parents=True)
    boxes = boxes or [((0, 0, 0), (nx - 1, ny - 1, nz - 1))]
    head = ['HyperCLaw-V1.1', str(nc), *NAMES[:nc], '3', repr(time), '0', '0.0 0.0 0.0', f'{nx * dx[0]} {ny * dx[1]} {nz * dx[2]}', '',
            f'((0,0,0) ({nx - 1},{ny - 1},{nz - 1}) (0,0,0))', '0', f'{dx[0]} {dx[1]} {dx[2]}', '0', '0', f'0 {len(boxes)} {time!r}', '0']
    for lo, hi in boxes:
        head += [f'{lo[a] * dx[a]} {(hi[a] + 1) * dx[a]}' for a in range(3)]
    (path / 'Header').write_text('\n'.join(head + ['Level_0/Cell']) + '\n')
    fab_lines, mins, maxs = [], [], []
    for n, (lo, hi) in enumerate(boxes):
        box = f'(({lo[0]},{lo[1]},{lo[2]}) ({hi[0]},{hi[1]},{hi[2]}) (0,0,0))'
        part = cells[:, lo[2]:hi[2] + 1, lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
        fab = f'FAB ((8, (64 11 52 0 1 12 0 1023)),(8, (8 7 6 5 4 3 2 1))){box} {nc}\n'.encode()
        (lvl / f'Cell_D_{n:05d}').write_bytes(fab + np.ascontiguousarray(part).astype('<f8').tobytes())
        fab_lines.append((box, f'FabOnDisk: Cell_D_{n:05d} 0'))
        mins.append([part[c].min() for c in range(nc)])
        maxs.append([part[c].max() for c in range(nc)])
    if header_minmax:
        mins, maxs = header_minmax
    row = lambda vals: ','.join(repr(float(x)) for x in vals) + ','  # noqa: E731
    lines = ['1', '1', str(nc), '0', f'({len(boxes)} 0', *[b for b, _ in fab_lines], ')', str(len(boxes)), *[f for _, f in fab_lines], '',
             f'{len(boxes)},{nc}', *[row(m) for m in mins], '', f'{len(boxes)},{nc}', *[row(m) for m in maxs]]
    (lvl / 'Cell_H').write_text('\n'.join(lines) + '\n')
    return path


def field(nz=4, ny=3, nx=5):
    z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(float)
    return np.stack([1.0 + 0.0 * x, 300.0 + x + 10 * y + 100 * z, 5e-4 * (1 + x)])


@unittest.skipUnless(_have('yt', 'xarray'), 'the slices read plotfiles through yt')
class TestSlices(unittest.TestCase):
    def test_the_slices_their_numbers_and_the_sidecar(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_plotfile(Path(d) / 'plt03600', field())
            rec = pl.slices(p, 'theta', outdir=d, k=2, j=1, run_id='r1')
            self.assertEqual(rec['slice'], {'k': 2, 'j': 1})
            self.assertEqual(rec['horizontal'], {'min': 300.0 + 200, 'max': 300.0 + 4 + 20 + 200})
            self.assertEqual(rec['vertical'], {'min': 310.0, 'max': 314.0 + 300})
            self.assertTrue(rec['writer_minmax_checked'])
            self.assertEqual(rec['time_s'], 3600.0)
            side = json.loads((Path(d) / 'slices_theta_plt03600.json').read_text())
            self.assertEqual([i['name'] for i in side['inputs']], ['Header', 'Level_0/Cell_H', 'Level_0/Cell_D_00000'])
            self.assertTrue((Path(d) / 'slices_theta_plt03600.png').exists())

    def test_two_boxes_give_the_same_slices(self):
        with tempfile.TemporaryDirectory() as d:
            one = pl.slices(write_plotfile(Path(d) / 'plt1', field()), 'theta', outdir=d, k=2, j=1)
            two = pl.slices(write_plotfile(Path(d) / 'plt2', field(), boxes=[((0, 0, 0), (1, 2, 3)), ((2, 0, 0), (4, 2, 3))]), 'theta',
                            outdir=d, k=2, j=1)
            self.assertEqual((one['horizontal'], one['vertical']), (two['horizontal'], two['vertical']))

    def test_a_misread_is_caught_by_the_writers_min_and_max(self):
        with tempfile.TemporaryDirectory() as d:
            cells = field()
            mins = [[cells[c].min() for c in range(3)]]
            maxs = [[cells[c].max() + 1.0 for c in range(3)]]               # the writer's record says something the data do not
            p = write_plotfile(Path(d) / 'plt', cells, header_minmax=(mins, maxs))
            with self.assertRaises(pl.PlotfileCheckFailed):
                pl.slices(p, 'theta', outdir=d)
            self.assertFalse(pl.slices(p, 'theta', outdir=d, check=False)['writer_minmax_checked'])

    def test_a_small_value_keeps_its_digits_in_the_title(self):
        with tempfile.TemporaryDirectory() as d:
            rec = pl.slices(write_plotfile(Path(d) / 'plt', field()), 'qv', outdir=d)
            self.assertIn('horizontal k=2: min 0.0005 max 0.0025', rec['title'])
            self.assertIn('vertical j=1: min 0.0005 max 0.0025', rec['title'])

    def test_an_unknown_variable_or_index_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_plotfile(Path(d) / 'plt', field())
            with self.assertRaises(KeyError):
                pl.slices(p, 'temp', outdir=d)
            with self.assertRaises(IndexError):
                pl.slices(p, 'theta', outdir=d, k=9)


class TestReview(Base):
    """Cases from the review of the first draft."""

    def test_an_all_missing_field_falls_back_to_the_next_one(self):
        rec = pl.station_series(self.station({'wind_speed': lambda i: -999.0, 'u_east': lambda i: 3.0, 'v_north': lambda i: 4.0}),
                                [self.met], 'wind_speed_10m', outdir=self.d)
        self.assertEqual(rec['model_field'], 'u_east+v_north')

    def test_missing_gauge_intervals_are_counted_and_said(self):
        per_minute = [0.1] * 60
        per_minute[20:23] = [-9999.0] * 3                                  # three minutes with no value, inside the paired span
        pluvio = str(pluvio_file(self.d / 'gucwbpluvio2M1.a1.20211224.000000.nc', per_minute))
        rec = pl.station_series(self.station({'precip_accum': lambda i: 0.6 * i}), [pluvio], 'precipitation', outdir=self.d)
        self.assertEqual(rec['stats']['observed_missing_intervals'], 3)
        self.assertTrue(any('3 of the gauge' in c and 'counted as no precipitation' in c for c in rec['caveats']), rec['caveats'])
        full = pl.station_series(self.station({'precip_accum': lambda i: 0.6 * i}),
                                 [str(pluvio_file(self.d / 'full.nc', [0.1] * 60))], 'precipitation', outdir=self.d)
        self.assertEqual(full['stats']['observed_missing_intervals'], 0)
        self.assertFalse(any('counted as no precipitation' in c for c in full['caveats']))

    def test_one_skipped_model_time_breaks_the_line(self):
        model_t = np.arange(6) * 300.0
        self.assertEqual(pl.line_breaks(np.array([0, 300, 900, 1200, 1500.0]), model_t).tolist(), [False, False, True, False, False])
        self.assertFalse(pl.line_breaks(model_t, model_t).any())

    def test_the_legend_gives_the_height_erf_sampled(self):
        rec = pl.station_series(self.station({'temp': lambda i: 275.0}, low=('temp',)), [self.met], 'temperature', outdir=self.d)
        self.assertIn('50 m', rec['legend']['model'])
        self.assertIn('requested 10 m', rec['legend']['model'])
        plain = pl.station_series(self.station({'temp': lambda i: 275.0}), [self.met], 'temperature', outdir=self.d)
        self.assertEqual(plain['legend']['model'], 'ERF temp (10 m)')

    def test_a_taylor_point_without_matched_times_is_refused(self):
        st = self.station({'temp': lambda i: 275.0 + i})
        met_file(self.met, [1.0] * 61, [4.0] * 61, drop=range(61))
        with self.assertRaises(ValueError) as e:
            pl.taylor([(st, [self.met], 'temperature')], outdir=self.d)
        self.assertIn('no model time', str(e.exception))

    def test_inputs_with_the_same_name_are_all_kept(self):
        (self.d / 'a').mkdir()
        (self.d / 'b').mkdir()
        met_file(self.met, [1.0 + 0.05 * (i // 5) for i in range(61)], [4.0] * 61)
        a = str(station_file(self.d / 'a' / 'Station_M1.txt', {'temp': lambda i: 275.0 + 0.1 * i}))
        b = str(station_file(self.d / 'b' / 'Station_M1.txt', {'temp': lambda i: 275.0 + 0.2 * i}))
        rec = pl.taylor([(a, [self.met], 'temperature'), (b, [self.met], 'temperature')], outdir=self.d)
        names = [i['name'] for i in rec['inputs']]
        self.assertEqual(names.count('Station_M1.txt'), 2)
        self.assertEqual(names.count('gucmetM1.b1.20211224.000000.cdf'), 1)

    def test_a_negative_correlation_opens_the_angle_to_180_degrees(self):
        met_file(self.met, [1.0 + 0.05 * (i // 5) for i in range(61)], [4.0] * 61)
        st = self.station({'temp': lambda i: 280.0 - 0.1 * i})
        rec = pl.taylor([(st, [self.met], 'temperature')], outdir=self.d)
        self.assertLess(rec['points'][0]['correlation'], 0)
        self.assertEqual(rec['angle_range_deg'], [0, 180])
        up = pl.taylor([(self.station({'temp': lambda i: 280.0 + 0.1 * i}), [self.met], 'temperature')], outdir=self.d)
        self.assertEqual(up['angle_range_deg'], [0, 90])


@unittest.skipUnless(_have('yt', 'xarray'), 'the slices read plotfiles through yt')
class TestSlicesReview(unittest.TestCase):
    def test_a_refined_plotfile_is_refused_with_a_reason(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_plotfile(Path(d) / 'plt', field())
            head = (p / 'Header').read_text().splitlines()
            finest = 2 + 3 + 2                                               # version, ncomp, 3 names, dim, time, then finest level
            self.assertEqual(head[finest], '0')
            head[finest] = '1'
            (p / 'Header').write_text('\n'.join(head) + '\n')
            with self.assertRaises(ValueError) as e:
                pl.slices(p, 'theta', outdir=d)
            self.assertIn('refined', str(e.exception))


if __name__ == '__main__':
    unittest.main()
