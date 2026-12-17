"""Tests of the plausibility masking in erftools.postprocessing.plotting: ERF's fill value, exact or smeared by the station sampler, and
values outside a field's physical range are masked as missing and counted in the sidecar; a column mostly masked is flagged, never
replaced by another field; a wrong value that looks physical is left alone.

TDD: written before the code.

    python tests/postprocessing/test_plausible.py
"""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_plotting import Base, met_file, pl  # the synthetic ERF station and ARM files of the plotting tests


def with_rows(value, rows, other):
    return lambda i: value if i in rows else other


class Fill(Base):
    def test_the_exact_fill_is_masked_and_counted(self):
        st = pl.read_station(self.station({'temp': with_rows(-999.0, (3, 4), 275.0)}))
        self.assertEqual(int(np.isnan(st['columns'][('temp', 10)]).sum()), 2)
        self.assertEqual(st['masked'][('temp', 10)], {'fill': 2, 'out_of_range': 0, 'n': 13})

    def test_a_fill_smeared_by_the_station_sampler_is_masked_as_fill(self):
        st = pl.read_station(self.station({'temperature_2m': with_rows(-998.67, (1, 5, 9), 275.0), 'temp': lambda i: 276.0}))
        self.assertEqual(st['masked'][('temperature_2m', None)], {'fill': 3, 'out_of_range': 0, 'n': 13})

    def test_a_value_exactly_the_band_from_the_fill_is_fill(self):
        for value in (-997.0, -1001.0):                               # 'within 2' of -999 includes the edges; theta has no range to catch it
            with self.subTest(value=value):
                st = pl.read_station(self.station({'theta': with_rows(value, (4,), 300.0)}))
                self.assertEqual(st['masked'][('theta', 10)], {'fill': 1, 'out_of_range': 0, 'n': 13})

    def test_a_value_far_from_the_fill_is_not_counted_as_fill(self):
        st = pl.read_station(self.station({'temp': with_rows(-990.0, (2,), 275.0)}))
        self.assertEqual(st['masked'][('temp', 10)], {'fill': 0, 'out_of_range': 1, 'n': 13})

    def test_a_fill_mixed_in_with_more_weight_is_out_of_range_not_fill(self):
        # half -999 and half 280 K arrives as about -360: masked by the temperature range, counted as out of range, and a column of it is
        # refused (check the ERF output) rather than falling through as an all-fill column does
        mixed = 0.5 * -999.0 + 0.5 * 280.0
        st = pl.read_station(self.station({'temperature_2m': lambda i: mixed, 'temp': lambda i: 276.0}))
        self.assertEqual(st['masked'][('temperature_2m', None)], {'fill': 0, 'out_of_range': 13, 'n': 13})
        with self.assertRaises(ValueError) as cm:
            pl.station_series(self.station({'temp': lambda i: 276.0, 'temperature_2m': lambda i: mixed}), [self.met], 'temperature',
                              outdir=self.d)
        self.assertIn('check the ERF output', str(cm.exception))

    def test_the_note_and_the_docstring_say_the_fill_count_covers_only_values_near_the_fill(self):
        for text in (pl.MASKING, ' '.join(pl.read_station.__doc__.split())):
            with self.subTest(text=text[:40]):
                self.assertIn('Only values within 2 of -999 count as fill', text)
                self.assertIn('counted as out of range', text)

    def test_an_all_fill_diagnostic_still_falls_back(self):
        rec = pl.station_series(self.station({'temp': lambda i: 275.0, 'temperature_2m': lambda i: -998.67}), [self.met], 'temperature',
                                outdir=self.d)
        self.assertEqual(rec['model_field'], 'temp')


class Range(Base):
    def test_values_outside_the_physical_range_are_masked_and_counted(self):
        cases = [('temp', 150.0, 275.0), ('temp', 400.0, 275.0), ('wind_speed', 150.0, 4.0), ('wind_speed', -1.0, 4.0),
                 ('u_east', -150.0, 3.0), ('precip_accum', -5.0, 1.0)]
        for field, bad, good in cases:
            with self.subTest(field=field, bad=bad):
                st = pl.read_station(self.station({field: with_rows(bad, (6,), good)}))
                self.assertEqual(st['masked'][(field, 10)], {'fill': 0, 'out_of_range': 1, 'n': 13})
                self.assertTrue(np.isnan(st['columns'][(field, 10)][6]))

    def test_round_off_below_zero_in_an_accumulation_is_kept(self):
        for field in ('precip_accum', 'rain_accum', 'precip_total_accum'):
            with self.subTest(field=field):
                st = pl.read_station(self.station({field: with_rows(-1e-9, (0, 1), 0.0)}))
                key = next(k for k in st['masked'] if k[0] == field)
                self.assertEqual(st['masked'][key]['out_of_range'], 0)
                self.assertFalse(np.isnan(st['columns'][key]).any())
        st = pl.read_station(self.station({'precip_accum': with_rows(-1e-3, (0,), 0.0)}))
        self.assertEqual(st['masked'][('precip_accum', 10)]['out_of_range'], 1)        # beyond round-off is still masked

    def test_a_field_with_no_range_is_left_alone(self):
        st = pl.read_station(self.station({'theta': with_rows(5000.0, (6,), 300.0)}))
        self.assertEqual(st['masked'][('theta', 10)], {'fill': 0, 'out_of_range': 0, 'n': 13})

    def test_a_plausible_bias_is_left_alone(self):
        rec = pl.station_series(self.station({'temp': lambda i: 275.0, 'temperature_2m': lambda i: 248.0}), [self.met], 'temperature',
                                outdir=self.d)
        self.assertEqual(rec['model_field'], 'temperature_2m')
        self.assertEqual(rec['masked'], {'temperature_2m': {'fill': 0, 'out_of_range': 0, 'n': 13}})
        self.assertAlmostEqual(rec['stats']['bias'], 248.0 - 273.15 - 1.0, places=6)
        self.assertFalse(any(c.startswith('WARNING') for c in rec['caveats']))
        self.assertNotIn('WARNING', rec['title'])


class Sidecar(Base):
    def test_the_counts_and_what_masking_cannot_catch_are_in_the_sidecar(self):
        pl.station_series(self.station({'temperature_2m': with_rows(-998.67, (1, 2), 270.0)}), [self.met], 'temperature', outdir=self.d)
        side = json.loads(next(self.d.glob('station_vs_arm_*_temperature.json')).read_text())
        self.assertEqual(side['masked'], {'temperature_2m': {'fill': 2, 'out_of_range': 0, 'n': 13}})
        self.assertIn('not detected', side['masking'])
        self.assertIn('180', side['masking'])

    def test_a_mostly_masked_column_is_flagged_and_kept(self):
        rec = pl.station_series(self.station({'temp': lambda i: 275.0, 'temperature_2m': with_rows(120.0, range(8), 270.0)}), [self.met],
                                'temperature', outdir=self.d)
        self.assertEqual(rec['model_field'], 'temperature_2m')                   # no fall-through to temp
        self.assertTrue(rec['caveats'][0].startswith('WARNING: temperature_2m: 8 of 13 values masked'))
        self.assertIn('WARNING', rec['title'])
        self.assertEqual(rec['stats']['n'], 5)

    def test_a_column_mostly_fill_is_flagged_too(self):
        rec = pl.station_series(self.station({'temp': lambda i: 275.0, 'temperature_2m': with_rows(-998.67, range(8), 270.0)}), [self.met],
                                'temperature', outdir=self.d)
        self.assertEqual(rec['model_field'], 'temperature_2m')
        self.assertTrue(rec['caveats'][0].startswith('WARNING: temperature_2m: 8 of 13 values masked (8 fill, 0 outside'))

    def test_a_mostly_masked_taylor_point_is_flagged_in_the_title(self):
        met_file(self.met, [1.0 + 0.1 * m for m in range(61)], [4.0] * 61)
        bad = self.station({'temperature_2m': lambda i: 120.0 if i < 8 else 270.0 + 0.5 * i})
        rec = pl.taylor([(bad, [self.met], 'temperature')], outdir=self.d)
        self.assertIn('WARNING: temperature_2m: 8 of 13 values masked', rec['title'])
        self.assertEqual(len(rec['points'][0]['warnings']), 1)

    def test_a_column_entirely_out_of_range_is_refused_not_replaced(self):
        with self.assertRaises(ValueError) as cm:
            pl.station_series(self.station({'temp': lambda i: 275.0, 'temperature_2m': lambda i: 120.0}), [self.met], 'temperature',
                              outdir=self.d)
        self.assertIn('temperature_2m', str(cm.exception))
        self.assertIn('outside', str(cm.exception))

    def test_the_wind_components_are_counted_each(self):
        rec = pl.station_series(self.station({'u_east': with_rows(150.0, (0,), 3.0), 'v_north': lambda i: 4.0}), [self.met],
                                'wind_speed_10m', outdir=self.d)
        self.assertEqual(rec['masked'], {'u_east': {'fill': 0, 'out_of_range': 1, 'n': 13}, 'v_north': {'fill': 0, 'out_of_range': 0, 'n': 13}})

    def test_the_taylor_points_carry_their_counts_and_flags(self):
        met_file(self.met, [1.0 + 0.1 * m for m in range(61)], [4.0] * 61)
        good = self.station({'temperature_2m': lambda i: -998.67 if i == 1 else 270.0 + 0.5 * i})
        rec = pl.taylor([(good, [self.met], 'temperature')], outdir=self.d)
        self.assertEqual(rec['points'][0]['masked'], {'temperature_2m': {'fill': 1, 'out_of_range': 0, 'n': 13}})
        self.assertIn('not detected', rec['masking'])
        self.assertNotIn('WARNING', rec['title'])


class Wording(unittest.TestCase):
    def test_a_one_sided_or_missing_range_is_worded_without_none(self):
        w = pl.mostly_masked({'precip_accum': {'fill': 0, 'out_of_range': 9, 'n': 13}, 'theta': {'fill': 9, 'out_of_range': 0, 'n': 13}})
        self.assertNotIn('None', ' '.join(w))
        self.assertIn('9 below -1e-06', w[0])
        self.assertIn('no physical range', w[1])
        self.assertIn('0 outside 180..340', pl.mostly_masked({'temp': {'fill': 9, 'out_of_range': 0, 'n': 13}})[0])

    def test_the_refusal_and_the_note_have_no_none(self):
        st = {'columns': {('precip_accum', 10): np.full(3, np.nan)}, 'masked': {('precip_accum', 10): {'fill': 0, 'out_of_range': 3, 'n': 3}}}
        with self.assertRaises(ValueError) as cm:
            pl.model_column(st, 'precipitation')
        self.assertIn('below -1e-06', str(cm.exception))
        self.assertNotIn('None', str(cm.exception))
        self.assertNotIn('None', pl.MASKING)

    def test_the_refusal_names_the_range_as_a_range(self):
        st = {'columns': {('precip_accum', 10): np.full(3, np.nan)}, 'masked': {('precip_accum', 10): {'fill': 1, 'out_of_range': 2, 'n': 3}}}
        with self.assertRaises(ValueError) as cm:
            pl.model_column(st, 'precipitation')
        msg = str(cm.exception)
        self.assertIn('all 3 values are fill or outside its physical range (at least -1e-06): 2 below -1e-06', msg)
        self.assertNotIn(', its physical range', msg)

    def test_read_station_documents_the_counts(self):
        self.assertIn("'masked'", pl.read_station.__doc__)


if __name__ == '__main__':
    unittest.main()
