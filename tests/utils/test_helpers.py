"""Tests of the shared helpers in erftools.utils (projection, latlon, microphysics).

    python tests/utils/test_helpers.py
"""
import os
import sys
import unittest

import numpy as np

try:
    import erftools.utils  # noqa: F401
except ImportError:  # running from a source checkout without an install
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from erftools.utils.projection import create_lcc_mapping, calculate_utm_zone
from erftools.utils.latlon import find_latlon_indices, continuous_lons, lons_from
from erftools.utils.microphysics import p_sat, state_on_pressure_level


class TestProjection(unittest.TestCase):
    def test_lcc(self):
        s = create_lcc_mapping([40.0, -102.0, 34.0, -90.0])
        self.assertEqual(s, "+proj=lcc +lat_1=35.000000 +lat_2=39.000000 "
                            "+lat_0=37.000000 +lon_0=-96.000000 +datum=WGS84 +units=m +no_defs")

    def test_utm_zone(self):
        self.assertEqual(calculate_utm_zone(-180.0), 1)
        self.assertEqual(calculate_utm_zone(-105.0), 13)
        self.assertEqual(calculate_utm_zone(2.0), 31)


class TestLatLon(unittest.TestCase):
    def test_indices(self):
        lons = np.array([-100.0, -99.0, -98.0])
        lats = np.array([30.0, 31.0, 32.0, 33.0])
        self.assertEqual(find_latlon_indices(lons, lats, -98.5, 31.5), (2, 2))
        self.assertEqual(find_latlon_indices(lons, lats, -50.0, 50.0), (0, 0))  # beyond: 0


class TestLongitudes(unittest.TestCase):
    """erftools#98: longitudes that cross 180 degrees stay continuous."""

    def test_continuous(self):
        np.testing.assert_array_equal(continuous_lons([170, 180, -170, -160]), [170, 180, 190, 200])
        np.testing.assert_array_equal(continuous_lons(np.arange(340, 380.1, 10)), [-20, -10, 0, 10, 20])
        np.testing.assert_array_equal(continuous_lons([-100, -90, -80]), [-100, -90, -80])
        np.testing.assert_array_equal(continuous_lons([140, 160, 180]), [140, 160, 180])   # ends at 180
        np.testing.assert_array_equal(continuous_lons(np.arange(0, 360, 90)), [0, 90, -180, -90])  # global: as before

    def test_lons_from(self):
        np.testing.assert_array_equal(lons_from([-170, 175, -180, 170], 170), [190, 175, 180, 170])
        np.testing.assert_array_equal(lons_from([-100, -80], -110), [-100, -80])


class TestMicrophysics(unittest.TestCase):
    def test_p_sat(self):
        ps = p_sat(np.array([273.15, 293.15, 253.15]))
        self.assertAlmostEqual(ps[0], 6.112)                 # 0 C uses the ice form: 6.112
        self.assertAlmostEqual(ps[1], 23.3, delta=0.2)       # 20 C over water
        self.assertAlmostEqual(ps[2], 1.03, delta=0.02)      # -20 C over ice

    def test_state_on_pressure_level(self):
        temp = np.array([300.0, 250.0, 220.0])
        rh = np.array([80.0, 50.0, -1.0])                     # negative RH counts as dry
        p = np.array([1000.0, 500.0, 200.0])
        qv, theta, rhod = state_on_pressure_level(temp, rh, p)
        pv = 0.8 * p_sat(np.array([300.0]))[0]
        self.assertAlmostEqual(qv[0], 0.622 * pv / (1000.0 - pv))
        self.assertAlmostEqual(qv[0], 0.0181, delta=0.0003)  # about 18 g/kg at 27 C, 80%
        self.assertEqual(qv[2], 0.0)
        self.assertAlmostEqual(theta[0], 300.0)               # theta = T at 1000 hPa
        self.assertAlmostEqual(theta[1], 250.0 * 2.0 ** (287.0 / 1004.5))
        self.assertAlmostEqual(rhod[2], 20000.0 / (287.0 * 220.0))
        self.assertAlmostEqual(rhod[0], 1.0e5 / (287.0 * 300.0 * (1.0 + 1.6 * qv[0])))


if __name__ == "__main__":
    unittest.main()
