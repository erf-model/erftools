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
from erftools.utils.latlon import find_latlon_indices
from erftools.utils.microphysics import p_sat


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


class TestMicrophysics(unittest.TestCase):
    def test_p_sat(self):
        ps = p_sat(np.array([273.15, 293.15, 253.15]))
        self.assertAlmostEqual(ps[0], 6.112)                 # 0 C uses the ice form: 6.112
        self.assertAlmostEqual(ps[1], 23.3, delta=0.2)       # 20 C over water
        self.assertAlmostEqual(ps[2], 1.03, delta=0.02)      # -20 C over ice


if __name__ == "__main__":
    unittest.main()
