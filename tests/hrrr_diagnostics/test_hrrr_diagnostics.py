"""Tests of erftools.hrrr_diagnostics.

The pure helpers need only numpy (and pyproj for the crop). The test of a real surface-product
file runs when ERFTOOLS_HRRR_SFC_GRIB names one (an HRRR wrfsfcf01 file, whole or the subset
hrrr_diagnostics downloads), and needs pygrib.

    python tests/hrrr_diagnostics/test_hrrr_diagnostics.py
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime

import numpy as np

try:
    import erftools.hrrr_diagnostics  # noqa: F401
except ImportError:  # running from a source checkout without an install
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from erftools.hrrr_diagnostics import (read_case_file, start_datetime, cycle_times,
                                       lambert_conformal_proj4, reflectivity_dbz,
                                       column_max_dbz, crop_to_area)
from erftools.hrrr_diagnostics.inputs import proj4_parameters
from erftools.hrrr_diagnostics.vtk import write_structured_grid

AREA = [40.0, -102.0, 33.0, -93.0]
HRRR_SFC_GRIB = os.environ.get("ERFTOOLS_HRRR_SFC_GRIB", "")


def _have(module):
    try:
        __import__(module)
        return True
    except ImportError:
        return False


class TestInputs(unittest.TestCase):
    def test_case_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("year: 2025\nmonth: 06\nday: 18\ntime: 00:00\narea: 40,-102,33,-93\n")
        try:
            case = read_case_file(f.name)
        finally:
            os.remove(f.name)
        self.assertEqual(case["area"], AREA)
        self.assertEqual(start_datetime(case), datetime(2025, 6, 18, 0))

    def test_case_file_missing_key(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("year: 2025\nmonth: 06\nday: 18\n")
        try:
            with self.assertRaises(ValueError):
                read_case_file(f.name)
        finally:
            os.remove(f.name)

    def test_cycle_times(self):
        times = cycle_times(datetime(2025, 6, 18, 0), hours=48, interval=6)
        self.assertEqual(len(times), 8)
        self.assertEqual(times[0], datetime(2025, 6, 18, 0))
        self.assertEqual(times[-1], datetime(2025, 6, 19, 18))
        self.assertEqual(cycle_times(datetime(2025, 6, 18, 0)), [datetime(2025, 6, 18, 0)])

    def test_projection(self):
        p = proj4_parameters(lambert_conformal_proj4(AREA))  # written to 6 decimals
        self.assertAlmostEqual(p["lat_0"], 36.5, places=5)
        self.assertAlmostEqual(p["lon_0"], -97.5, places=5)
        self.assertAlmostEqual(p["lat_1"], 33.0 + 7.0 / 6, places=5)
        self.assertAlmostEqual(p["lat_2"], 40.0 - 7.0 / 6, places=5)


class TestReflectivity(unittest.TestCase):
    def test_no_hydrometeors_is_floor(self):
        z = np.zeros((2, 3))
        dbz = reflectivity_dbz(np.ones_like(z), np.full_like(z, 280.0), z, z, z)
        np.testing.assert_allclose(dbz, -20.0)

    def test_increases_with_rain(self):
        qr = np.array([1e-5, 1e-4, 1e-3, 3e-3])
        one = np.ones_like(qr)
        dbz = reflectivity_dbz(one, 290.0 * one, qr, 0 * qr, 0 * qr)
        self.assertTrue(np.all(np.diff(dbz) > 0))
        self.assertTrue(30.0 < dbz[2] < 60.0)  # 1 g/kg of rain: a heavy-rain echo

    def test_bright_band(self):
        q = np.array([1e-3])
        one = np.ones_like(q)
        cold = reflectivity_dbz(one, 270.0 * one, 0 * q, q, 0 * q, in0s=0)
        warm = reflectivity_dbz(one, 275.0 * one, 0 * q, q, 0 * q, in0s=0)
        np.testing.assert_allclose(warm - cold, -10.0 * np.log10(0.224), rtol=1e-12)

    def test_column_max(self):
        qr = np.zeros((2, 2, 3))
        qr[0, 1, 2] = 1e-3
        one = np.ones_like(qr)
        cm = column_max_dbz(one, 290.0 * one, qr, 0 * qr, 0 * qr)
        self.assertEqual(cm.shape, (2, 2))
        self.assertGreater(cm[0, 1], 0.0)
        self.assertAlmostEqual(cm[1, 1], -20.0)


@unittest.skipUnless(_have("pyproj"), "needs pyproj")
class TestCrop(unittest.TestCase):
    def test_crop_to_area(self):
        lats, lons = np.meshgrid(np.linspace(30, 45, 61), np.linspace(-110, -85, 101), indexing="ij")
        rows, cols, x, y = crop_to_area(lats, lons, AREA, lambert_conformal_proj4(AREA))
        sub_lat, sub_lon = lats[rows, cols], lons[rows, cols]
        self.assertEqual(x.shape, sub_lat.shape)
        # the box holds the area's corners and does not reach far outside it
        self.assertLessEqual(sub_lat.min(), 33.0 + 0.25)
        self.assertGreaterEqual(sub_lat.max(), 40.0 - 0.25)
        self.assertGreater(sub_lat.min(), 31.0)
        self.assertLess(sub_lat.max(), 42.0)
        self.assertGreater(sub_lon.min(), -104.0)
        self.assertLess(sub_lon.max(), -91.0)

    def test_area_outside_grid(self):
        lats, lons = np.meshgrid(np.linspace(30, 45, 11), np.linspace(-110, -85, 11), indexing="ij")
        area = [10.0, 0.0, 5.0, 5.0]
        with self.assertRaises(ValueError):
            crop_to_area(lats, lons, area, lambert_conformal_proj4(area))


class TestVTK(unittest.TestCase):
    def test_structured_grid(self):
        ny, nx, nz = 3, 4, 2
        x, y = np.meshgrid(np.arange(nx, dtype=float), 10.0 * np.arange(ny), indexing="xy")
        z = np.repeat((100.0 * np.arange(nz))[np.newaxis, np.newaxis, :], ny, 0).repeat(nx, 1)
        t = np.arange(nx * ny * nz, dtype=float).reshape(ny, nx, nz)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "g.vtk")
            write_structured_grid(path, x, y, z, {"t": t})
            with open(path, "rb") as f:
                data = f.read()
        self.assertIn(b"DIMENSIONS 4 3 2\n", data)
        n = nx * ny * nz
        start = data.index(b"POINTS 24 float\n") + len(b"POINTS 24 float\n")
        pts = np.frombuffer(data, dtype=">f4", count=3 * n, offset=start).reshape(nz, ny, nx, 3)
        self.assertEqual(tuple(pts[1, 2, 3]), (3.0, 20.0, 100.0))
        key = b"SCALARS t float 1\nLOOKUP_TABLE default\n"
        vals = np.frombuffer(data, dtype=">f4", count=n, offset=data.index(key) + len(key))
        self.assertEqual(vals.reshape(nz, ny, nx)[1, 2, 3], t[2, 3, 1])


@unittest.skipUnless(HRRR_SFC_GRIB and _have("pygrib"), "needs ERFTOOLS_HRRR_SFC_GRIB and pygrib")
class TestRealFile(unittest.TestCase):
    def test_read_2d(self):
        from erftools.hrrr_diagnostics.fields import read_2d, FIELDS_2D
        d = read_2d(HRRR_SFC_GRIB, AREA, lambert_conformal_proj4(AREA))
        self.assertEqual(set(d["fields"]), set(FIELDS_2D))
        for key, f in d["fields"].items():
            self.assertEqual(f.shape, d["x"].shape, key)
        self.assertEqual(d["units"]["prate"], "mm/hr")
        self.assertGreaterEqual(float(np.nanmin(d["fields"]["sbcape"])), 0.0)


if __name__ == "__main__":
    unittest.main()
