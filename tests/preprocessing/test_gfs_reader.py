"""The GFS pressure-level reader (erftools#90), on a stand-in for pygrib with the layout of a
GFS 0.25 degree file: fields on several kinds of level, the pressure-level fields on different
sets of levels, no specific humidity on pressure levels.

run: python tests/preprocessing/test_gfs_reader.py
"""
import os
import sys
import types
import unittest
from datetime import datetime
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pre_config as _config  # noqa: E402,F401

LAT = np.arange(90.0, -90.01, -1.0)          # GFS order: north to south
LON = np.arange(0.0, 359.99, 1.0)            # 0 to 360
T_LEVELS = [1, 15, 40, 100, 500, 850, 1000]  # t and gh have levels u, v and r lack
UVR_LEVELS = [1, 100, 500, 850, 1000]
LOWER_LEVELS = [500, 850, 1000]              # wz
CLOUD_LEVELS = [100, 500, 850, 1000]         # clwmr, rwmr


class Msg:
    def __init__(self, short, type_of_level, level, value):
        self.shortName, self.typeOfLevel, self.level = short, type_of_level, level
        self.analDate, self.forecastTime = datetime(2020, 8, 26), 6
        lat2, lon2 = np.meshgrid(LAT, LON, indexing="ij")
        # each field's value says which level it came from; a little variation in longitude
        self.values = value + 1e-3 * lon2

    def latlons(self):
        return np.meshgrid(LAT, LON, indexing="ij")


def messages():
    m = [Msg("t", "isobaricInPa", 40, -1.0),          # 0.4 hPa, as GFS has, first
         Msg("u", "planetaryBoundaryLayer", 0, -1.0),
         Msg("q", "heightAboveGround", 80, 0.02),
         Msg("t", "surface", 0, -1.0)]
    for lev in T_LEVELS:
        m.append(Msg("t", "isobaricInhPa", lev, 200.0 + lev / 10.0))
        m.append(Msg("gh", "isobaricInhPa", lev, 16000.0 * np.log(1000.0 / lev)))
    for lev in UVR_LEVELS:
        m.append(Msg("u", "isobaricInhPa", lev, lev / 100.0))
        m.append(Msg("v", "isobaricInhPa", lev, -lev / 100.0))
        m.append(Msg("r", "isobaricInhPa", lev, 50.0))
    for lev in LOWER_LEVELS:
        m.append(Msg("wz", "isobaricInhPa", lev, lev / 1000.0))
    for lev in CLOUD_LEVELS:
        m.append(Msg("clwmr", "isobaricInhPa", lev, lev * 1e-8))
        m.append(Msg("rwmr", "isobaricInhPa", lev, lev * 1e-9))
    return m


class Open:
    def __init__(self, path):
        pass

    def __enter__(self):
        return messages()

    def __exit__(self, *a):
        pass


def read(area):
    with mock.patch.dict(sys.modules, {"pygrib": types.SimpleNamespace(open=Open)}):
        from erftools.preprocessing.gfs.ReadGFSDataAndWriteERF_IC import read_gfs_grib
        return read_gfs_grib("gfs.grib2", area)


class TestReadGfs(unittest.TestCase):
    def test_levels_line_up(self):
        s = read([40.0, -100.0, 30.0, -90.0])
        np.testing.assert_array_equal(s["levels"], UVR_LEVELS)
        for k, lev in enumerate(UVR_LEVELS):
            self.assertAlmostEqual(float(s["t"][k, 0, 0]), 200.0 + lev / 10.0 + 1e-3 * 260.0, places=6)
            self.assertAlmostEqual(float(s["u"][k, 0, 0]), lev / 100.0 + 1e-3 * 260.0, places=6)
        self.assertEqual(s["forecast_hour"], 6)
        self.assertEqual(s["time"], datetime(2020, 8, 26))

    def test_lower_fields_are_zero_above_their_levels(self):
        s = read([40.0, -100.0, 30.0, -90.0])
        w = s["w"][:, 0, 0]
        np.testing.assert_array_equal(w[:2], 0.0)              # 1 and 100 hPa
        np.testing.assert_allclose(w[2:], np.array(LOWER_LEVELS) / 1000.0 + 0.26)
        self.assertEqual(float(s["qc"][0, 0, 0]), 0.0)         # 1 hPa
        self.assertGreater(float(s["qc"][1, 0, 0]), 0.0)       # 100 hPa

    def test_humidity_from_rh(self):
        """qv comes from RH on every level, not from the near-surface specific humidity."""
        from erftools.utils.microphysics import state_on_pressure_level
        s = read([40.0, -100.0, 30.0, -90.0])
        p = s["levels"][:, None, None]
        want = state_on_pressure_level(s["t"].data, s["rh"].data, p)[0]
        np.testing.assert_allclose(s["qv"], want)
        self.assertTrue(np.all(s["qv"][-1] > 1e-3))            # 1000 hPa, RH 50%

    def test_area_east_of_0_and_across_0(self):
        s = read([50.0, 10.0, 40.0, 30.0])
        np.testing.assert_array_equal(s["lons"][[0, -1]], [10.0, 30.0])
        np.testing.assert_array_equal(s["lats"][[0, -1]], [40.0, 50.0])
        s = read([50.0, -5.0, 40.0, 5.0])
        np.testing.assert_array_equal(s["lons"], np.arange(-5.0, 5.01, 1.0))
        # values follow their longitudes across 0 (lon 355 is -5)
        self.assertAlmostEqual(float(s["u"][-1, 0, 0]), 10.0 + 0.355, places=6)
        self.assertAlmostEqual(float(s["u"][-1, 0, -1]), 10.0 + 0.005, places=6)


class TestAcross180(unittest.TestCase):
    def test_area_across_180(self):
        """erftools#98: the longitudes run on past 180, in the data's order."""
        s = read([-10.0, 170.0, -20.0, 190.0])
        np.testing.assert_array_equal(s["lons"], np.arange(170.0, 190.01, 1.0))
        # each value is the one GFS has at that longitude (GFS's own 190 is 190 - 360 + 360)
        np.testing.assert_allclose(s["u"][-1, 0, :], 10.0 + 1e-3 * (np.arange(170.0, 190.01) % 360))


class TestOutputFolder(unittest.TestCase):
    def test_files_go_to_gfsdata_3d(self):
        """The initial-state file goes where ERF's docs say: Output/GFSData_3D, named with
        the cycle and the forecast hour, so a --forecast series is ERF's boundary folder."""
        with mock.patch.dict(sys.modules, {"pygrib": types.SimpleNamespace(open=Open)}):
            from erftools.preprocessing.gfs import ReadGFSDataAndWriteERF_IC as r
            with mock.patch.object(r, "write_erf_ic") as w:
                r.ReadGFS_3DData("gfs.grib2", [40.0, -100.0, 30.0, -90.0], None)
        self.assertEqual(w.call_args.kwargs["output_binary"],
                         "./Output/GFSData_3D/ERF_IC_2020_08_26_00_00_006.bin")
        self.assertEqual(w.call_args.kwargs["extents_file"], "Output/domain_extents.txt")


class TestOnlyUVW(unittest.TestCase):
    def test_alias(self):
        from erftools.preprocessing.gfs import ReadGFSDataAndWriteERF_IC as a
        from erftools.preprocessing.gfs import ReadGFSDataAndWriteERF_IC_OnlyUVW as b
        self.assertIs(b.ReadGFS_3DData_UVW, a.ReadGFS_3DData)


if __name__ == "__main__":
    unittest.main()
