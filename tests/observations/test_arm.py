"""Tests of erftools.observations.arm (plot_arm), on files laid out as ARM's
surface-meteorology datastream sgpmetE13.b1: one file a day, a time dimension, the station's
lat, lon and alt as scalars.

    python tests/observations/test_arm.py
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import xarray as xr

try:
    import erftools.observations  # noqa: F401
except ImportError:  # running from a source checkout without an install
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from erftools.observations import arm  # noqa: E402

LAT, LON, ALT = 36.605, -97.485, 318.0


def _have(module):
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def met_file(path, day, precip_per_minute=0.01):
    """One day of one-minute data, as sgpmetE13.b1 has (a short day, to keep the test small)."""
    time = pd.date_range(day, periods=60, freq="1min")
    n = time.size
    ds = xr.Dataset(
        {"tbrg_precip_total_corr": ("time", np.full(n, precip_per_minute),
                                    {"long_name": "Precipitation total, corrected", "units": "mm"}),
         "wspd_arith_mean": ("time", np.linspace(2.0, 4.0, n),
                             {"long_name": "Wind speed arithmetic mean", "units": "m/s"}),
         "temp_mean": ("time", np.linspace(15.0, 20.0, n),
                       {"long_name": "Temperature mean", "units": "degC"}),
         "lat": ((), LAT, {"units": "degree_N"}),
         "lon": ((), LON, {"units": "degree_E"}),
         "alt": ((), ALT, {"units": "m"})},
        coords={"time": time},
        attrs={"datastream": "sgpmetE13.b1", "site_id": "sgp", "facility_id": "E13"})
    ds.to_netcdf(path)


class Data:
    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        # written out of date order, as a directory listing need not be
        met_file(os.path.join(d, "sgpmetE13.b1.20250403.000000.cdf"), "2025-04-03")
        met_file(os.path.join(d, "sgpmetE13.b1.20250402.000000.cdf"), "2025-04-02")
        return d

    def __exit__(self, *a):
        self.tmp.cleanup()


class TestRead(unittest.TestCase):
    def test_files_join_along_time(self):
        with Data() as d:
            ds = arm.read_arm(arm.find_files(d))
            self.assertEqual(ds.sizes["time"], 120)
            self.assertTrue(np.all(np.diff(ds["time"].values) > np.timedelta64(0, "ns")))
            stn = arm.station(ds)
            ds.close()
        self.assertEqual(stn["name"], "sgpmetE13.b1")
        self.assertAlmostEqual(stn["lat"], LAT)
        self.assertAlmostEqual(stn["lon"], LON)
        self.assertAlmostEqual(stn["alt"], ALT)

    def test_no_files(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                arm.find_files(d)

    def test_missing_variables(self):
        with Data() as d:
            ds = arm.read_arm(arm.find_files(d))
            have, missing = arm.choose_variables(ds, list(arm.DEFAULT_VARIABLES) + ["lat"])
            ds.close()
        self.assertEqual(have, ["tbrg_precip_total_corr", "wspd_arith_mean", "temp_mean"])
        self.assertEqual(missing, ["rh_mean", "lat"])   # lat has no time dimension

    def test_precipitation_accumulates(self):
        with Data() as d:
            ds = arm.read_arm(arm.find_files(d))
            acc = arm.series(ds, "tbrg_precip_total_corr").values
            ds.close()
        np.testing.assert_allclose(acc[[0, -1]], [0.01, 1.2])
        self.assertTrue(np.all(np.diff(acc) > 0))


class TestMap(unittest.TestCase):
    def test_extent_is_the_box(self):
        lon0, lon1, lat0, lat1 = arm.map_extent(LAT, LON, 300.0)
        self.assertAlmostEqual((lat1 - lat0) * arm.KM_PER_DEGREE, 300.0)
        self.assertAlmostEqual((lon1 - lon0) * arm.KM_PER_DEGREE * np.cos(np.deg2rad(LAT)), 300.0)
        self.assertAlmostEqual(0.5 * (lat0 + lat1), LAT)
        self.assertAlmostEqual(0.5 * (lon0 + lon1), LON)


@unittest.skipUnless(_have("matplotlib"), "needs matplotlib")
class TestCommand(unittest.TestCase):
    def run_main(self, argv):
        import matplotlib
        matplotlib.use("Agg")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            arm.main(argv)
        return out.getvalue()

    def test_plots_what_the_files_have(self):
        import matplotlib.pyplot as plt
        with Data() as d, tempfile.TemporaryDirectory() as out:
            text = self.run_main([d, "--outdir", out, "--no-map"])
            pngs = sorted(os.listdir(out))
        self.assertEqual(pngs, ["tbrg_precip_total_corr_accumulated.png", "temp_mean.png",
                                "wspd_arith_mean.png"])
        self.assertIn("skipped: rh_mean", text)
        self.assertEqual(plt.get_fignums(), [])        # every figure closed

    def test_titles_name_the_variable_and_station(self):
        import matplotlib.pyplot as plt
        with Data() as d, tempfile.TemporaryDirectory() as out:
            ds = arm.read_arm(arm.find_files(d))
            stn = arm.station(ds)
            titles = []
            real_close = plt.close
            with mock.patch.object(
                    plt, "close", lambda fig: (titles.append(fig.axes[0].get_title()),
                                               real_close(fig))):
                for v in ("wspd_arith_mean", "tbrg_precip_total_corr"):
                    arm.plot_series(ds, v, stn, out)
            ds.close()
        self.assertEqual(titles[0].split("\n"),
                         ["Wind speed arithmetic mean, sgpmetE13.b1", "2025-04-02 to 2025-04-03"])
        self.assertTrue(titles[1].startswith("Accumulated precipitation total, corrected"))

    def test_chosen_variables_and_none_present(self):
        with Data() as d, tempfile.TemporaryDirectory() as out:
            self.run_main([d, "--outdir", out, "--no-map", "--variables", "temp_mean"])
            self.assertEqual(os.listdir(out), ["temp_mean.png"])
            with self.assertRaises(SystemExit):
                self.run_main([d, "--outdir", out, "--no-map", "--variables", "nope"])

    def test_list(self):
        with Data() as d:
            text = self.run_main([d, "--list"])
        self.assertIn("temp_mean: Temperature mean (degC)", text)
        self.assertNotIn("  lat:", text)


if __name__ == "__main__":
    unittest.main()
