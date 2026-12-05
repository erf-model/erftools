"""Tests of the code the ERA5 and GFS readers share: the ERF domain extents, and the GFS
download (no network: the URLs, skipping a file already there, failing loudly).

    python tests/preprocessing/test_era5_gfs_common.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np

try:
    import erftools.preprocessing.erf_grid  # noqa: F401
except ImportError:  # running from a source checkout without an install
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from erftools.preprocessing.erf_grid import find_erf_domain_extents
from erftools.preprocessing.gfs import Download_GFSData as gfsdl
from erftools.utils.projection import create_lcc_mapping


def projected_region():
    from pyproj import Transformer
    area = [40.0, -100.0, 25.0, -75.0]
    lats = np.linspace(22.0, 43.0, 22)
    lons = np.linspace(-103.0, -72.0, 32)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    to_map = Transformer.from_crs("EPSG:4326", create_lcc_mapping(area), always_xy=True)
    x, y = to_map.transform(lon_grid, lat_grid)
    return x, y, len(lats), len(lons)


class InTempDir(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()


class TestDomainExtents(InTempDir):
    def test_box_inside_data(self):
        x, y, nx, ny = projected_region()
        xmin, xmax, ymin, ymax = find_erf_domain_extents(x, y, nx, ny)
        self.assertLess(xmin, xmax)
        self.assertLess(ymin, ymax)
        self.assertGreater(xmin, x[:, 0].max() - 1.0)   # inside the western edge
        self.assertLess(xmax, x[:, -1].min() + 1.0)     # inside the eastern edge
        self.assertFalse(os.path.exists("Output"))       # no file unless asked

    def test_file_written_and_replaced(self):
        x, y, nx, ny = projected_region()
        os.makedirs("Output")
        with open("Output/domain_extents.txt", "w") as f:
            f.write("stale\n")
        xmin, xmax, ymin, ymax = find_erf_domain_extents(x, y, nx, ny, "Output/domain_extents.txt")
        with open("Output/domain_extents.txt") as f:
            lines = f.read().splitlines()
        self.assertEqual(len(lines), 2)
        lo = [float(v) for v in lines[0].split("=")[1].split()]
        hi = [float(v) for v in lines[1].split("=")[1].split()]
        self.assertEqual(lo, [np.ceil(xmin + 50e3), np.ceil(ymin + 50e3), 0.0])
        self.assertEqual(hi, [np.floor(xmax - 50e3), np.floor(ymax - 50e3), 25000.0])
        self.assertEqual(sorted(os.listdir("Output")), ["domain_extents.txt"])  # no temporaries


class TestGFSDownload(InTempDir):
    DATA = {"year": ["2020"], "month": ["8"], "day": ["26"], "time": ["00:00"]}

    def test_urls(self):
        url, name = gfsdl.construct_url_filename(self.DATA)
        self.assertEqual(name, "gfs.0p25.2020082600.f000.grib2")
        self.assertEqual(url, gfsdl.RDA_URL + "/d084001/2020/20200826/" + name)
        url, name = gfsdl.construct_url_filename(self.DATA, "final")
        self.assertEqual(name, "gdas1.fnl0p25.2020082600.f00.grib2")
        self.assertEqual(url, gfsdl.RDA_URL + "/d083003/2020/202008/" + name)
        with self.assertRaises(ValueError):
            gfsdl.construct_url_filename(self.DATA, "analysis")
        urls, names = gfsdl.generate_urls_for_24_hours(self.DATA)
        self.assertEqual(len(names), 41)
        self.assertEqual(names[-1], "gfs.0p25.2020082600.f120.grib2")

    def test_existing_file_not_downloaded(self):
        with open("have.grib2", "wb") as f:
            f.write(b"GRIB")
        gfsdl._download("http://127.0.0.1:9/never-fetched", "have.grib2")  # would fail if fetched
        with open("have.grib2", "rb") as f:
            self.assertEqual(f.read(), b"GRIB")

    def test_failure_raises_and_leaves_no_file(self):
        with self.assertRaises(RuntimeError):
            gfsdl._download("http://127.0.0.1:9/missing.grib2", "missing.grib2")
        self.assertFalse(os.path.exists("missing.grib2"))


if __name__ == "__main__":
    unittest.main()
