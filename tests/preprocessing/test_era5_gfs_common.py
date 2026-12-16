"""Tests of the code the ERA5 and GFS readers share: the ERF domain extents, the winds'
rotation onto the ERF grid, and the GFS download (no network: the URLs, skipping a file
already there, failing loudly).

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

from erftools.preprocessing.erf_grid import find_erf_domain_extents, write_erf_grid_files
from erftools.preprocessing.gfs import Download_GFSData as gfsdl
from erftools.utils.projection import create_lcc_mapping


AREA = [40.0, -100.0, 25.0, -75.0]
LATS = np.linspace(22.0, 43.0, 22)
LONS = np.linspace(-103.0, -72.0, 32)


def projected_region(area=AREA, lats=LATS, lons=LONS):
    from pyproj import Transformer
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    to_map = Transformer.from_crs("EPSG:4326", create_lcc_mapping(area), always_xy=True)
    x, y = to_map.transform(lon_grid, lat_grid)
    return x, y, len(lats), len(lons)


def southern_region():
    """The region of projected_region mirrored into the southern hemisphere, latitudes still
    ascending."""
    lat_max, lon_min, lat_min, lon_max = AREA
    return projected_region([-lat_min, lon_min, -lat_max, lon_max], -LATS[::-1], LONS)


def read_custom_binary_3d(path):
    """(lat, lon, fields) of a 3-D custom binary file; lat and lon are (nrow, ncol), each
    field (nz, nrow, ncol)."""
    with open(path, "rb") as f:
        ncol, nrow, nz, nvar = (int(v) for v in np.frombuffer(f.read(16), np.int32))
        a = np.frombuffer(f.read(), np.float32).astype(np.float64)
    lat = a[:nrow*ncol].reshape(nrow, ncol)
    lon = a[nrow*ncol:2*nrow*ncol].reshape(nrow, ncol)
    o = 2*nrow*ncol + ncol + nrow + nz
    names = ["density", "uvel", "vvel", "wvel", "theta", "qv", "qc", "qr"][:nvar]
    fields = {n: a[o + m*nz*nrow*ncol:o + (m+1)*nz*nrow*ncol].reshape(nz, nrow, ncol)
              for m, n in enumerate(names)}
    return lat, lon, fields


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
        # no temporaries; erftools_provenance.txt says which erftools wrote the forcing
        self.assertEqual(sorted(os.listdir("Output")), ["domain_extents.txt", "erftools_provenance.txt"])


class TestSouthernHemisphere(InTempDir):
    """A southern area is the mirror image of a northern one: the same box, mirrored in y
    (the northern-only box came out upside down there, with prob_lo > prob_hi)."""

    def test_mirror_of_northern_box(self):
        north = find_erf_domain_extents(*projected_region())
        xmin, xmax, ymin, ymax = find_erf_domain_extents(*southern_region())
        np.testing.assert_allclose([xmin, xmax], north[:2], atol=1e-3)
        np.testing.assert_allclose([ymin, ymax], [-north[3], -north[2]], atol=1e-3)

    def test_box_inside_data(self):
        x, y, nx, ny = southern_region()
        xmin, xmax, ymin, ymax = find_erf_domain_extents(x, y, nx, ny)
        self.assertGreater(xmin, x[:, 0].max() - 1.0)
        self.assertLess(xmax, x[:, -1].min() + 1.0)
        self.assertGreater(ymin, y[0, :].max() - 1.0)   # above the southern edge
        self.assertLess(ymax, y[-1, :].min() + 1.0)     # below the northern edge

    def test_no_box_is_an_error(self):
        area = [31.0, -90.0, 30.0, -89.0]   # 1 degree: smaller than the margins
        lats, lons = np.linspace(30.0, 31.0, 5), np.linspace(-90.0, -89.0, 5)
        with self.assertRaises(ValueError):
            find_erf_domain_extents(*projected_region(area, lats, lons), "Output/domain_extents.txt")
        self.assertFalse(os.path.exists("Output/domain_extents.txt"))


class TestWindRotation(InTempDir):
    """An east wind and a north wind put on the ERF grid point along east and north there: at
    the angle pyproj gives for the grid's rotation (its meridian convergence), unit speed."""

    def winds(self, u, v, lon_offset=0.0):
        from pyproj import Proj
        x, y, nx, ny = projected_region()
        nz = 3
        ones = np.ones((nx, ny, nz))
        z = np.broadcast_to(np.array([3000.0, 1500.0, 100.0]), (nx, ny, nz)).copy()   # top down
        point_data = {"density": ones, "uvel": u*ones, "vvel": v*ones, "theta": 300*ones}
        lcc = create_lcc_mapping(AREA)
        write_erf_grid_files("t", "ic.bin", LATS, LONS + lon_offset, x, y, z, nx, ny, nz, [],
                             lcc, point_data, lon_offset=lon_offset, vtk_dir=".")
        lat, lon, f = read_custom_binary_3d("ic.bin")
        convergence = np.radians(Proj(lcc).get_factors(lon, lat).meridian_convergence)
        return f["uvel"], f["vvel"], np.broadcast_to(convergence, f["uvel"].shape)

    def check(self, lon_offset):
        u, v, gamma = self.winds(1.0, 0.0, lon_offset)        # east wind: along (cos g, sin g)
        self.assertGreater(np.abs(gamma).max(), np.radians(5.0))   # the test can tell
        np.testing.assert_allclose(u, np.cos(gamma), atol=2e-5)
        np.testing.assert_allclose(v, np.sin(gamma), atol=2e-5)
        u, v, gamma = self.winds(0.0, 1.0, lon_offset)        # north wind: along (-sin g, cos g)
        np.testing.assert_allclose(u, -np.sin(gamma), atol=2e-5)
        np.testing.assert_allclose(v, np.cos(gamma), atol=2e-5)

    def test_era5_longitudes(self):
        self.check(0.0)

    def test_gfs_longitudes(self):
        self.check(360.0)          # GFS longitudes run 0 to 360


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
        urls, names = gfsdl.generate_urls_for_24_hours(self.DATA, 24)
        self.assertEqual(len(names), 9)
        self.assertEqual(names[-1], "gfs.0p25.2020082600.f024.grib2")
        self.assertEqual(urls[-1], gfsdl.RDA_URL + "/d084001/2020/20200826/" + names[-1])
        for bad in (0, 4, 121, 2.5):
            with self.assertRaises(ValueError):
                gfsdl.generate_urls_for_24_hours(self.DATA, bad)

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
