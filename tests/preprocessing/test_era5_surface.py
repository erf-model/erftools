"""ERA5 surface data: the two sources (CDS, NCAR's copy) and the shared writer.

The tests that reach the network run only with ERFTOOLS_NETWORK_TESTS=1: one reads from NCAR's
copy, and the comparison of the two sources also needs a CDS key (~/.cdsapirc).

run: python tests/preprocessing/test_era5_surface.py
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pre_config as _config  # noqa: E402,F401
from erftools.preprocessing.era5 import surface_sources as src  # noqa: E402
from erftools.preprocessing.era5.ReadERA5DataAndWriteERF_SurfBC import (  # noqa: E402
    check_surface_fields, to_erf_points, write_surface_fields)

NETWORK = os.environ.get("ERFTOOLS_NETWORK_TESTS") == "1"
# a coastal area on ERA5's grid points: ocean, the California coast, the Central Valley
AREA = [39.0, -124.0, 35.0, -120.0]
TIME = datetime(2021, 7, 20, 0)


class TestSourceForm(unittest.TestCase):
    def test_order_and_mask(self):
        """Latitudes and longitudes come out ascending (longitudes in [-180, 180)), the fields
        follow, and fill values and NaN are masked."""
        lats = np.array([10.0, 9.75, 9.5])                 # north to south, as CDS gives them
        lons = np.array([359.5, 359.75, 0.0, 0.25])        # across 0, as NCAR's grid runs
        f = np.arange(12.0).reshape(3, 4)
        f[0, 1], f[2, 3] = 9.999e20, np.nan
        out = src.surface_fields(TIME, lats, lons, {"x": f})
        np.testing.assert_array_equal(out["lats"], [9.5, 9.75, 10.0])
        np.testing.assert_array_equal(out["lons"], [-0.5, -0.25, 0.0, 0.25])
        np.testing.assert_array_equal(out["x"].filled(-1), [[8, 9, 10, -1], [4, 5, 6, 7], [0, -1, 2, 3]])


class TestNcarLayout(unittest.TestCase):
    def test_forecast_step(self):
        cases = {datetime(2021, 7, 20, 0): (datetime(2021, 7, 19, 18), 6),
                 datetime(2021, 7, 20, 6): (datetime(2021, 7, 19, 18), 12),
                 datetime(2021, 7, 20, 7): (datetime(2021, 7, 20, 6), 1),
                 datetime(2021, 7, 20, 18): (datetime(2021, 7, 20, 6), 12),
                 datetime(2021, 7, 20, 19): (datetime(2021, 7, 20, 18), 1)}
        for t, want in cases.items():
            self.assertEqual(src.ncar_forecast_step(t), want, t)

    def test_files(self):
        an = "e5.oper.an.sfc/202402/e5.oper.an.sfc.128_034_sstk.ll025sc.2024020100_2024022923.nc"
        self.assertEqual(src.ncar_file("sea_surf_temp", datetime(2024, 2, 10, 5)),
                         (an, datetime(2024, 2, 10, 5)))
        acc = "e5.oper.fc.sfc.accumu/{}/e5.oper.fc.sfc.accumu.128_146_sshf.ll025sc.{}.nc"
        cases = {  # valid time -> (file month, file range, forecast start)
            datetime(2021, 7, 20, 0): ("202107", "2021071606_2021080106", datetime(2021, 7, 19, 18)),
            datetime(2021, 7, 16, 6): ("202107", "2021070106_2021071606", datetime(2021, 7, 15, 18)),
            datetime(2021, 7, 16, 7): ("202107", "2021071606_2021080106", datetime(2021, 7, 16, 6)),
            datetime(2021, 7, 1, 0): ("202106", "2021061606_2021070106", datetime(2021, 6, 30, 18)),
            datetime(2021, 1, 1, 3): ("202012", "2020121606_2021010106", datetime(2020, 12, 31, 18)),
        }
        for t, (month, rng, init) in cases.items():
            self.assertEqual(src.ncar_file("surf_sen_hf", t), (acc.format(month, rng), init), t)
        self.assertEqual(src.ncar_file("ls_mask", TIME)[0],
                         "e5.oper.invariant/197901/e5.oper.invariant.128_172_lsm.ll025sc."
                         "1979010100_1979010100.nc")

    def test_area_indices(self):
        lat = np.arange(90.0, -90.01, -0.25)
        lon = np.arange(0.0, 359.99, 0.25)
        jsl, isl = src._area_indices(lat, lon, AREA)
        np.testing.assert_array_equal(lat[jsl][[0, -1]], [39.0, 35.0])
        self.assertEqual(len(isl), 1)
        np.testing.assert_array_equal(lon[isl[0]][[0, -1]], [236.0, 240.0])
        _, isl = src._area_indices(lat, lon, [10.0, -1.0, 9.0, 1.0])    # across 0
        self.assertEqual([lon[s][[0, -1]].tolist() for s in isl], [[359.0, 359.75], [0.0, 1.0]])

    def test_open_falls_back(self):
        """THREDDS first; AWS (by byte ranges) when THREDDS fails; an error naming CDS when
        neither has the file."""
        import netCDF4
        tried = []

        def fake(url):
            tried.append(url)
            if "thredds" in url:
                raise OSError("unreachable")
            return url

        with mock.patch.object(netCDF4, "Dataset", fake):
            got = src.ncar_open("a/b.nc", TIME, tries=2, wait=0.0)
        self.assertEqual(tried, [f"{src.NCAR_URLS[0]}/a/b.nc"] * 2
                         + [f"{src.NCAR_URLS[1]}/a/b.nc#mode=bytes"])
        self.assertEqual(got, tried[-1])
        with mock.patch.object(netCDF4, "Dataset", mock.Mock(side_effect=OSError("busy"))):
            with self.assertRaises(FileNotFoundError) as e:
                src.ncar_open("a/b.nc", TIME, wait=0.0)
        self.assertIn("source='cds'", str(e.exception))
        self.assertIn("busy", str(e.exception))

    def fake_server(self, failing_reads):
        """A stand-in for netCDF4.Dataset whose THREDDS reads fail failing_reads times with
        the error a busy THREDDS server gives partway through, then succeed; AWS always
        succeeds.  Returns (Dataset, the log of opens, reads and closes)."""
        log, left = [], [failing_reads]

        class DS:
            def __init__(self, url):
                self.url = url
                log.append(("open", url))

            def value(self):
                log.append(("read", self.url))
                if "thredds" in self.url and left[0] > 0:
                    left[0] -= 1
                    raise RuntimeError("NetCDF: Access failure")
                return self.url

            def close(self):
                log.append(("close", self.url))

        return DS, log

    def test_read_failure_is_retried(self):
        """A read that fails after the open (as on 2026-12-07) is retried, and the file
        opened again; each dataset is closed."""
        import netCDF4
        DS, log = self.fake_server(failing_reads=2)
        with mock.patch.object(netCDF4, "Dataset", DS):
            got = src.ncar_read("a/b.nc", TIME, lambda ds: ds.value(), tries=3, wait=0.0)
        thredds = f"{src.NCAR_URLS[0]}/a/b.nc"
        self.assertEqual(got, thredds)
        self.assertEqual([e[0] for e in log], ["open", "read", "close"] * 3)

    def test_read_failures_fall_back_to_aws(self):
        import netCDF4
        DS, log = self.fake_server(failing_reads=99)
        with mock.patch.object(netCDF4, "Dataset", DS):
            got = src.ncar_read("a/b.nc", TIME, lambda ds: ds.value(), tries=3, wait=0.0)
        self.assertEqual(got, f"{src.NCAR_URLS[1]}/a/b.nc#mode=bytes")
        self.assertEqual(sum(e[0] == "read" and "thredds" in e[1] for e in log), 3)

    def test_other_errors_are_not_retried(self):
        """A missing time in the file (ValueError) is not a server failure: no retry."""
        import netCDF4
        DS, log = self.fake_server(failing_reads=0)

        def read(ds):
            raise ValueError("2020-08-26 00:00 is not in list")

        with mock.patch.object(netCDF4, "Dataset", DS):
            with self.assertRaises(ValueError):
                src.ncar_read("a/b.nc", TIME, read, tries=3, wait=0.0)
        self.assertEqual([e[0] for e in log], ["open"])

    def test_readers_retry_reads(self):
        """read_surface_ncar and read_pressure_ncar go through ncar_read."""
        from erftools.preprocessing.era5 import pressure_sources as ps
        for module, reader in ((src, src.read_surface_ncar), (ps, ps.read_pressure_ncar)):
            with mock.patch.object(module, "ncar_read",
                                   side_effect=RuntimeError("stop")) as r:
                with self.assertRaises(RuntimeError):
                    reader(TIME, AREA)
            self.assertEqual(r.call_count, 1)


class TestToErfPoints(unittest.TestCase):
    lats = np.array([0.0, 1.0, 2.0])
    lons = np.array([10.0, 11.0, 12.0])

    def test_unmasked_is_the_four_point_mean(self):
        f = np.ma.asarray(np.arange(9.0).reshape(3, 3))
        out = to_erf_points(f, self.lats, self.lons, np.array([0.5]), np.array([10.5]))
        self.assertEqual(float(out[0]), (4 + 3 + 0 + 1) / 4.0)

    def test_coast_uses_sea_points_only(self):
        f = np.ma.array(np.full((3, 3), 290.0), mask=False)
        f[1, 1] = np.ma.masked                         # land, where pygrib would give 9999 underneath
        f.data[1, 1] = 9999.0
        out = to_erf_points(f, self.lats, self.lons, np.array([0.5]), np.array([10.5]))
        self.assertEqual(float(out[0]), 290.0)

    def test_inland_takes_the_nearest_sea_point(self):
        f = np.ma.array(np.arange(9.0).reshape(3, 3) + 280.0, mask=True)
        f[2, 2] = 300.0                                # the only sea point
        out = to_erf_points(f, self.lats, self.lons, np.array([0.5]), np.array([10.5]))
        self.assertEqual(float(out[0]), 300.0)

    def test_across_180(self):
        """erftools#98: data at 179..181 (continuous past 180) and an ERF point that the
        projection gives as -179.5 take the values around 180.5."""
        f = np.ma.asarray(np.arange(9.0).reshape(3, 3))
        lons = np.array([179.0, 180.0, 181.0])
        east = to_erf_points(f, self.lats, lons, np.array([0.5]), np.array([-179.5]))
        same = to_erf_points(f, self.lats, lons, np.array([0.5]), np.array([180.5]))
        self.assertEqual(float(east[0]), float(same[0]))
        self.assertEqual(float(east[0]), (5 + 4 + 1 + 2) / 4.0)

    def test_check(self):
        lsm = np.array([[0.0, 1.0]])
        ok = {"sea_surf_temp": np.ma.array([[290.0, 0.0]], mask=[[False, True]]), "ls_mask": lsm}
        check_surface_fields(ok)                       # land may go without SST
        with self.assertRaises(ValueError):
            check_surface_fields({"sea_surf_temp": np.ma.array([[0.0, 0.0]], mask=True), "ls_mask": lsm})
        with self.assertRaises(ValueError):            # a fill value that got through
            check_surface_fields({"sea_surf_temp": np.ma.array([[9999.0, 290.0]]), "ls_mask": lsm})


def _read_bin(path):
    d = np.fromfile(path, dtype="=f4")
    ncol, nrow, nz, nvar = (int(v) for v in np.frombuffer(d[:4].tobytes(), dtype="=i4"))
    off = 4 + ncol + nrow + nz
    return {name: d[off + n * ncol * nrow: off + (n + 1) * ncol * nrow]
            for n, name in enumerate(["sea_surf_temp", "surf_sen_hf", "surf_lat_hf", "fric_vel", "ls_mask"])}


class TestWriter(unittest.TestCase):
    def test_masked_sst_never_reaches_the_file(self):
        """#64: SST masked over land, with pygrib's 9999 underneath, gives ERF only sea values."""
        from erftools.utils.projection import create_lcc_mapping
        lats = np.arange(20.0, 40.01, 0.25)
        lons = np.arange(-100.0, -69.99, 0.25)
        rng = np.random.default_rng(1)
        shape = (lats.size, lons.size)
        lsm = (rng.random(shape) > 0.6).astype(float)
        sst = np.ma.array(np.where(lsm > 0.5, 9999.0, 290.0 + 5.0 * rng.random(shape)), mask=lsm > 0.5)
        fields = src.surface_fields(TIME, lats, lons, {
            "sea_surf_temp": sst, "surf_sen_hf": rng.standard_normal(shape),
            "surf_lat_hf": rng.standard_normal(shape), "fric_vel": rng.random(shape),
            "ls_mask": lsm, "surf_pres": 1e5 + rng.random(shape)})
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                for sub in ("Output/VTK/Surface/ERA5Domain", "Output/VTK/Surface/ERFDomain",
                            "Output/ERA5Data_Surface"):
                    os.makedirs(sub)
                write_surface_fields(fields, create_lcc_mapping([40, -100, 20, -70]))
                out = _read_bin("Output/ERA5Data_Surface/ERF_Surface_2021_07_20_00_00.bin")
            finally:
                os.chdir(cwd)
        self.assertTrue(np.all((out["sea_surf_temp"] >= 290.0) & (out["sea_surf_temp"] <= 295.0)))


@unittest.skipUnless(NETWORK, "set ERFTOOLS_NETWORK_TESTS=1 to read from NCAR's ERA5 copy")
class TestNcar(unittest.TestCase):
    def test_read(self):
        f = src.read_surface_ncar(TIME, AREA)
        self.assertEqual(f["sea_surf_temp"].shape, (17, 17))
        np.testing.assert_array_equal(f["lats"][[0, -1]], [35.0, 39.0])
        np.testing.assert_array_equal(f["lons"][[0, -1]], [-124.0, -120.0])
        sst_land = np.ma.getmaskarray(f["sea_surf_temp"])
        self.assertTrue(sst_land.any() and not sst_land.all())
        for name in src.SURFACE_FIELDS:
            if name != "sea_surf_temp":
                self.assertFalse(np.ma.getmaskarray(f[name]).any(), name)

    def test_save_and_read_back(self):
        f = src.read_surface_ncar(TIME, AREA)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.nc")
            src.save_surface_fields(f, path)
            g = src.read_surface_file(path)
        self.assertEqual(f["time"], g["time"])
        for name in src.SURFACE_FIELDS:
            self.assertTrue(np.ma.allequal(f[name], g[name]) and
                            np.array_equal(np.ma.getmaskarray(f[name]), np.ma.getmaskarray(g[name])), name)

    def test_thredds_and_aws_agree(self):
        """NCAR's two servers give the same numbers."""
        try:
            a = src.read_surface_ncar(TIME, AREA, base_urls=src.NCAR_URLS[:1])
        except FileNotFoundError as e:
            self.skipTest(f"THREDDS not answering: {e}")
        b = src.read_surface_ncar(TIME, AREA, base_urls=src.NCAR_URLS[1:])
        for name in src.SURFACE_FIELDS:
            self.assertTrue(np.ma.allequal(a[name], b[name]) and
                            np.array_equal(np.ma.getmaskarray(a[name]), np.ma.getmaskarray(b[name])), name)

    def test_too_recent(self):
        with self.assertRaises(FileNotFoundError) as e:
            src.read_surface_ncar(datetime(2099, 1, 1), AREA)
        self.assertIn("source='cds'", str(e.exception))


def _have_cds():
    from erftools.preprocessing.workflows import have_cds_credentials
    return have_cds_credentials()


@unittest.skipUnless(NETWORK and _have_cds(),
                     "set ERFTOOLS_NETWORK_TESTS=1 and a CDS key (~/.cdsapirc) to compare the sources")
class TestSourcesAgree(unittest.TestCase):
    """The same ERA5 hour and area from CDS (GRIB) and from NCAR (netCDF): the same grid and
    land mask, the fields identical but for the last bits of friction velocity and surface
    pressure, which the two formats pack differently."""
    EXACT = ("sea_surf_temp", "surf_sen_hf", "surf_lat_hf", "ls_mask")

    def test_agree(self):
        import cdsapi
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cds.grib")
            cdsapi.Client(progress=False, retry_max=3, sleep_max=10, timeout=30).retrieve("reanalysis-era5-single-levels", {
                "product_type": ["reanalysis"], "variable": list(src.SURFACE_FIELDS.values()),
                "year": f"{TIME:%Y}", "month": f"{TIME:%m}", "day": f"{TIME:%d}",
                "time": [f"{TIME:%H:%M}"], "area": AREA, "data_format": "grib",
                "download_format": "unarchived"}, path)
            a = src.read_surface_grib(path)
        b = src.read_surface_ncar(TIME, AREA)
        self.assertEqual(a["time"], b["time"])
        np.testing.assert_array_equal(a["lats"], b["lats"])
        np.testing.assert_array_equal(a["lons"], b["lons"])
        for name in src.SURFACE_FIELDS:
            np.testing.assert_array_equal(np.ma.getmaskarray(a[name]), np.ma.getmaskarray(b[name]), name)
            if name in self.EXACT:
                self.assertTrue(np.ma.allequal(a[name], b[name]), name)
            else:
                np.testing.assert_allclose(a[name].compressed(), b[name].compressed(), rtol=1e-6, atol=0,
                                           err_msg=name)


if __name__ == "__main__":
    unittest.main()
