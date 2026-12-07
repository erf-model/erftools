"""ERA5 pressure-level data: the two sources (CDS, NCAR's copy) and the initial-state writer.

The tests that reach the network run only with ERFTOOLS_NETWORK_TESTS=1: one reads from NCAR's
copy, and the comparison of the two sources also needs a CDS key (~/.cdsapirc).

run: python tests/preprocessing/test_era5_pressure.py
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pre_config as _config  # noqa: E402,F401
from erftools.preprocessing.era5 import pressure_sources as src  # noqa: E402

NETWORK = os.environ.get("ERFTOOLS_NETWORK_TESTS") == "1"
AREA = [39.0, -124.0, 35.0, -120.0]
TIME = datetime(2021, 7, 20, 0)
LEVELS = [1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400,
          450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]
BIN = "Output/ERA5Data_3D/ERF_IC_2021_07_20_00_00.bin"


def synthetic(lats, lons, levels=LEVELS):
    """Pressure-level fields of a plausible atmosphere: temperature falling with height to
    200 K, heights from it by the hypsometric equation, a little variation in latitude and
    longitude."""
    p = np.asarray(levels, dtype=float)[:, None, None]
    lat = np.asarray(lats)[None, :, None]
    lon = np.asarray(lons)[None, None, :]
    shape = (p.size, lat.size, lon.size)
    t = np.broadcast_to(np.maximum(300.0 - 60.0 * np.log10(1000.0 / p), 200.0) + 0.1 * lat, shape)
    z = np.zeros(shape)                                 # geopotential, up from 1000 hPa
    z[-1] = 10.0 * lon[0]
    for k in range(p.size - 2, -1, -1):
        z[k] = z[k + 1] + 287.0 * 0.5 * (t[k] + t[k + 1]) * np.log(p[k + 1] / p[k])
    one = np.ones(shape)
    return {"z": z, "t": t, "u": 5.0 * one + 0.1 * lon, "v": -2.0 * one, "w": 0.01 * one,
            "q": 0.01 * (p / 1000.0) ** 3 * one, "r": 50.0 * one, "vo": 1e-5 * one,
            "clwc": 1e-6 * one, "crwc": 0.0 * one}


def write_in(d, fields, lcc):
    from erftools.preprocessing.era5.ReadERA5DataAndWriteERF_IC import write_pressure_fields
    cwd = os.getcwd()
    os.chdir(d)
    try:
        for sub in ("Output/ERA5Data_3D", "Output/VTK/3D/ERA5Domain", "Output/VTK/3D/ERFDomain"):
            os.makedirs(sub, exist_ok=True)
        write_pressure_fields(fields, lcc)
        return np.fromfile(BIN, dtype="=f4")
    finally:
        os.chdir(cwd)


class TestSourceForm(unittest.TestCase):
    def test_order(self):
        """Levels, latitudes and longitudes come out ascending, the fields following."""
        lats, lons = np.array([10.0, 9.75]), np.array([0.25, 0.0])
        f = np.arange(12.0).reshape(3, 2, 2)
        out = src.pressure_fields(TIME, [1000, 500, 1], lats, lons, {"x": f})
        np.testing.assert_array_equal(out["levels"], [1, 500, 1000])
        np.testing.assert_array_equal(out["lats"], [9.75, 10.0])
        np.testing.assert_array_equal(out["lons"], [0.0, 0.25])
        np.testing.assert_array_equal(out["x"][0], [[11, 10], [9, 8]])
        np.testing.assert_array_equal(out["x"][2], [[3, 2], [1, 0]])

    def test_ncar_files(self):
        self.assertEqual(src.ncar_pressure_file("t", datetime(2021, 7, 20, 13)),
                         "e5.oper.an.pl/202107/e5.oper.an.pl.128_130_t.ll025sc."
                         "2021072000_2021072023.nc")
        self.assertEqual(src.ncar_pressure_file("u", TIME),
                         "e5.oper.an.pl/202107/e5.oper.an.pl.128_131_u.ll025uv."
                         "2021072000_2021072023.nc")

    def test_save_and_read_back(self):
        lats, lons = np.arange(35.0, 39.01, 0.25), np.arange(-124.0, -119.99, 0.25)
        f = src.pressure_fields(TIME, LEVELS, lats, lons,
                                {k: v.astype(np.float32) for k, v in synthetic(lats, lons).items()})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "era5_3d.nc")
            src.save_pressure_fields(f, path)
            g = src.read_pressure_file(path)
        self.assertEqual(g["time"], TIME)
        for k in ("levels", "lats", "lons"):
            np.testing.assert_array_equal(f[k], g[k])
        for k in src.PRESSURE_FIELDS:
            np.testing.assert_array_equal(f[k], g[k], k)


class TestEra5State(unittest.TestCase):
    """ERA5's fields in the writer's form (erftools#88)."""
    lats = np.array([30.0, 31.0])
    lons = np.array([-100.0, -99.0])

    def state(self, **change):
        from erftools.preprocessing.era5.ReadERA5DataAndWriteERF_IC import era5_state
        fields = synthetic(self.lats, self.lons)
        fields.update(change)
        return era5_state(src.pressure_fields(TIME, LEVELS, self.lats, self.lons, fields))

    def test_omega_to_w(self):
        """Rising air (omega < 0) gives w > 0, w = -omega / (rho g)."""
        from erftools.preprocessing.erf_ic import dry_density
        omega = -np.ones((len(LEVELS), 2, 2))
        s = self.state(w=omega)
        k = LEVELS.index(500)
        rho = dry_density(s["t"][k], s["qv"][k], 500.0) * (1.0 + s["qv"][k])
        np.testing.assert_allclose(s["w"][k], 1.0 / (rho * 9.81), rtol=1e-3)
        self.assertTrue(np.all(s["w"] > 0))

    def test_mixing_ratios_and_height(self):
        """ERA5's contents are per kg of moist air; ERF takes mixing ratios (per kg of dry
        air), and heights from the geopotential."""
        s = self.state()
        f = synthetic(self.lats, self.lons)
        dry = 1.0 - f["q"] - f["clwc"] - f["crwc"]
        np.testing.assert_allclose(s["qv"], f["q"] / dry)
        np.testing.assert_allclose(s["qc"], f["clwc"] / dry)
        np.testing.assert_allclose(s["height"], f["z"] / 9.81)


class TestWriter(unittest.TestCase):
    lats = np.arange(30.0, 40.01, 0.25)
    lons = np.arange(-125.0, -114.99, 0.25)

    def lcc(self):
        from erftools.utils.projection import create_lcc_mapping
        return create_lcc_mapping([40.0, -125.0, 30.0, -115.0])

    def test_any_order_in_gives_the_same_file(self):
        """The writer depends only on the fields, not the order a source gives them in."""
        fields = synthetic(self.lats, self.lons)
        up = src.pressure_fields(TIME, LEVELS, self.lats, self.lons, fields)
        down = src.pressure_fields(TIME, LEVELS[::-1], self.lats[::-1], self.lons,
                                   {k: v[::-1, ::-1, :] for k, v in fields.items()})
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            a = write_in(d1, up, self.lcc())
            b = write_in(d2, down, self.lcc())
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all(np.isfinite(a)))

    def test_missing_values_stop_it(self):
        fields = synthetic(self.lats, self.lons)
        fields["t"] = np.ma.array(fields["t"], mask=False)
        fields["t"][0, 0, 0] = np.ma.masked
        f = src.pressure_fields(TIME, LEVELS, self.lats, self.lons, fields)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                write_in(d, f, self.lcc())


@unittest.skipUnless(NETWORK, "set ERFTOOLS_NETWORK_TESTS=1 to read from NCAR's ERA5 copy")
class TestNcar(unittest.TestCase):
    def test_read(self):
        f = src.read_pressure_ncar(TIME, AREA)
        np.testing.assert_array_equal(f["levels"], LEVELS)
        np.testing.assert_array_equal(f["lats"][[0, -1]], [35.0, 39.0])
        np.testing.assert_array_equal(f["lons"][[0, -1]], [-124.0, -120.0])
        for name in src.PRESSURE_FIELDS:
            self.assertEqual(f[name].shape, (37, 17, 17), name)
            self.assertFalse(np.ma.getmaskarray(f[name]).any(), name)

    def test_too_recent(self):
        with self.assertRaises(FileNotFoundError) as e:
            src.read_pressure_ncar(datetime(2099, 1, 1), AREA)
        self.assertIn("source='cds'", str(e.exception))


def _have_cds():
    from erftools.preprocessing.workflows import have_cds_credentials
    return have_cds_credentials()


@unittest.skipUnless(NETWORK and _have_cds(),
                     "set ERFTOOLS_NETWORK_TESTS=1 and a CDS key (~/.cdsapirc) to compare the sources")
class TestSourcesAgree(unittest.TestCase):
    """The same ERA5 hour and area from CDS (GRIB) and from NCAR (netCDF): the same grid and
    levels; the winds, vorticity and condensate identical, the rest to the last bits (GRIB
    packing against single precision); and the ERF files they give the same to 2e-6."""
    EXACT = ("u", "v", "w", "vo", "clwc", "crwc")

    def test_agree(self):
        import cdsapi
        from erftools.utils.projection import create_lcc_mapping
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cds.grib")
            cdsapi.Client(progress=False, retry_max=3, sleep_max=10, timeout=60).retrieve(
                "reanalysis-era5-pressure-levels", {
                    "product_type": ["reanalysis"],
                    "variable": ["geopotential", "temperature", "u_component_of_wind",
                                 "v_component_of_wind", "vertical_velocity", "specific_humidity",
                                 "relative_humidity", "vorticity",
                                 "specific_cloud_liquid_water_content",
                                 "specific_rain_water_content"],
                    "pressure_level": [str(p) for p in LEVELS],
                    "year": f"{TIME:%Y}", "month": f"{TIME:%m}", "day": f"{TIME:%d}",
                    "time": [f"{TIME:%H:%M}"], "area": AREA, "data_format": "grib",
                    "download_format": "unarchived"}, path)
            a = src.read_pressure_grib(path)
        b = src.read_pressure_ncar(TIME, AREA)
        self.assertEqual(a["time"], b["time"])
        for k in ("levels", "lats", "lons"):
            np.testing.assert_array_equal(a[k], b[k], k)
        for name in src.PRESSURE_FIELDS:
            if name in self.EXACT:
                self.assertTrue(np.ma.allequal(a[name], b[name]), name)
            else:
                scale = np.abs(a[name]).max()
                self.assertLessEqual(np.abs(a[name] - b[name]).max(), 1e-6 * scale, name)
        lcc = create_lcc_mapping(AREA)
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            np.testing.assert_allclose(write_in(d1, a, lcc), write_in(d2, b, lcc),
                                       rtol=2e-6, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
