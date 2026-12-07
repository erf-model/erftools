"""The shared writer of ERF's initial-state file from pressure-level data (erftools#87): the
pressure on each level is the level's own, so theta and the dry density follow from T and qv
there.

run: python tests/preprocessing/test_erf_ic.py
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pre_config as _config  # noqa: E402,F401
from erftools.preprocessing.erf_ic import dry_density, potential_temperature, write_erf_ic  # noqa: E402

LEVELS = np.array([1.0, 10.0, 100.0, 300.0, 500.0, 700.0, 850.0, 1000.0])
NAMES = ["density", "uvel", "vvel", "wvel", "theta", "qv", "qc", "qr"]


def read_latlon(path):
    """The latitude and longitude of each column of ERF's custom binary file, (nrow, ncol)."""
    d = np.fromfile(path, dtype="=f4")
    nc, nr = (int(v) for v in np.frombuffer(d[:2].tobytes(), dtype="=i4"))
    return d[4:4 + nc * nr].reshape(nr, nc), d[4 + nc * nr:4 + 2 * nc * nr].reshape(nr, nc)


def read_ic(path):
    """The fields of ERF's custom binary initial-state file, each (nz, nrow, ncol), and the
    level heights."""
    d = np.fromfile(path, dtype="=f4")
    nc, nr, nz, nv = (int(v) for v in np.frombuffer(d[:4].tobytes(), dtype="=i4"))
    n = nc * nr * nz
    off = d.size - nv * n
    z = d[off - nz:off]
    return z, {name: d[off + i * n: off + (i + 1) * n].reshape(nz, nr, nc)
               for i, name in enumerate(NAMES)}


def uniform_state(lats, lons):
    """A horizontally uniform atmosphere on LEVELS, so the ERF grid's values are the levels'."""
    p = LEVELS[:, None, None]
    shape = (LEVELS.size, lats.size, lons.size)
    t = np.broadcast_to(np.maximum(300.0 - 60.0 * np.log10(1000.0 / p), 200.0), shape).copy()
    height = np.zeros(shape)
    for k in range(LEVELS.size - 2, -1, -1):
        height[k] = height[k + 1] + 287.0 / 9.81 * 0.5 * (t[k] + t[k + 1]) * np.log(p[k + 1] / p[k])
    one = np.ones(shape)
    return {"time": datetime(2020, 8, 26), "levels": LEVELS, "lats": lats, "lons": lons,
            "height": height, "t": t, "u": 5.0 * one, "v": -2.0 * one, "w": 0.1 * one,
            "qv": 0.01 * (p / 1000.0) ** 3 * one, "qc": 1e-5 * one, "qr": 0.0 * one}


def write_and_read(state, area):
    from erftools.utils.projection import create_lcc_mapping
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            write_erf_ic(state, create_lcc_mapping(area), "x", source_vtk="Output/src.vtk",
                         output_binary="Output/ic.bin", vtk_dir="Output",
                         extents_file="Output/extents.txt")
            with open("Output/extents.txt") as f:
                extents = f.read()
            return read_ic("Output/ic.bin"), extents
        finally:
            os.chdir(cwd)


class TestAcross180(unittest.TestCase):
    """erftools#98: an area across 180 degrees gives the ERF file of the same data across 0
    degrees, the same pattern 180 degrees away (the projection only turns with the area)."""

    def test_same_as_across_0(self):
        lats = np.arange(-40.0, -9.99, 0.5)
        offsets = np.arange(-20.0, 20.01, 0.5)            # longitudes from the area's middle
        out = []
        for middle in (0.0, 180.0):
            lons = middle + offsets                       # -20..20, or 160..200
            state = uniform_state(lats, lons)
            # winds and moisture that vary along the area, so a misplaced column shows
            state["u"] = state["u"] + offsets[None, None, :] * 0.2
            state["qv"] = state["qv"] * (1.0 + 0.01 * offsets[None, None, :])
            area = [-10.0, middle - 20.0, -40.0, middle + 20.0]
            out.append(write_and_read(state, area))
        (z0, f0), e0 = out[0]
        (z1, f1), e1 = out[1]
        self.assertEqual(e0, e1)
        np.testing.assert_array_equal(z0, z1)
        for name in ("density", "uvel", "vvel", "theta", "qv"):
            np.testing.assert_allclose(f1[name], f0[name], rtol=1e-6, atol=1e-6, err_msg=name)


class TestWriteErfIc(unittest.TestCase):
    def test_level_pressure(self):
        from erftools.utils.projection import create_lcc_mapping
        lats, lons = np.arange(30.0, 40.01, 0.5), np.arange(-100.0, -89.99, 0.5)
        state = uniform_state(lats, lons)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                write_erf_ic(state, create_lcc_mapping([40.0, -100.0, 30.0, -90.0]), "x",
                             source_vtk="Output/src.vtk", output_binary="Output/ic.bin",
                             vtk_dir="Output", extents_file="Output/extents.txt")
                z, f = read_ic("Output/ic.bin")
            finally:
                os.chdir(cwd)
        # ERF's levels: the surface, then the pressure levels from the bottom up
        t, qv = state["t"][::-1, 0, 0], state["qv"][::-1, 0, 0]
        p = LEVELS[::-1]
        np.testing.assert_allclose(z[1:], state["height"][::-1, 0, 0], rtol=1e-6)
        np.testing.assert_allclose(f["theta"][1:, 0, 0], potential_temperature(t, p), rtol=1e-6)
        np.testing.assert_allclose(f["density"][1:, 0, 0], dry_density(t, qv, p), rtol=1e-6)
        np.testing.assert_allclose(f["qv"][1:, 0, 0], qv, rtol=1e-6)
        np.testing.assert_allclose(f["wvel"][1:, 0, 0], 0.1, rtol=1e-6)
        # the surface level takes the lowest level's values
        np.testing.assert_array_equal(f["theta"][0], f["theta"][1])

    def test_bilinear(self):
        """erftools#102: a field linear in latitude and longitude comes through exactly (the
        interpolation's weights were swapped, off by up to a cell's change)."""
        from erftools.utils.projection import create_lcc_mapping
        lats, lons = np.arange(20.0, 40.01, 0.5), np.arange(-100.0, -79.99, 0.5)
        state = uniform_state(lats, lons)
        lat3, lon3 = lats[None, :, None], lons[None, None, :]
        state["qv"] = 0.01 + 1e-4 * (lon3 + 100.0) + 2e-4 * (lat3 - 20.0) + 0.0 * state["qv"]
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                write_erf_ic(state, create_lcc_mapping([40.0, -100.0, 20.0, -80.0]), "x",
                             source_vtk="Output/src.vtk", output_binary="Output/ic.bin",
                             vtk_dir="Output", extents_file="Output/extents.txt")
                _, f = read_ic("Output/ic.bin")
                lat, lon = read_latlon("Output/ic.bin")
            finally:
                os.chdir(cwd)
        want = 0.01 + 1e-4 * (lon + 100.0) + 2e-4 * (lat - 20.0)
        for k in range(f["qv"].shape[0]):
            np.testing.assert_allclose(f["qv"][k], want, rtol=0, atol=2e-8)   # float32

    def test_missing_field(self):
        state = uniform_state(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        del state["qv"]
        with self.assertRaises(ValueError):
            write_erf_ic(state, None, "x", "a.vtk", "b.bin", ".", "c.txt")


if __name__ == "__main__":
    unittest.main()
