"""Tests of erftools.io: the custom binary files ERF reads, and the VTK writers.

The checksums pin the exact bytes: they are those of the writers in era5/IO.py and
ReadERA5DataAndWriteERF_SurfBC.py before these replaced them, on the inputs below.

    python tests/io/test_writers.py
"""
import hashlib
import os
import sys
import tempfile
import unittest

import numpy as np

try:
    import erftools.io  # noqa: F401
except ImportError:  # running from a source checkout without an install
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from erftools.io import (write_custom_binary_3d, write_custom_binary_surface,
                         write_binary_vtk_cartesian_file, write_binary_vtk_structured_grid,
                         write_binary_vtk_structured_grid_surface, write_structured_grid)

GOLDEN = {
    "custom_binary_3d": "747f7e72c11f7abcad1ca24be1bac2c527826a451a4c4519b828613893fbdfca",
    "custom_binary_surface": "7b30c7cec5d5654117e587c6739d2100cae0d6fc52bf2633c47b2ba6a924403e",
    "vtk_cartesian": "62d62b4a57087ebb48bb6c4dd348b98e5ad7fc6f6ed8054ccc45b5591389b453",
    "vtk_source": "6ae5712f6f4bad656092f1347bdfbcf520e5f649bd1526ec4ffaef4a56537ba7",
    "vtk_source_surface": "3ad458ea1b6806d42f878bdbd8b7566f64ee785f1348bf622fff6f5efd068456",
}


def inputs():
    ncol, nrow, nz = 5, 4, 3
    x = np.tile(np.linspace(-2.0e5, 2.0e5, ncol), (nrow, 1))
    y = np.tile(np.linspace(-1.0e5, 2.0e5, nrow)[:, None], (1, ncol))
    z = np.arange(nrow * ncol * nz, dtype=float).reshape(nrow, ncol, nz) + 1000.0 * np.arange(nz)
    lat = 25.0 + 0.1 * np.arange(ncol * nrow, dtype=float).reshape(ncol, nrow, 1)
    lon = -80.0 + 0.1 * np.arange(ncol * nrow, dtype=float).reshape(ncol, nrow, 1)
    data = {n: np.sin(np.arange(ncol * nrow * nz, dtype=float) + i).reshape(ncol, nrow, nz)
            for i, n in enumerate(("rho", "u", "theta"))}
    xs, ys = x.T.copy(), y.T.copy()          # source grid (nx, ny)
    zs = np.transpose(z, (1, 0, 2)).copy()   # (nx, ny, nz)
    sdat = dict(data, latitude=lat.repeat(nz, axis=2))
    vel = np.stack([data["rho"], data["u"], data["theta"]], axis=-1)
    return x, y, z, lat, lon, data, xs, ys, zs, sdat, vel, nz


class WriterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.n = 0

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, fn, *args):
        self.n += 1
        path = os.path.join(self.tmp.name, f"f{self.n}")
        fn(path, *args)
        with open(path, "rb") as f:
            return f.read()


@unittest.skipUnless(sys.byteorder == "little", "the custom binary checksums are little-endian")
class TestGolden(WriterTest):
    def test_bytes_unchanged(self):
        x, y, z, lat, lon, data, xs, ys, zs, sdat, vel, nz = inputs()
        out = {
            "custom_binary_3d": self.write(write_custom_binary_3d, lat, lon, x, y, z, data),
            "custom_binary_surface": self.write(write_custom_binary_surface, x, y, z[:, :, :1],
                                                {k: v[:, :, :1] for k, v in data.items()}),
            "vtk_cartesian": self.write(write_binary_vtk_cartesian_file, x, y, z, nz, [], False, data),
            "vtk_source": self.write(write_binary_vtk_structured_grid, xs, ys, zs, nz, [1], True, sdat, vel),
            "vtk_source_surface": self.write(write_binary_vtk_structured_grid_surface, xs, ys, zs, nz, [], True, data),
        }
        for key, blob in out.items():
            self.assertEqual(hashlib.sha256(blob).hexdigest(), GOLDEN[key], key)


class TestCustomBinaryLayout(WriterTest):
    def test_3d_layout(self):
        x, y, z, lat, lon, data, *_ = inputs()
        raw = self.write(write_custom_binary_3d, lat, lon, x, y, z, data)
        ncol, nrow, nz, nvar = np.frombuffer(raw, dtype="=i4", count=4)
        self.assertEqual((ncol, nrow, nz, nvar), (5, 4, 3, 3))
        vals = np.frombuffer(raw, dtype="=f4", offset=16)
        self.assertEqual(vals.size, 2 * ncol * nrow + ncol + nrow + nz + nvar * ncol * nrow * nz)
        np.testing.assert_allclose(vals[:ncol * nrow].reshape(nrow, ncol), lat[:, :, 0].T, rtol=1e-6)
        start = 2 * ncol * nrow + ncol + nrow + nz
        theta = vals[start + 2 * ncol * nrow * nz:].reshape(nz, nrow, ncol)
        np.testing.assert_allclose(theta, np.transpose(data["theta"], (2, 1, 0)), rtol=1e-6)

    def test_surface_has_no_latlon(self):
        x, y, z, lat, lon, data, *_ = inputs()
        surf = {k: v[:, :, :1] for k, v in data.items()}
        raw = self.write(write_custom_binary_surface, x, y, z[:, :, :1], surf)
        self.assertEqual(len(raw), 16 + 4 * (5 + 4 + 1 + 3 * 5 * 4))

    def test_3d_needs_latlon(self):
        x, y, z, lat, lon, data, *_ = inputs()
        with self.assertRaises(ValueError):
            write_custom_binary_3d(os.path.join(self.tmp.name, "bad"), None, None, x, y, z, data)

    def test_short_data_rejected(self):
        x, y, z, lat, lon, data, *_ = inputs()
        data["u"] = data["u"][:, :, :2]
        with self.assertRaises(ValueError):
            write_custom_binary_3d(os.path.join(self.tmp.name, "bad"), lat, lon, x, y, z, data)


class TestStructuredGrid(WriterTest):
    def test_point_order(self):
        ny, nx, nz = 3, 4, 2
        x, y = np.meshgrid(np.arange(nx, dtype=float), 10.0 * np.arange(ny))
        z = np.broadcast_to(100.0 * np.arange(nz), (ny, nx, nz))
        t = np.arange(nx * ny * nz, dtype=float).reshape(ny, nx, nz)
        raw = self.write(write_structured_grid, x, y, z, {"t": t})
        self.assertIn(b"DIMENSIONS 4 3 2\n", raw)
        n = nx * ny * nz
        start = raw.index(b"POINTS 24 float\n") + len(b"POINTS 24 float\n")
        pts = np.frombuffer(raw, dtype=">f4", count=3 * n, offset=start).reshape(nz, ny, nx, 3)
        self.assertEqual(tuple(pts[1, 2, 3]), (3.0, 20.0, 100.0))
        key = b"SCALARS t float 1\nLOOKUP_TABLE default\n"
        vals = np.frombuffer(raw, dtype=">f4", count=n, offset=raw.index(key) + len(key))
        self.assertEqual(vals.reshape(nz, ny, nx)[1, 2, 3], t[2, 3, 1])


if __name__ == "__main__":
    unittest.main()
