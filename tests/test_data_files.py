"""The data files in erftools/data load from any working directory.

    python tests/test_data_files.py
"""
import os
import sys
import tempfile
import unittest

try:
    import erftools.data  # noqa: F401
except ImportError:  # running from a source checkout without an install
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from erftools.data import data_file, load_txt


class TestDataFiles(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)  # nowhere near the data

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def test_typical_atmosphere(self):
        for name, lo, hi in (("pressure", 1.0, 1100.0), ("temp", 150.0, 320.0),
                             ("theta", 250.0, 2000.0)):
            data = load_txt(f"typical_atmosphere/{name}_vs_z_actual.txt")
            self.assertEqual(data.shape[1], 2, name)
            self.assertGreater(data.shape[0], 10, name)
            self.assertTrue(lo <= data[:, 0].min() and data[:, 0].max() <= hi, name)
            self.assertGreaterEqual(data[:, 1].min(), 0.0, name)  # heights [m]

    def test_state_borders(self):
        data = load_txt("US_state_borders_coordinates.txt")
        self.assertEqual(data.shape[1], 3)
        self.assertTrue(-180.0 <= data[:, 0].min() and data[:, 0].max() <= -60.0)  # longitude
        self.assertTrue(15.0 <= data[:, 1].min() and data[:, 1].max() <= 72.0)     # latitude

    def test_existing_files_still_found(self):
        self.assertTrue(data_file("LANDUSE.TBL").is_file())
        self.assertTrue(data_file("hrrr_v4_grid.npz").is_file())


if __name__ == "__main__":
    unittest.main()
