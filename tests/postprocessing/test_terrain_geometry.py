"""The terrain-following geometry of ERF plotfiles, in erftools.postprocessing.plotting: node and cell heights from the Nu_nd
displacement ERF writes beside the cell data, layer thickness, values at a constant height above sea level or above ground, and a
vertical section drawn at physical height. Constructed arrays only (a known hill on a known stretched column); numpy and matplotlib.

    python tests/postprocessing/test_terrain_geometry.py
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from erftools.postprocessing import plotting as pl  # noqa: E402

NX, NY, NZ = 4, 3, 5
DZ = 10.0                                              # the uniform dz the plotfile Header gives
LEVELS = np.array([0.0, 5.0, 12.0, 21.0, 32.0, 45.0])  # node heights above the ground: stretched, top at 45 m


def ground():
    """Node ground height (NX+1, NY+1): a ramp in x and in y, so no two neighbouring columns or rows agree."""
    i = np.arange(NX + 1)[:, None] * np.ones(NY + 1)[None, :]
    j = np.ones(NX + 1)[:, None] * np.arange(NY + 1)[None, :]
    return 2.0 * i + 3.0 * j


def true_nodes():
    """Terrain-following levels: squeezed over higher ground, as ERF's are, so the cell thickness differs from column to column."""
    g = ground()[:, :, None]
    return g + LEVELS[None, None, :] * (1.0 - g / 60.0)


def nu_z():
    """What ERF writes as amrexvec_nu_z: each node's height minus the uniform grid's k*dz (prob_lo z = 0)."""
    return true_nodes() - DZ * np.arange(NZ + 1)[None, None, :]


class TestHeights(unittest.TestCase):
    def test_node_heights_undo_the_displacement(self):
        np.testing.assert_allclose(pl.node_heights(nu_z(), dz=DZ), true_nodes())

    def test_node_heights_do_not_add_the_domain_bottom(self):
        # ERF's nu_z is z_phys_nd - k*dz, and z_phys_nd already includes geometry.prob_lo: a run with the bottom at 100 m gives
        # z_phys = k*dz + nu_z, and prob_lo + k*dz + nu_z is 100 m too high. So there is no domain-bottom argument to add.
        with self.assertRaises(TypeError):
            pl.node_heights(nu_z(), dz=DZ, z_lo=100.0)

    def test_cell_heights_are_the_mean_of_the_eight_corners(self):
        zc = pl.cell_heights(true_nodes())
        self.assertEqual(zc.shape, (NX, NY, NZ))
        z = true_nodes()
        expect = sum(z[a:a + NX, b:b + NY, c:c + NZ] for a in (0, 1) for b in (0, 1) for c in (0, 1)) / 8.0
        np.testing.assert_allclose(zc, expect)

    def test_layer_thickness_shows_the_stretching(self):
        dz = pl.layer_thickness(true_nodes())
        self.assertEqual(dz.shape, (NX, NY, NZ))
        z = true_nodes()
        np.testing.assert_allclose(dz[1, 1], np.diff(z[1:3, 1:3].mean(axis=(0, 1))))   # the cell's four corner columns
        np.testing.assert_allclose(dz[0, 0], np.diff(LEVELS) * (1.0 - 2.5 / 60.0))     # stretched, and squeezed by the ground
        self.assertGreater(np.ptp(dz[:, :, 0]), 0.0)                                   # thinner over higher ground


class TestAtHeight(unittest.TestCase):
    def setUp(self):
        self.zc = pl.cell_heights(true_nodes())
        self.field = 3.0 * self.zc + 1.0                    # linear in height, so interpolation is exact

    def test_a_constant_height_above_sea_level(self):
        out = pl.at_height(self.field, self.zc, 20.0)
        self.assertEqual(out.shape, (NX, NY))
        np.testing.assert_allclose(out, 61.0)

    def test_below_the_lowest_or_above_the_highest_cell_centre_is_nan(self):
        self.assertTrue(np.isnan(pl.at_height(self.field, self.zc, 1.0)).any())        # under the first cell centre on the ramp
        self.assertTrue(np.isnan(pl.at_height(self.field, self.zc, 1000.0)).all())

    def test_a_constant_height_above_ground(self):
        surface = pl.node_heights(nu_z(), dz=DZ)[:, :, 0]
        out = pl.at_height(self.field, self.zc, 20.0, ground=surface)
        g = pl.cell_heights(np.repeat(surface[:, :, None], 2, axis=2))[:, :, 0]   # the ground under each cell centre
        np.testing.assert_allclose(out, 3.0 * (g + 20.0) + 1.0)

    def test_a_constant_k_level_follows_the_ground(self):
        k0 = self.zc[:, :, 1]
        self.assertGreater(np.ptp(k0), 1.0)                                         # not one height


class TestSection(unittest.TestCase):
    def test_a_section_is_drawn_at_physical_height_or_by_index(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        x_nodes = np.arange(NX + 1) * 80.0
        field = np.arange(NX * NY * NZ, dtype=float).reshape(NX, NY, NZ)
        fig, (a1, a2) = plt.subplots(1, 2)
        m1 = pl.terrain_section(a1, field, true_nodes(), x_nodes, j=1)
        m2 = pl.terrain_section(a2, field, true_nodes(), x_nodes, j=1, physical=False)
        z1 = np.asarray(m1.get_coordinates())[..., 1]
        z2 = np.asarray(m2.get_coordinates())[..., 1]
        side = 0.5 * (true_nodes()[:, 1, :] + true_nodes()[:, 2, :])               # the y-node pair around row j=1
        np.testing.assert_allclose(z1, side.T)
        np.testing.assert_allclose(z2, np.arange(NZ + 1)[:, None] * np.ones(NX + 1)[None, :])
        np.testing.assert_allclose(np.asarray(m1.get_array()).reshape(NZ, NX), field[:, 1, :].T)
        plt.close(fig)


if __name__ == '__main__':
    unittest.main()
