"""Tests of the WRF &physics options erftools maps to ERF's (erftools.wrf.namelist).

    python tests/wrf/test_namelist_physics.py
"""
import os
import sys
import unittest
import warnings

try:
    import erftools.wrf.namelist.input  # noqa: F401
except ImportError:  # running from a source checkout without an install
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from erftools.wrf.namelist.input import Physics

BASE = dict(bl_pbl_physics=1, sf_sfclay_physics=1, mp_physics=0, ra_lw_physics=0,
            ra_sw_physics=0, sf_surface_physics=0, cu_physics=0)


def physics(**kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p = Physics(dict(BASE, **kw))
    return p, [str(m.message) for m in w]


class TestPhysicsMappings(unittest.TestCase):
    def test_microphysics(self):
        for wrf, erf in [(1, "Kessler"), (6, "WSM6"), (16, "WDM6"), (10, "Morrison")]:
            self.assertEqual(physics(mp_physics=wrf)[0].mp_physics, [erf])

    def test_pbl(self):
        for wrf, erf in [(1, "YSU"), (2, "MYJ"), (99, "MRF")]:
            self.assertEqual(physics(bl_pbl_physics=wrf)[0].bl_pbl_physics, [erf])

    def test_mynn(self):
        p, w = physics(bl_pbl_physics=5, bl_mynn_edmf=1)
        self.assertEqual(p.bl_pbl_physics, ["MYNNEDMF"])
        self.assertEqual(w, [])
        p, w = physics(bl_pbl_physics=5, bl_mynn_edmf=0, bl_mynn_closure=2.5)
        self.assertEqual(p.bl_pbl_physics, ["MYNN25"])
        self.assertEqual(w, [])
        p, w = physics(bl_pbl_physics=5)                       # bl_mynn_edmf not given
        self.assertEqual(p.bl_pbl_physics, ["MYNN25"])
        self.assertTrue(any("bl_mynn_edmf is not set" in m for m in w))
        self.assertTrue(any("MYNN level 2.6 selected" in m for m in w))   # WRF's default closure

    def test_mynn_per_domain(self):
        p, _ = physics(bl_pbl_physics=[5, 5], sf_sfclay_physics=[5, 5], bl_mynn_edmf=[1, 0],
                       bl_mynn_closure=2.5)
        self.assertEqual(p.bl_pbl_physics, ["MYNNEDMF", "MYNN25"])

    def test_radiation_and_land(self):
        p, _ = physics(ra_lw_physics=4, ra_sw_physics=4, sf_surface_physics=4)
        self.assertEqual((p.ra_physics, p.surface_physics), (["RRTMGP"], ["NoahMP"]))


if __name__ == "__main__":
    unittest.main()
