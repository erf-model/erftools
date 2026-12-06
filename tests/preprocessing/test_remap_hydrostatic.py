"""terrain_remap.dry_column_mass and hydrostatic_ph on a moist column with known heights.

run: python tests/preprocessing/test_remap_hydrostatic.py
"""
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pre_config as _config  # noqa: E402
from erftools.constants import CONST_GRAV, R_d, R_v  # noqa: E402
from erftools.preprocessing.hrrr import hrrr_eta  # noqa: E402
from erftools.preprocessing.terrain_remap import dry_column_mass, hydrostatic_ph  # noqa: E402

P_TOP, MU_D, HGT, T0 = 2000.0, 95000.0, 150.0, 280.0


def _column(mu_d=MU_D, ny=2, nx=3):
    """A column on HRRR's eta levels (terrain-following: C1H = 1, C2H = 0) with dry
    hydrostatic column mass mu_d, temperature falling 6 K/km in ln p and moisture
    decreasing upward, carried as calc_perts leaves it: PH from the hypsometric heights,
    MU from the dry partial pressure at the lowest half level"""
    eta = hrrr_eta.values
    nz = eta.size - 1
    etah = 0.5 * (eta[1:] + eta[:-1])
    dnw = np.diff(eta)
    qv = 0.012 * etah ** 3
    pd_f = eta * mu_d + P_TOP                     # dry hydrostatic pressure, faces
    dp = (1.0 + qv) * mu_d * -dnw                 # total pressure increment per layer
    p_f = P_TOP + np.concatenate([np.cumsum(dp[::-1])[::-1], [0.0]])
    p_h = np.exp(0.5 * (np.log(p_f[1:]) + np.log(p_f[:-1])))
    t = T0 * (p_h / p_f[0]) ** 0.17
    tv = t * (1.0 + R_v / R_d * qv) / (1.0 + qv)
    rho_d = p_h / (R_d * t * (1.0 + R_v / R_d * qv))
    # hypsometric heights of the faces and half levels
    zf = HGT + np.concatenate([[0.0], np.cumsum(R_d / CONST_GRAV * tv * np.log(p_f[:-1] / p_f[1:]))])
    zh = zf[:-1] + R_d / CONST_GRAV * tv * np.log(p_f[:-1] / p_h)
    mu_partial = rho_d[0] * R_d * t[0] - P_TOP    # what calc_perts gives (C3F = 1, C4F = 0)

    b3 = lambda a: np.broadcast_to(a[:, None, None], (a.size, ny, nx))  # noqa: E731
    b2 = lambda v: np.full((ny, nx), v)  # noqa: E731
    ds = xr.Dataset({
        "QVAPOR": (("bottom_top", "south_north", "west_east"), b3(qv)),
        "ALB": (("bottom_top", "south_north", "west_east"), b3(1.0 / rho_d)),
        "AL": (("bottom_top", "south_north", "west_east"), b3(0.0 * rho_d)),
        "C1H": ("bottom_top", np.ones(nz)), "C2H": ("bottom_top", np.zeros(nz)),
        "RDNW": ("bottom_top", 1.0 / dnw),
        "PHB": (("bottom_top_stag", "south_north", "west_east"), b3(CONST_GRAV * zf)),
        "PH": (("bottom_top_stag", "south_north", "west_east"), b3(0.0 * zf)),
        "MUB": (("south_north", "west_east"), b2(0.9 * mu_d)),
        "MU": (("south_north", "west_east"), b2(mu_partial - 0.9 * mu_d)),
        "PSFC": (("south_north", "west_east"), b2(p_f[0])),
        "P_TOP": P_TOP,
    })
    return ds, zf, zh, pd_f


def test_dry_column_mass():
    ds, _, _, _ = _column()
    assert np.allclose(dry_column_mass(ds), MU_D, rtol=1e-12, atol=0)
    # the dry partial pressure at the lowest half level, as calc_perts has it, is too small
    assert float((ds["MUB"] + ds["MU"]).values.max()) < 0.99 * MU_D


def test_hydrostatic_heights():
    """The hydrostatic PH keeps the column's hypsometric heights (to the discretization,
    which is coarsest in the thin top layer); with calc_perts' mu_d it lowered the top by
    hundreds of metres (#78)."""
    ds, zf, zh, _ = _column()
    stats = hydrostatic_ph(ds)
    z = ((ds["PH"] + ds["PHB"]) / CONST_GRAV).values[:, 0, 0]
    z_half = 0.5 * (z[1:] + z[:-1])
    assert np.abs(z_half[:-1] - zh[:-1]).max() < 15.0  # 8.7 m here
    assert abs(z_half[-1] - zh[-1]) < 30.0      # 10 m here
    assert np.allclose((ds["MUB"] + ds["MU"]).values, MU_D, rtol=1e-12, atol=0)
    lo, hi = stats["dry_column_mass_relative_change"]
    assert 0.01 < lo <= hi

    # the old mu_d, for comparison
    old, _, _, _ = _column()
    mud = (old["MUB"] + old["MU"]).values[0, 0]
    alpha = (old["ALB"] + old["AL"]).values[:, 0, 0]
    phi = CONST_GRAV * HGT + np.concatenate(
        [[0.0], np.cumsum(-alpha * mud / old["RDNW"].values)])
    assert zf[-1] - phi[-1] / CONST_GRAV > 200.0  # 393 m here


if __name__ == "__main__":
    sys.exit(_config.run_as_script(globals()))
