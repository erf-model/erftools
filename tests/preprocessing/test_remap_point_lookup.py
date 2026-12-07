"""RemappedHRRR returns the values at the requested output points, for an output grid on its
own Lambert projection (whose points are not a regular grid in HRRR's coordinates).

run: python tests/preprocessing/test_remap_point_lookup.py
"""
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pre_config as _config  # noqa: E402
from erftools.grids import LambertConformalGrid  # noqa: E402
from erftools.preprocessing.hrrr import NativeHRRR  # noqa: E402
from erftools.preprocessing import terrain_remap as TR  # noqa: E402

NX, NY, NZ = 9, 7, 3


def _remapped():
    """A RemappedHRRR on a 3 km grid centered at 37N 121.5W (24 degrees west of HRRR's
    central meridian), each field holding a code of its own (i, j, k) indices."""
    grid = LambertConformalGrid(ref_lat=37.0, ref_lon=-121.5, truelat1=37.0,
                                stand_lon=-121.5, dx=3000.0, dy=3000.0, nx=NX, ny=NY)
    shell = NativeHRRR.__new__(NativeHRRR)
    shell.set_output_grid(grid)

    def code(nx, ny):
        k, j, i = np.meshgrid(np.arange(NZ), np.arange(ny), np.arange(nx), indexing="ij")
        return 10000.0 * k + 100.0 * j + i

    rem = TR.RemappedHRRR.__new__(TR.RemappedHRRR)
    rem.ds = xr.Dataset({
        "T": (("bottom_top", "south_north", "west_east"), code(NX, NY)),
        "U": (("bottom_top", "south_north", "west_east_stag"), code(NX + 1, NY)),
        "V": (("bottom_top", "south_north_stag", "west_east"), code(NX, NY + 1)),
    })
    rem.verbose = False
    for attr in ("grid", "xg", "yg", "xg_u", "yg_u", "xg_v", "yg_v"):
        setattr(rem, attr, getattr(shell, attr))
    return rem


def test_output_points_not_regular_in_hrrr_coordinates():
    rem = _remapped()
    # what the lookup used to assume: x varying only along i
    assert not np.allclose(rem.xg[:, 0], rem.xg[:, -1], rtol=0, atol=1e-3)


def test_all_points():
    rem = _remapped()
    for name, xi, yi, (nx, ny) in (("T", rem.xg, rem.yg, (NX, NY)),
                                   ("U", rem.xg_u, rem.yg_u, (NX + 1, NY)),
                                   ("V", rem.xg_v, rem.yg_v, (NX, NY + 1))):
        out = rem.interpxy(name, xi, yi)
        assert out.dims == ("bottom_top", "south_north", "west_east"), name
        assert np.array_equal(out.values, rem.ds[name].values), name


def test_boundary_strips():
    """to_wrfbdy asks for strips: the first and last columns or rows."""
    rem = _remapped()
    for idxs in ((slice(0, 2), slice(None)), (slice(-2, None), slice(None)),
                 (slice(None), slice(0, 2)), (slice(None), slice(-2, None))):
        out = rem.interpxy("U", rem.xg_u[idxs], rem.yg_u[idxs])
        want = rem.ds["U"].values[:, idxs[1], idxs[0]]
        assert np.array_equal(out.values, want), idxs


def test_point_off_the_grid_raises():
    rem = _remapped()
    try:
        rem.interpxy("T", rem.xg + 500.0, rem.yg)
    except ValueError as e:
        assert "not output grid points" in str(e)
    else:
        raise AssertionError("a point off the output grid was accepted")


if __name__ == "__main__":
    sys.exit(_config.run_as_script(globals()))
