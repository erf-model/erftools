"""NativeHRRR.output_winds turns HRRR's grid-relative winds to the output grid's axes.

run: python tests/preprocessing/test_hrrr_winds.py
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pre_config as _config  # noqa: E402
from erftools.grids import LambertConformalGrid  # noqa: E402
from erftools.preprocessing.hrrr import NativeHRRR, hrrr_projection  # noqa: E402

NX, NY, NZ = 10, 8, 2
N_HRRR = np.sin(np.radians(38.5))  # cone constant of HRRR's projection


def _grid(ref_lat=37.0, ref_lon=-121.5, truelat=37.0):
    return LambertConformalGrid(ref_lat=ref_lat, ref_lon=ref_lon, truelat1=truelat,
                                stand_lon=ref_lon, dx=3000.0, dy=3000.0, nx=NX, ny=NY)


def _snapshot(grid, u, v):
    """A NativeHRRR holding a uniform grid-relative wind (u, v) on a 3 km patch of HRRR's
    grid around the output grid"""
    snap = NativeHRRR.__new__(NativeHRRR)
    snap.verbose = False
    snap.set_output_grid(grid)
    xs = np.arange(snap.xg_u.min() - 6e3, snap.xg_u.max() + 6e3, 3e3)
    ys = np.arange(snap.yg_v.min() - 6e3, snap.yg_v.max() + 6e3, 3e3)
    ones = np.ones((NZ, ys.size, xs.size))
    snap.ds = xr.Dataset(
        {"U": (("bottom_top", "south_north", "west_east"), u * ones),
         "V": (("bottom_top", "south_north", "west_east"), v * ones)},
        coords={"x": ("west_east", xs), "y": ("south_north", ys)})
    return snap


def test_same_projection_unchanged():
    grid = _grid(ref_lat=38.5, ref_lon=-97.5, truelat=38.5)  # HRRR's own projection
    U, V = _snapshot(grid, 3.0, -2.0).output_winds()
    assert np.allclose(U.values, 3.0, rtol=0, atol=1e-9)
    assert np.allclose(V.values, -2.0, rtol=0, atol=1e-9)


def test_angle_from_cone_constants():
    """A wind along HRRR's x axis, seen on an output grid centered at 121.5W: the output x
    axis is turned from HRRR's by n_hrrr (lon - lon_hrrr) - n_out (lon - lon_out), about
    -15 degrees there; in the old code U kept the full speed and V was zero."""
    grid = _grid()
    U, V = _snapshot(grid, 1.0, 0.0).output_winds()
    n_out = np.sin(np.radians(37.0))
    for comp, wind, stag in (("U", U, "U"), ("V", V, "V")):
        lon = grid.calc_lat_lon(stag)[1][0]  # (south_north, west_east*)
        theta = np.radians(N_HRRR * (lon + 97.5) - n_out * (lon + 121.5))
        want = np.cos(theta) if comp == "U" else -np.sin(theta)
        assert wind.dims == ("bottom_top", "south_north", "west_east"), comp
        assert np.allclose(wind.values, want[None], rtol=0, atol=1e-6), comp
    assert abs(np.degrees(np.arccos(U.values.mean())) - 14.9) < 0.1


def test_speed_kept():
    grid = _grid()
    snap = _snapshot(grid, 4.0, 3.0)
    U, V = snap.output_winds()
    # V at the U points, from the same rotation
    vu = snap.cosa_u.T * 3.0 - snap.sina_u.T * 4.0
    assert np.allclose(np.hypot(U.values[0], vu), 5.0, rtol=0, atol=1e-9)


def test_boundary_strip_matches_full():
    grid = _grid()
    snap = _snapshot(grid, 1.0, 2.0)
    U, V = snap.output_winds()
    idxs = (slice(-3, None), slice(None))
    Us, Vs = snap.output_winds(idxs)
    assert np.allclose(Us.values, U.values[:, :, -3:])
    assert np.allclose(Vs.values, V.values[:, :, -3:])


def test_wrfinput_attrs():
    grid = _grid()
    snap = _snapshot(grid, 0.0, 0.0)
    snap.datetime = pd.Timestamp("2021-07-20 00:00")
    snap.ds = snap.ds.expand_dims(bottom_top_stag=51)
    a = snap._wrfinput_attrs()
    assert a["WEST-EAST_GRID_DIMENSION"] == NX + 1 and a["SOUTH-NORTH_GRID_DIMENSION"] == NY + 1
    assert a["BOTTOM-TOP_GRID_DIMENSION"] == 51
    assert a["DX"] == 3000.0 and a["SIMULATION_START_DATE"] == "2021-07-20_00:00:00"
    assert a["MAP_PROJ"] == 1 and a["TRUELAT2"] == 37.0 and a["STAND_LON"] == -121.5


if __name__ == "__main__":
    sys.exit(_config.run_as_script(globals()))
