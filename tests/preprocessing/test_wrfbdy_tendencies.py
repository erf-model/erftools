"""combine_wrfbdy joins to_wrfbdy snapshots into a wrfbdy file with the tendencies ERF reads.

run: python tests/preprocessing/test_wrfbdy_tendencies.py
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pre_config as _config  # noqa: E402
from erftools.preprocessing.hrrr import (  # noqa: E402
    WRFBDY_NEXT_TIME, WRFBDY_THIS_TIME, combine_wrfbdy)

BW, NZ, NY, NX = 3, 4, 5, 6
SIDES = {"BXS": "south_north", "BXE": "south_north", "BYS": "west_east", "BYE": "west_east"}


def _snapshot(time, scale):
    """A dataset shaped like to_wrfbdy's: one time, U and MU on each side, a coordinate
    and the USE_THETA_M attribute; every value is scale times its position code"""
    ds = xr.Dataset({"Times": ("Time", [bytes(time.strftime("%Y-%m-%d_%H:%M:%S"), "utf-8")])})
    for side, lat in SIDES.items():
        n = NY if lat == "south_north" else NX
        code3 = np.arange(BW * NZ * n, dtype=np.float32).reshape(1, BW, NZ, n)
        ds[f"U_{side}"] = (("Time", "bdy_width", "bottom_top", lat), scale * code3)
        ds[f"MU_{side}"] = (("Time", "bdy_width", lat), scale * code3[:, :, 0])
    ds = ds.assign_coords(XLAT=(("south_north",), np.linspace(36, 38, NY)))
    ds.attrs["USE_THETA_M"] = 1
    return ds


def _snapshots(n, freq="1h"):
    times = pd.date_range("2021-07-20 00:00", periods=n, freq=freq)
    return [_snapshot(t, 1.0 + it) for it, t in enumerate(times)]


def test_records_and_tendencies():
    snaps = _snapshots(3)
    bdy = combine_wrfbdy(snaps)
    assert bdy.sizes["Time"] == 2
    assert [t.decode() for t in bdy["Times"].values] == ["2021-07-20_00:00:00", "2021-07-20_01:00:00"]
    for side in SIDES:
        for prefix in ("U", "MU"):
            b, bt = bdy[f"{prefix}_{side}"], bdy[f"{prefix}_BT{side[1:]}"]
            assert bt.dims == b.dims and bt.dtype == b.dtype
            for n in range(2):
                want = (snaps[n + 1][f"{prefix}_{side}"].values[0]
                        - snaps[n][f"{prefix}_{side}"].values[0]) / 3600.0
                assert np.array_equal(b.values[n], snaps[n][f"{prefix}_{side}"].values[0])
                assert np.allclose(bt.values[n], want, rtol=1e-6, atol=0)


def test_last_time_reconstructed():
    """ERF's last boundary time is the last record plus its tendency times the interval."""
    snaps = _snapshots(2)
    bdy = combine_wrfbdy(snaps)
    assert bdy.sizes["Time"] == 1
    last = bdy["U_BXE"].values[0] + 3600.0 * bdy["U_BTXE"].values[0]
    assert np.allclose(last, snaps[1]["U_BXE"].values[0], rtol=1e-6, atol=1e-6)


def test_metadata_times():
    """The update times WRF writes, which ERF reads when a file has a single record."""
    bdy = combine_wrfbdy(_snapshots(3, freq="3h"))
    assert [t.decode() for t in bdy[WRFBDY_THIS_TIME].values] == \
        ["2021-07-20_00:00:00", "2021-07-20_03:00:00"]
    assert [t.decode() for t in bdy[WRFBDY_NEXT_TIME].values] == \
        ["2021-07-20_03:00:00", "2021-07-20_06:00:00"]


def test_pc_attrs_and_coords():
    bdy = combine_wrfbdy(_snapshots(2))
    for side in SIDES:
        assert f"PC_{side}" in bdy and f"PC_BT{side[1:]}" in bdy
        assert not bdy[f"PC_{side}"].values.any()
    assert bdy.attrs["USE_THETA_M"] == 1
    assert not bdy.coords


def test_bad_times_raise():
    with pytest.raises(ValueError):
        combine_wrfbdy(_snapshots(1))
    snaps = _snapshots(3)
    with pytest.raises(ValueError):
        combine_wrfbdy([snaps[0], snaps[2], snaps[1]])  # out of order
    times = pd.to_datetime(["2021-07-20 00:00", "2021-07-20 01:00", "2021-07-20 03:00"])
    with pytest.raises(ValueError):
        combine_wrfbdy([_snapshot(t, 1.0) for t in times])  # uneven


if __name__ == "__main__":
    sys.exit(_config.run_as_script(globals()))
