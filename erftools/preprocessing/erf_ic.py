"""ERF's initial-state (and lateral-forcing) file from data on pressure levels, shared by the
ERA5 and GFS readers.

The readers put their data into one form, a dict:

- "time": the datetime the data are for
- "levels": the pressure levels [hPa], ascending (top down)
- "lats", "lons": ascending latitudes and longitudes [degrees], longitudes in [-180, 180),
  or continuous past 180 for an area that crosses it
- (level, lat, lon) arrays:
  - "height": the levels' heights [m]
  - "t": temperature [K]
  - "u", "v": winds [m/s], east and north
  - "w": vertical velocity [m/s]
  - "qv", "qc", "qr": water vapor, cloud water and rain mixing ratios [kg/kg]
  - "rh" (relative humidity [%]) and "vo" (vorticity [1/s]): for the VTK file only

and write_erf_ic computes the rest on each level from the level's own pressure: the dry
density and the potential temperature ERF reads, and qsat for the plots.
"""
import os

import numpy as np
from pyproj import Transformer

from erftools.io import write_binary_vtk_structured_grid
from erftools.preprocessing import erf_grid
from erftools.preprocessing.plotting import plot_1d
from erftools.utils.microphysics import p_sat

R_D = 287.0      # J/(kg K), as the custom binary readers have always used
C_P = 1004.5     # J/(kg K)

STATE_FIELDS = ("height", "t", "u", "v", "w", "qv", "qc", "qr")


def dry_density(t, qv, p):
    """The dry air density [kg/m^3] at temperature t [K], vapor mixing ratio qv [kg/kg] and
    pressure p [hPa]."""
    return p * 100.0 / (R_D * t * (1.0 + 1.6 * qv))


def potential_temperature(t, p):
    """The potential temperature [K] at temperature t [K] and pressure p [hPa]."""
    return t * (1000.0 / p) ** (R_D / C_P)


def write_erf_ic(state, lambert_conformal, date_time_str, source_vtk, output_binary,
                 vtk_dir, extents_file):
    """Write ERF's custom binary initial-state file output_binary, a VTK file of the data on
    their own grid (source_vtk) and one on the ERF grid (in vtk_dir), and the domain extents
    (extents_file), from state in the form above."""
    missing = [k for k in STATE_FIELDS if k not in state]
    if missing:
        raise ValueError(f"pressure-level state without {', '.join(missing)}")
    masked = [k for k in STATE_FIELDS if np.ma.is_masked(state[k])]
    if masked:
        raise ValueError(f"pressure-level data with missing values: {', '.join(masked)}")

    levels = np.asarray(state["levels"], dtype=np.float64)
    lats, lons = state["lats"], state["lons"]
    nz, nx, ny = levels.size, lats.size, lons.size

    def layout(name):
        # (level, lat, lon) -> (lat from north to south, lon, level), as the writers take it
        a = state.get(name)
        if a is None:
            return np.zeros((nx, ny, nz))
        return np.transpose(np.ma.getdata(a)[:, ::-1, :], (1, 2, 0)).astype(np.float64)

    t, qv = layout("t"), layout("qv")
    p = np.broadcast_to(levels, t.shape)                  # each level's own pressure [hPa]
    z_grid = layout("height")
    theta = potential_temperature(t, p)
    rhod = dry_density(t, qv, p)
    ps = p_sat(t)
    qsat = 0.622 * ps / (p - ps)

    uvel, vvel = layout("u"), layout("v")
    velocity = np.stack([uvel, vvel, np.zeros_like(uvel)], axis=-1)
    scalars = {
        "latitude": None,
        "longitude": None,
        "density": rhod,
        "uvel": uvel,
        "vvel": vvel,
        "wvel": layout("w"),
        "theta": theta,
        "qv": qv,
        "qc": layout("qc"),
        "qr": layout("qr"),
        "rh": layout("rh"),
        "temperature": t,
        "vorticity": layout("vo"),
        "pressure": np.array(p),
        "qsat": qsat,
    }

    lon_grid, lat_grid = np.meshgrid(lons, lats)
    to_map = Transformer.from_crs("EPSG:4326", lambert_conformal, always_xy=True)
    x_grid, y_grid = to_map.transform(lon_grid, lat_grid)

    os.makedirs("Images", exist_ok=True)
    for path in (source_vtk, output_binary):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    os.makedirs(vtk_dir, exist_ok=True)

    write_binary_vtk_structured_grid(source_vtk, x_grid, y_grid, z_grid, nz, [], True,
                                     scalars, velocity)
    erf_grid.write_erf_grid_files(date_time_str, output_binary, lats, lons,
                                  x_grid, y_grid, z_grid, nx, ny, nz, [], lambert_conformal,
                                  scalars, lon_offset=0.0, vtk_dir=vtk_dir,
                                  extents_file=extents_file)
    plot_1d(t, scalars["pressure"], theta, qv, qsat, z_grid, [])
