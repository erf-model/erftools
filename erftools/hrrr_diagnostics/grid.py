"""Cropping HRRR's grid to the region."""
import numpy as np


def crop_to_area(lats, lons, area, proj4):
    """The part of a 2-D lat/lon grid (HRRR's Lambert conformal grid) inside the region.

    The grid and the region's south-west and north-east corners are projected with proj4;
    the result is the smallest index box holding every grid point inside the projected box.

    Returns (rows, cols, x, y): the slices of the box, and the projected coordinates [m] of its
    points, shaped like the box.
    """
    from pyproj import Transformer

    lat_max, lon_min, lat_min, lon_max = area
    to_map = Transformer.from_crs("EPSG:4326", proj4, always_xy=True)
    x, y = to_map.transform(np.asarray(lons), np.asarray(lats))
    x0, y0 = to_map.transform(lon_min, lat_min)
    x1, y1 = to_map.transform(lon_max, lat_max)
    inside = ((x >= min(x0, x1)) & (x <= max(x0, x1)) &
              (y >= min(y0, y1)) & (y <= max(y0, y1)))
    if not inside.any():
        raise ValueError(f"no HRRR grid point lies inside the area {area}")
    i, j = np.where(inside)
    rows = slice(i.min(), i.max() + 1)
    cols = slice(j.min(), j.max() + 1)
    return rows, cols, x[rows, cols], y[rows, cols]
