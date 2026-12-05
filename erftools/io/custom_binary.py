"""Writers of the custom binary files ERF reads with erf.init_type = CustomBinary.

Two layouts, both native-endian, both read by ERF:

* 3-D (initial state and lateral forcing, erf.custom_binary.init_file and
  erf.custom_binary.boundary_data_dir): int32 ncol, nrow, nz, nvar; float32 latitude
  (ncol x nrow), longitude (ncol x nrow), x (ncol), y (nrow), z (nz), then each variable
  (ncol x nrow x nz).
* surface (erf.custom_binary.surface_data_dir): the same without latitude and longitude.

Every 2-D or 3-D block is written with x fastest, then y, then z.  The variables are taken in
the order of point_data, so the caller fixes the order ERF expects.
"""
import numpy as np

_FLOAT = np.dtype("=f4")
_INT = np.dtype("=i4")


def _write(output_binary, x_grid, y_grid, z_grid, point_data, lat_erf=None, lon_erf=None):
    x_grid = np.asarray(x_grid)
    y_grid = np.asarray(y_grid)
    z_grid = np.asarray(z_grid)
    nrow, ncol = x_grid.shape
    nz = z_grid.shape[2]
    point_data = point_data or {}

    with open(output_binary, "wb") as f:
        f.write(np.array([ncol, nrow, nz, len(point_data)], dtype=_INT).tobytes())
        if lat_erf is not None:
            # lat_erf and lon_erf are indexed [i, j, 0]
            f.write(np.asarray(lat_erf)[:ncol, :nrow, 0].T.astype(_FLOAT).tobytes())
            f.write(np.asarray(lon_erf)[:ncol, :nrow, 0].T.astype(_FLOAT).tobytes())
        f.write(x_grid[0, :].astype(_FLOAT).tobytes())
        f.write(y_grid[:, 0].astype(_FLOAT).tobytes())
        # the mean height of each level, level by level (the same sums as before)
        f.write(np.array([np.mean(z_grid[:, :, k]) for k in range(nz)]).astype(_FLOAT).tobytes())
        for name, data in point_data.items():
            # data is indexed [i, j, k]
            data = np.asarray(data)
            if data.ndim != 3 or data.shape[0] < ncol or data.shape[1] < nrow or data.shape[2] < nz:
                raise ValueError(f"{name}: shape {data.shape}, needs at least {(ncol, nrow, nz)}")
            block = data[:ncol, :nrow, :nz]
            f.write(np.transpose(block, (2, 1, 0)).astype(_FLOAT).tobytes())


def write_custom_binary_3d(output_binary, lat_erf, lon_erf, x_grid, y_grid, z_grid, point_data):
    """A 3-D custom binary file: initial state or lateral-forcing data.

    x_grid, y_grid : (nrow, ncol) projected coordinates of a regular grid
    z_grid         : (nrow, ncol, nz) heights; each level's mean is written
    lat_erf, lon_erf : (ncol, nrow, 1) latitude and longitude [degrees]
    point_data     : dict of name -> (ncol, nrow, nz) array, in ERF's order
    """
    if lat_erf is None or lon_erf is None:
        raise ValueError("a 3-D custom binary file needs latitude and longitude: "
                         "ERF reads them from every 3-D file")
    _write(output_binary, x_grid, y_grid, z_grid, point_data, lat_erf, lon_erf)


def write_custom_binary_surface(output_binary, x_grid, y_grid, z_grid, point_data):
    """A surface custom binary file (no latitude or longitude); arguments as for
    write_custom_binary_3d, with nz = 1."""
    _write(output_binary, x_grid, y_grid, z_grid, point_data)
