"""Legacy VTK files for VisIt and ParaView: a 3-D structured grid, and state borders."""
import numpy as np


def write_structured_grid(filename, x, y, z, point_data=None):
    """A binary legacy VTK STRUCTURED_GRID.

    x, y : (ny, nx) horizontal coordinates of each column
    z    : (ny, nx, nz) height of each point
    point_data : dict of name -> (ny, nx, nz) scalar arrays
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    ny, nx = x.shape
    nz = z.shape[2]
    npoints = nx * ny * nz

    # VTK's point order: i fastest, then j, then k
    points = np.empty((nz, ny, nx, 3), dtype=">f4")
    points[..., 0] = x[np.newaxis, :, :]
    points[..., 1] = y[np.newaxis, :, :]
    points[..., 2] = np.moveaxis(z, 2, 0)

    with open(filename, "wb") as f:
        f.write(b"# vtk DataFile Version 3.0\n")
        f.write(b"HRRR fields (erftools.hrrr_diagnostics)\n")
        f.write(b"BINARY\n")
        f.write(b"DATASET STRUCTURED_GRID\n")
        f.write(f"DIMENSIONS {nx} {ny} {nz}\n".encode())
        f.write(f"POINTS {npoints} float\n".encode())
        f.write(points.tobytes())
        f.write(b"\n")
        if point_data:
            f.write(f"POINT_DATA {npoints}\n".encode())
            for name, data in point_data.items():
                data = np.asarray(data)
                if data.shape != (ny, nx, nz):
                    raise ValueError(f"{name}: shape {data.shape}, expected {(ny, nx, nz)}")
                f.write(f"SCALARS {name} float 1\n".encode())
                f.write(b"LOOKUP_TABLE default\n")
                f.write(np.moveaxis(data, 2, 0).astype(">f4").tobytes())
                f.write(b"\n")


def write_state_borders(filename, proj4, lon_range=(-125.0, -50.0), lat_range=(24.0, 50.0)):
    """The US state borders inside lon_range x lat_range, projected with proj4, as an ASCII
    legacy VTK POLYDATA of lines at z = 0 (to overlay on the fields in VisIt or ParaView)."""
    import cartopy.feature as cfeature
    from pyproj import Transformer

    to_map = Transformer.from_crs("EPSG:4326", proj4, always_xy=True)
    points, lines = [], []
    for geom in cfeature.STATES.with_scale("50m").geometries():
        boundary = geom.boundary
        parts = boundary.geoms if hasattr(boundary, "geoms") else [boundary]
        for part in parts:
            coords = [(lon, lat) for lon, lat in part.coords
                      if lon_range[0] <= lon <= lon_range[1] and lat_range[0] <= lat <= lat_range[1]]
            if len(coords) < 2:
                continue
            xs, ys = to_map.transform([c[0] for c in coords], [c[1] for c in coords])
            start = len(points)
            points.extend(zip(xs, ys))
            lines.append(range(start, start + len(coords)))

    with open(filename, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("US state borders (erftools.hrrr_diagnostics)\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {len(points)} float\n")
        for px, py in points:
            f.write(f"{px} {py} 0\n")
        f.write(f"LINES {len(lines)} {sum(len(line) + 1 for line in lines)}\n")
        for line in lines:
            f.write(f"{len(line)} {' '.join(str(i) for i in line)}\n")
