"""Map overlays: geographic lines projected onto a model grid."""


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
        f.write("US state borders (erftools)\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {len(points)} float\n")
        for px, py in points:
            f.write(f"{px} {py} 0\n")
        f.write(f"LINES {len(lines)} {sum(len(line) + 1 for line in lines)}\n")
        for line in lines:
            f.write(f"{len(line)} {' '.join(str(i) for i in line)}\n")
