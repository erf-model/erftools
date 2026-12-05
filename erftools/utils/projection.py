"""Map projections used by the preprocessing and diagnostics tools."""


def create_lcc_mapping(area):
    """A PROJ string for a Lambert conformal conic projection centered on area, given as
    (lat_max, lon_min, lat_min, lon_max) in degrees, with standard parallels a sixth of the
    area's height inside its southern and northern edges."""
    lat_max, lon_min, lat_min, lon_max = area
    delta = lat_max - lat_min
    lon0 = (lon_min + lon_max) / 2
    lat0 = (lat_min + lat_max) / 2
    lat_1 = lat_min + delta / 6
    lat_2 = lat_max - delta / 6
    return (f"+proj=lcc +lat_1={lat_1:.6f} +lat_2={lat_2:.6f} "
            f"+lat_0={lat0:.6f} +lon_0={lon0:.6f} +datum=WGS84 +units=m +no_defs")


def calculate_utm_zone(longitude):
    """The UTM zone of a longitude [degrees E]."""
    return int((longitude + 180) // 6) + 1
