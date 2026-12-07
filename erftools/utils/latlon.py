"""Latitude and longitude helpers."""


def find_latlon_indices(domain_lons, domain_lats, lon, lat):
    """The indices of the first longitude and latitude of the (increasing) domain_lons and
    domain_lats greater than lon and lat, or 0 where there is none."""
    lat_idx = 0
    lon_idx = 0
    for i in range(len(domain_lats)):
        if lat < domain_lats[i]:
            lat_idx = i
            break
    for j in range(len(domain_lons)):
        if lon < domain_lons[j]:
            lon_idx = j
            break
    return lon_idx, lat_idx


def continuous_lons(lons):
    """Longitudes [degrees] in [-180, 180), except where they cross 180 degrees: then the
    ones east of it are given as 180 and more, so that sorted they stay continuous (an area
    from 170 E to 160 W gives 170 ... 200, not -180 ... -160 followed by 170 ... 180)."""
    import numpy as np
    lons = (np.asarray(lons, dtype=np.float64) + 180.0) % 360.0 - 180.0
    if lons.size < 2:
        return lons
    s = np.unique(lons)
    if s.size < 2:
        return lons
    gaps = np.diff(s)
    k = int(np.argmax(gaps))
    # a gap inside the sorted longitudes larger than the one around the globe from the last
    # to the first: the data wrap at 180 degrees, and the western part comes first
    if gaps[k] > 360.0 - (s[-1] - s[0]):
        lons = np.where(lons <= s[k], lons + 360.0, lons)
    return lons


def lons_from(lons, start):
    """Longitudes [degrees] as the same meridians in [start, start + 360): the longitudes of
    points (from a projection, in [-180, 180]) on the convention of data whose longitudes
    begin at start."""
    import numpy as np
    return start + (np.asarray(lons, dtype=np.float64) - start) % 360.0
