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
