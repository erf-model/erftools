"""The case file, the times to process and the map projection of the region."""
from datetime import datetime, timedelta


def read_case_file(filename):
    """Read a case file of ``key: value`` lines, for example::

        year: 2025
        month: 06
        day: 18
        time: 00:00
        area: 40,-102,33,-93

    ``area`` is the region as latitude maximum, longitude minimum, latitude minimum,
    longitude maximum (degrees N and E).
    """
    data = {}
    with open(filename, "r") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.strip().split(":", 1)
            key = key.strip().lower()
            value = value.strip()
            if key == "area":
                data[key] = [float(x) for x in value.split(",")]
            elif key == "time":
                data[key] = value
            else:
                data[key] = int(value)
    for key in ("year", "month", "day", "time", "area"):
        if key not in data:
            raise ValueError(f"{filename}: no '{key}:' line")
    if len(data["area"]) != 4:
        raise ValueError(f"{filename}: area must be lat_max, lon_min, lat_min, lon_max")
    return data


def start_datetime(case):
    """The first HRRR cycle of a case, from its year, month, day and time (whole hours)."""
    hour, minute = (int(x) for x in case["time"].split(":")[:2])
    if minute != 0:
        raise ValueError("HRRR cycles are hourly: the case time must be on the hour")
    return datetime(case["year"], case["month"], case["day"], hour)


def cycle_times(start, hours=1, interval=1):
    """The HRRR cycles from start, every interval hours, for hours hours (start included,
    start + hours excluded): hours=48, interval=1 gives 48 cycles."""
    if hours < 1 or interval < 1:
        raise ValueError("hours and interval must be at least 1")
    return [start + timedelta(hours=h) for h in range(0, hours, interval)]


def lambert_conformal_proj4(area):
    """A Lambert conformal projection centered on the region, with standard parallels a sixth
    of the region's height inside its southern and northern edges, as a PROJ string."""
    lat_max, lon_min, lat_min, lon_max = area
    delta = lat_max - lat_min
    lon0 = 0.5 * (lon_min + lon_max)
    lat0 = 0.5 * (lat_min + lat_max)
    lat_1 = lat_min + delta / 6
    lat_2 = lat_max - delta / 6
    return (f"+proj=lcc +lat_1={lat_1:.6f} +lat_2={lat_2:.6f} "
            f"+lat_0={lat0:.6f} +lon_0={lon0:.6f} +datum=WGS84 +units=m +no_defs")


def proj4_parameters(proj4):
    """The numeric parameters of a PROJ string, as a dict (for example lat_0, lon_0)."""
    params = {}
    for token in proj4.split():
        if token.startswith("+") and "=" in token:
            key, value = token[1:].split("=", 1)
            try:
                params[key] = float(value)
            except ValueError:
                params[key] = value
    return params
