"""The case file the ERA5 and GFS commands read: the date, time and area to download, as
``key: value`` lines::

    year: 2020
    month: 08
    day: 26
    time: 00:00
    area: 50,-130,10,-50

area is latitude maximum, longitude minimum, latitude minimum, longitude maximum [degrees].
"""
from datetime import datetime


def read_case_file(filename):
    """The case file's year, month, day (ints), time ("HH:MM") and area (four floats), checked;
    raises ValueError naming the problem."""
    case = {}
    with open(filename) as f:
        for line in f:
            if ":" not in line or line.lstrip().startswith("#"):
                continue
            key, value = line.split(":", 1)
            case[key.strip().lower()] = value.strip()

    missing = [k for k in ("year", "month", "day", "time", "area") if k not in case]
    if missing:
        raise ValueError(f"{filename}: missing {', '.join(missing)}")
    try:
        for k in ("year", "month", "day"):
            case[k] = int(case[k])
        when = datetime.strptime(f"{case['year']}-{case['month']}-{case['day']} {case['time']}",
                                 "%Y-%m-%d %H:%M")
    except ValueError:
        raise ValueError(f"{filename}: year, month, day and time ({case['year']}, {case['month']}, "
                         f"{case['day']}, {case['time']}) are not a valid date and HH:MM time")
    case["time"] = when.strftime("%H:%M")

    try:
        area = [float(x) for x in case["area"].split(",")]
    except ValueError:
        area = []
    if len(area) != 4:
        raise ValueError(f"{filename}: area must be four numbers: "
                         "lat_max, lon_min, lat_min, lon_max")
    if area[0] <= area[2]:
        raise ValueError(f"{filename}: area's lat_max (1st) must be greater than its lat_min (3rd)")
    if area[3] <= area[1]:
        raise ValueError(f"{filename}: area's lon_max (4th) must be greater than its lon_min (2nd); "
                         "for an area across 180 degrees, give lon_max past 180 (170,200 for "
                         "170 E to 160 W)")
    case["area"] = area
    return case
