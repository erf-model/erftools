"""Reading the 2-D and 3-D HRRR fields of the region from GRIB2 files, with pygrib."""
import numpy as np

from .grid import crop_to_area

# key: (GRIB name, typeOfLevel, level) of the surface product's message; level None takes
# any.  Where the product has the field at several levels the level is chosen here.
FIELDS_2D = {
    "apcp":         ("Total Precipitation", "surface", None),
    "prate":        ("Precipitation rate", "surface", None),
    "sbcape":       ("Convective available potential energy", "surface", None),
    "mlcape":       ("Convective available potential energy", "pressureFromGroundLayer", 9000),
    "mucape":       ("Convective available potential energy", "pressureFromGroundLayer", 25500),
    "cin":          ("Convective inhibition", "pressureFromGroundLayer", 25500),
    "pwat":         ("Precipitable water", None, None),
    "ustm":         ("U-component storm motion", None, None),
    "vstm":         ("V-component storm motion", None, None),
    "st_hel":       ("Storm relative helicity", "heightAboveGroundLayer", 1000),
    "comp_rad_ref": ("Maximum/Composite radar reflectivity", None, None),
}

# key: GRIB name of the pressure-level product's message (typeOfLevel isobaricInhPa).
# omega is the pressure vertical velocity [Pa s-1], not w.
FIELDS_3D = {
    "temp":  "Temperature",
    "ght":   "Geopotential height",
    "uvel":  "U component of wind",
    "vvel":  "V component of wind",
    "omega": "Vertical velocity",
    "qv":    "Specific humidity",
    "qc":    "Cloud mixing ratio",
    "qr":    "Rain mixing ratio",
    "qs":    "Snow mixing ratio",
    "qg":    "Graupel (snow pellets)",
    "rh":    "Relative humidity",
}

R_D = 287.05  # gas constant of dry air [J kg-1 K-1]


def _matches(grb, name, type_of_level, level):
    return (grb.name == name
            and (type_of_level is None or grb.typeOfLevel == type_of_level)
            and (level is None or grb.level == level))


def read_2d(path, area, proj4):
    """The 2-D severe-weather fields of a surface-product file, cropped to the region.

    Returns a dict with
      fields, units, names : dicts keyed as FIELDS_2D (a field the file lacks is left out)
      x, y                 : projected coordinates [m] of the cropped grid
      valid_time           : the time the fields are valid at (the cycle plus the forecast hour)
    The precipitation rate is converted from kg m-2 s-1 to mm/hr.
    """
    import pygrib

    fields, units, names = {}, {}, {}
    lats = lons = None
    valid_times = []
    with pygrib.open(str(path)) as grbs:
        for grb in grbs:
            for key, (name, tol, lev) in FIELDS_2D.items():
                if key not in fields and _matches(grb, name, tol, lev):
                    fields[key] = grb.values
                    units[key] = grb.units
                    names[key] = grb.name
                    valid_times.append(grb.validDate)
                    if lats is None:
                        lats, lons = grb.latlons()
    if lats is None:
        raise ValueError(f"{path}: none of the 2-D fields was found")

    rows, cols, x, y = crop_to_area(lats, lons, area, proj4)
    fields = {k: np.asarray(v)[rows, cols] for k, v in fields.items()}
    if "prate" in fields:
        fields["prate"] = fields["prate"] * 3600.0
        units["prate"] = "mm/hr"
    # APCP's validDate is the start of its accumulation; the others are at the valid time
    return dict(fields=fields, units=units, names=names, x=x, y=y, valid_time=max(valid_times))


def read_3d(path, area, proj4):
    """The 3-D fields of a pressure-level file on the levels every field has, cropped to the
    region, with the air density and the reflectivity.

    Returns a dict with
      fields     : dict keyed as FIELDS_3D, each (ny, nx, nz), levels from the bottom up
      levels     : the pressure levels [hPa], decreasing
      rho        : air density [kg m-3] (dry air, from p and T)
      dbz        : reflectivity [dBZ], (ny, nx, nz)
      x, y       : projected coordinates [m] of the cropped grid; the heights are fields["ght"]
      valid_time : the analysis time
    """
    import pygrib
    from .reflectivity import reflectivity_dbz

    by_key = {key: {} for key in FIELDS_3D}
    lats = lons = None
    valid_time = None
    with pygrib.open(str(path)) as grbs:
        for grb in grbs:
            if grb.typeOfLevel != "isobaricInhPa":
                continue
            for key, name in FIELDS_3D.items():
                if grb.name == name:
                    by_key[key][grb.level] = grb.values
                    if lats is None:
                        lats, lons = grb.latlons()
                        valid_time = grb.validDate
    missing = [key for key, levs in by_key.items() if not levs]
    if missing:
        raise ValueError(f"{path}: no pressure-level {', '.join(missing)}")

    levels = sorted(set.intersection(*(set(levs) for levs in by_key.values())), reverse=True)
    rows, cols, x, y = crop_to_area(lats, lons, area, proj4)
    fields = {key: np.stack([np.asarray(levs[p])[rows, cols] for p in levels], axis=-1)
              for key, levs in by_key.items()}

    p_pa = 100.0 * np.asarray(levels, dtype=float)
    rho = p_pa[np.newaxis, np.newaxis, :] / (R_D * fields["temp"])
    dbz = reflectivity_dbz(rho, fields["temp"], fields["qr"], fields["qs"], fields["qg"])
    return dict(fields=fields, levels=np.asarray(levels), rho=rho, dbz=dbz, x=x, y=y,
                valid_time=valid_time)
