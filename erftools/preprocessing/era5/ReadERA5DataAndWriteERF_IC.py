"""ERF's initial-state file from ERA5 pressure-level data (either source; see pressure_sources)."""
import numpy as np

from erftools.constants import CONST_GRAV as const_g
from erftools.preprocessing.era5.pressure_sources import PRESSURE_FIELDS, read_pressure_file
from erftools.preprocessing.erf_ic import dry_density, write_erf_ic

NZ_ERA5 = 37   # the pressure levels erftools downloads


def ReadERA5_3DData(file_path, lambert_conformal):
    """Write ERF's initial-state file and VTK files from a pressure-level file erftools
    downloaded: GRIB from CDS or netCDF from NCAR."""
    write_pressure_fields(read_pressure_file(file_path), lambert_conformal)


def era5_state(fields):
    """ERA5 pressure-level fields (the form of pressure_sources) in erf_ic's form: heights from
    the geopotential, mixing ratios from ERA5's specific contents, and the vertical velocity
    in m/s from ERA5's omega [Pa/s], w = -omega / (rho g) with rho the moist air density."""
    missing = [k for k in PRESSURE_FIELDS if np.ma.is_masked(fields[k])]
    if missing:
        raise ValueError(f"ERA5 pressure-level data with missing values: {', '.join(missing)}")
    levels = np.asarray(fields["levels"], dtype=np.float64)
    if levels.size != NZ_ERA5:
        raise ValueError(f"{levels.size} pressure levels; the ERA5 reader expects the "
                         f"{NZ_ERA5} pressure levels of the ERA5 download")
    f = {k: np.ma.getdata(fields[k]).astype(np.float64) for k in PRESSURE_FIELDS}
    p = levels[:, None, None]

    dry = 1.0 - f["q"] - f["clwc"] - f["crwc"]   # ERA5's contents are per kg of moist air
    qv = f["q"] / dry
    rho = dry_density(f["t"], qv, p) * (1.0 + qv)
    return {
        "time": fields["time"], "levels": levels, "lats": fields["lats"], "lons": fields["lons"],
        "height": f["z"] / const_g,
        "t": f["t"], "u": f["u"], "v": f["v"],
        "w": -f["w"] / (rho * const_g),
        "qv": qv, "qc": f["clwc"] / dry, "qr": f["crwc"] / dry,
        "rh": f["r"], "vo": f["vo"],
    }


def write_pressure_fields(fields, lambert_conformal):
    """Write ERF's initial-state file (Output/ERA5Data_3D) and VTK files from pressure-level
    fields in the form of pressure_sources."""
    state = era5_state(fields)
    date_time_str = state["time"].strftime("%Y_%m_%d_%H_%M")
    print(f"ERA5 at {state['time']:%Y-%m-%d %H:%M} UTC")
    write_erf_ic(state, lambert_conformal, date_time_str,
                 source_vtk=f"./Output/VTK/3D/ERA5Domain/ERA5_{date_time_str}.vtk",
                 output_binary=f"./Output/ERA5Data_3D/ERF_IC_{date_time_str}.bin",
                 vtk_dir="./Output/VTK/3D/ERFDomain/",
                 extents_file="Output/domain_extents.txt")
