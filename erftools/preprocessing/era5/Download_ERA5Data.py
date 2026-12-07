import os
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

from erftools.utils.mpi import comm_world

def read_user_input(filename):
    data = {}
    with open(filename, 'r') as f:
        for line in f:
            if ':' in line:
                key, value = line.strip().split(':', 1)
                key = key.strip().lower()
                value = value.strip()
                if key == 'area':
                    data[key] = [float(x) for x in value.split(',')]
                elif key == 'time':
                    data[key] = value
                else:
                    data[key] = int(value)
    return data


def generate_timestamps(start_dt, hours=72, interval=3):
    timestamps = []
    for i in range(0, hours + 1, interval):
        dt = start_dt + timedelta(hours=i)
        timestamps.append(dt)
    return timestamps


def era5_grib_name(kind, dt):
    """The name erftools gives a downloaded ERA5 file: kind is "3d" (pressure levels) or
    "surf" (single levels), dt the time it holds."""
    return f"era5_{kind}_{dt.strftime('%Y%m%d_%H%M')}.grib"


def case_time(user_inputs):
    """The case's date and time, as a datetime (to the hour)."""
    return datetime(user_inputs["year"], user_inputs["month"], user_inputs["day"],
                    int(user_inputs["time"].split(":")[0]))


# How long the CDS client keeps trying when CDS can't be reached: cdsapi's defaults (500 tries,
# up to 120 s apart) make an outage, a DNS failure or a wrong URL look like a hang for hours.
# The bound is per request, and a download starts with two (a check of CDS's messages, then the
# request itself), so CDS that can't be reached at all is given up on after about 2 x 5 tries,
# 60 s apart: some 9 minutes.  Waiting in CDS's queue doesn't count as tries; sleep_max also
# caps the time between checks of a queued request.
CDS_RETRY_MAX = 5
CDS_SLEEP_MAX = 60


def cds_client():
    """A CDS client that gives up after CDS_RETRY_MAX tries of a request, CDS_SLEEP_MAX seconds
    apart, when CDS can't be reached (about 9 minutes when it can't be reached at all)."""
    import cdsapi
    return cdsapi.Client(retry_max=CDS_RETRY_MAX, sleep_max=CDS_SLEEP_MAX)


def download_one_timestep(cds_client, dataset, request, output_filename, idx):
    if os.path.exists(output_filename):
        print(f"[{idx}] Skipping existing: {output_filename}")
        return

    # Downloaded under a temporary name, so an interrupted download isn't taken for a
    # complete one next time
    print(f"[{idx}] Downloading {output_filename} ...")
    try:
        cds_client.retrieve(dataset, request, output_filename + ".part")
    except Exception as e:
        if os.path.exists(output_filename + ".part"):
            os.remove(output_filename + ".part")
        raise RuntimeError(
            f"the CDS download of {output_filename} failed: {e}.  Check that CDS is up "
            "(https://cds.climate.copernicus.eu) and the key in ~/.cdsapirc; dates more than a "
            "few months old can come from NSF NCAR's copy instead, with no account "
            "(era5_to_erf --source ncar)") from e
    os.replace(output_filename + ".part", output_filename)
    print(f"[{idx}] Done: {output_filename}")


def Download_ERA5_ForecastData(inputs_file, forecast_time, interval):
    user_inputs = read_user_input(inputs_file)

    dataset = "reanalysis-era5-pressure-levels"
    variables = [
        "geopotential",
        "relative_humidity",
        "specific_cloud_ice_water_content",
        "specific_cloud_liquid_water_content",
        "specific_humidity",
        "specific_rain_water_content",
        "specific_snow_water_content",
        "temperature",
        "u_component_of_wind",
        "v_component_of_wind",
        "vertical_velocity",
        "vorticity"
    ]

    pressure_levels = [
        "1", "2", "3", "5", "7", "10", "20", "30", "50", "70", "100", "125",
        "150", "175", "200", "225", "250", "300", "350", "400", "450", "500",
        "550", "600", "650", "700", "750", "775", "800", "825", "850", "875",
        "900", "925", "950", "975", "1000"
    ]

    area = user_inputs["area"]
    timestamps = generate_timestamps(case_time(user_inputs), forecast_time, interval)

     # MPI setup
    comm = comm_world()
    rank = comm.Get_rank()
    size = comm.Get_size()

    client = cds_client()
    filenames = []

    max_download_ranks = 4   # only allow 4 ranks to download
    active_ranks = min(size, max_download_ranks)

    for idx, dt in enumerate(timestamps):
        # Assign only among the active ranks
        if (idx % active_ranks) != rank:
            continue

        if rank >= active_ranks:
            # This rank is idle for downloading
            continue

        y, m, d, h = dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d"), dt.strftime("%H:%M")
        request = {
                "product_type": "reanalysis",
                "variable": variables,
                "pressure_level": pressure_levels,
                "year": y,
                "month": m,
                "day": d,
                "time": [h],
                "format": "grib",
                "area": area,
            }
        fname = era5_grib_name("3d", dt)
        filenames.append(fname)
        download_one_timestep(client, dataset, request, fname, idx)

    return filenames, area

def Download_ERA5_Data(inputs):

    # Load values from user input file
    user_inputs = read_user_input(inputs)

    # Define dataset and static request fields
    dataset = "reanalysis-era5-pressure-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": [
            "geopotential",
            "relative_humidity",
            "specific_cloud_ice_water_content",
            "specific_cloud_liquid_water_content",
            "specific_humidity",
            "specific_rain_water_content",
            "specific_snow_water_content",
            "temperature",
            "u_component_of_wind",
            "v_component_of_wind",
            "vertical_velocity",
            "vorticity"
        ],
        "pressure_level": [
            "1", "2", "3", "5", "7", "10",
            "20", "30", "50", "70", "100", "125",
            "150", "175", "200", "225", "250", "300",
            "350", "400", "450", "500", "550", "600",
            "650", "700", "750", "775", "800", "825",
            "850", "875", "900", "925", "950", "975", "1000"
        ],
        "data_format": "grib",
        "download_format": "unarchived"
    }

    # Merge user input into request
    request.update(user_inputs)

    print("User inputs:", user_inputs)
    area = user_inputs.get("area", None)
    assert area and len(area) == 4, "'area' must be a list of four values"
    assert area[0] > area[2], "Latitude order invalid: North (1st) must be greater than South (3rd)"
    assert area[3] > area[1], "Longitude order invalid: East (4th) must be greater than West (2nd)"



    # Download data, unless it's already here
    filename = era5_grib_name("3d", case_time(user_inputs))
    download_one_timestep(cds_client(), dataset, request, filename, 0)
    return filename, area


def era5_3d_name(dt, source):
    """The file erftools saves the pressure-level fields at dt in: GRIB from CDS, netCDF from
    NCAR."""
    name = era5_grib_name("3d", dt)
    return name[:-len(".grib")] + ".nc" if source == "ncar" else name


def fetch_ncar_3d(dt, area, idx=0):
    """Read the pressure-level fields at dt inside area from NCAR's copy and save them, unless
    the file is already here."""
    from erftools.preprocessing.era5.pressure_sources import read_pressure_ncar, save_pressure_fields
    fname = era5_3d_name(dt, "ncar")
    if os.path.exists(fname):
        print(f"[{idx}] Skipping existing: {fname}")
        return fname
    print(f"[{idx}] Reading {fname} from NCAR's ERA5 copy ...")
    save_pressure_fields(read_pressure_ncar(dt, area), fname)
    print(f"[{idx}] Done: {fname}")
    return fname


def Download_ERA5_Data_NCAR(inputs):
    """As Download_ERA5_Data, from NCAR's copy of ERA5."""
    user_inputs = read_user_input(inputs)
    area = user_inputs["area"]
    return fetch_ncar_3d(case_time(user_inputs), area), area


def Download_ERA5_ForecastData_NCAR(inputs_file, forecast_time, interval):
    """As Download_ERA5_ForecastData, from NCAR's copy of ERA5; the times are shared out among
    the ranks."""
    user_inputs = read_user_input(inputs_file)
    area = user_inputs["area"]
    comm = comm_world()
    rank, size = comm.Get_rank(), comm.Get_size()
    timestamps = generate_timestamps(case_time(user_inputs), forecast_time, interval)
    filenames = [fetch_ncar_3d(dt, area, idx)
                 for idx, dt in enumerate(timestamps) if idx % size == rank]
    return filenames, area
