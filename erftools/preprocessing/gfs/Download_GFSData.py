# --- Read user values from file ---
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import sys
import os
from tqdm import tqdm
import threading

def read_user_input(filename):
    inputs = {}
    with open(filename, 'r') as f:
        for line in f:
            if ':' not in line:
                continue
            key, value = line.strip().split(':', 1)
            key = key.strip()
            value = value.strip()
            if key == "area":
                inputs[key] = [float(x) for x in value.split(',')]
            else:
                inputs[key] = [value]
    return inputs

from datetime import datetime, timedelta

# NCAR's GFS archives (RDA ds084.1, the 0.25 degree forecasts, and ds083.3, the final
# analyses), through the OSDF director.  (data-osdf.rda.ucar.edu, used before, has served an
# expired certificate since October 2025.)
RDA_URL = "https://osdf-director.osg-htc.org/ncar/rda"


def _cycle(data):
    year = data['year'][0]
    month = data['month'][0].zfill(2)
    day = data['day'][0].zfill(2)
    hour = data['time'][0].split(':')[0].zfill(2)
    return year, month, day, hour


def _download(url, filename):
    """Download url to filename, unless filename is already there.  The data go to
    filename.part first, so an interrupted download is not mistaken for a file; a failure
    raises, naming the URL."""
    if os.path.isfile(filename) and os.path.getsize(filename) > 0:
        print("Already downloaded:", filename)
        return
    part = filename + ".part"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req) as response, open(part, 'wb') as out_file:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out_file.write(chunk)
    except Exception as e:
        raise RuntimeError(f"Download of {url} failed: {e}") from e
    os.replace(part, filename)
    print("Download complete:", filename)


# The forecast series: every FORECAST_STEP hours, to at most MAX_FORECAST_HOURS
FORECAST_STEP = 3
MAX_FORECAST_HOURS = 120


def check_forecast_hours(forecast_hours):
    """forecast_hours as an int, or ValueError unless it is a multiple of FORECAST_STEP from
    FORECAST_STEP to MAX_FORECAST_HOURS."""
    h = int(forecast_hours)
    if h != forecast_hours or h % FORECAST_STEP or not FORECAST_STEP <= h <= MAX_FORECAST_HOURS:
        raise ValueError(f"GFS forecast hours must be a multiple of {FORECAST_STEP} from "
                         f"{FORECAST_STEP} to {MAX_FORECAST_HOURS}, not {forecast_hours}")
    return h


def generate_urls_for_24_hours(data, forecast_hours=MAX_FORECAST_HOURS):
    """The URLs and file names of the forecasts every 3 hours, from 0 to forecast_hours
    (120 by default)."""
    forecast_hours = check_forecast_hours(forecast_hours)
    year, month, day, hour = _cycle(data)
    yyyymmddhh = f"{year}{month}{day}{hour}"
    yyyymmdd = f"{year}{month}{day}"

    urls = []
    filenames = []
    for fhour in range(0, forecast_hours + 1, FORECAST_STEP):
        filename = f"gfs.0p25.{yyyymmddhh}.f{fhour:03d}.grib2"
        urls.append(f"{RDA_URL}/d084001/{year}/{yyyymmdd}/{filename}")
        filenames.append(filename)
    return urls, filenames


def construct_url_filename(data, product="forecast"):
    """The URL and file name of the cycle's data: the forecast's hour 0 ("forecast", the
    default) or the final analysis ("final")."""
    year, month, day, hour = _cycle(data)
    yyyymmddhh = f"{year}{month}{day}{hour}"
    if product == "forecast":
        filename = f"gfs.0p25.{yyyymmddhh}.f000.grib2"
        url = f"{RDA_URL}/d084001/{year}/{year}{month}{day}/{filename}"
    elif product == "final":
        filename = f"gdas1.fnl0p25.{yyyymmddhh}.f00.grib2"
        url = f"{RDA_URL}/d083003/{year}/{year}{month}/{filename}"
    else:
        raise ValueError(f"GFS product '{product}': use 'forecast' or 'final'")
    print("URL is ", url)
    return url, filename


def Download_GFS_Data(inputs, product="forecast"):
    """Download the GFS data of the cycle in the input file (see construct_url_filename for
    product).  Returns the file name and the area."""
    data = read_user_input(inputs)
    lat_max, lon_min, lat_min, lon_max = data.get('area')

    url, filename = construct_url_filename(data, product)
    print("Download URL:", url)
    print("Filename:", filename)
    _download(url, filename)

    area = [lat_max, lon_min, lat_min, lon_max]
    return filename, area

def reporthook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    percent = min(downloaded * 100 / total_size, 100)
    sys.stdout.write(f"\r  Downloaded: {percent:.1f}%")
    sys.stdout.flush()
    if downloaded >= total_size:
        print()  # Newline at end

def download_one_with_progress(url, filename, position):
    def hook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pbar.total = total_size
            pbar.update(downloaded - pbar.n)

    if os.path.isfile(filename) and os.path.getsize(filename) > 0:
        return
    pbar = tqdm(total=0, unit='B', unit_scale=True, position=position, desc=os.path.basename(filename))
    try:
        urllib.request.urlretrieve(url, filename + ".part", hook)
        os.replace(filename + ".part", filename)
    except Exception as e:
        print(f"Failed to download {url}: {e}")
    pbar.close()


def Download_GFS_ForecastData(inputs, forecast_hours=MAX_FORECAST_HOURS):
    """Download the forecast of the cycle in the input file, every 3 hours from 0 to
    forecast_hours.  Returns the file names and the area."""
    data = read_user_input(inputs)
    lat_max, lon_min, lat_min, lon_max = data.get('area')

    urls, filenames = generate_urls_for_24_hours(data, forecast_hours)

    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, (url, fname) in enumerate(zip(urls, filenames)):
            executor.submit(download_one_with_progress, url, fname, i)

    missing = [f for f in filenames if not os.path.isfile(f)]
    if missing:
        raise RuntimeError(f"{len(missing)} GFS file(s) could not be downloaded: {', '.join(missing)}")

    area = [lat_max, lon_min, lat_min, lon_max]
    return filenames, area


