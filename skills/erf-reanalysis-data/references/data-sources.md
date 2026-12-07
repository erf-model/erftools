# Data sources

The archives the erftools commands read, and what each gives an ERF run. The coverage dates
were checked against the archives on 2026-12-07; `scripts/check_data_availability.py` checks
a given date now.

| | ERA5 | GFS | HRRR |
|---|---|---|---|
| Made by | ECMWF (reanalysis) | NOAA NCEP (operational analysis and forecast) | NOAA (operational analysis and forecast) |
| Area | global | global | continental US |
| Grid | 0.25° lat-lon | 0.25° lat-lon | 3 km Lambert conformal |
| Levels erftools reads | 37 pressure levels, 1–1000 hPa | 31 pressure levels, 1–1000 hPa (wind and RH) | 50 native levels (route 4); WPS reads the pressure-level files |
| Times | hourly | analyses every 6 h; forecasts every 3 h to 120 h | hourly analyses and short forecasts |
| From | 1940 | 2015-01-15 (forecast, ds084.1); 2015-07-08 (final analysis, ds083.3) | 2014-07-30 18 UTC |
| Up to | about 5 days ago (CDS); about 2–3 months ago (NCAR) | a few days ago | the current hour |
| Account | CDS: free, with an API key in `~/.cdsapirc`; NCAR: none | none | none |
| Size of one time | about 5 MB from NCAR for a 20° × 25° area, 30 MB for 40° × 80° (only the area is read) | 300–500 MB (whole globe, one GRIB2 file; 2020: about 300 MB, late 2026: about 500 MB) | 355–415 MB (`wrfprsf`) or about 545 MB (`wrfnatf`) |
| erftools command | `era5_to_erf` | `gfs_to_erf` | `NativeHRRR` (Python); `hrrr_diagnostics` only plots |

## ERA5

- **Two copies, the same data.**
  - **NSF NCAR's copy** (RDA dataset ds633.0, doi:10.5065/BH6N-5N20) needs no account.
    erftools reads it through NCAR's THREDDS server, which sends only the requested area, or
    from the public copy on AWS (`nsf-ncar-era5`) if THREDDS can't be reached. It runs about
    2–3 months behind; on 2026-12-07 it went to 2026-09-30.
  - **The Copernicus Climate Data Store** (CDS) has ERA5 up to about 5 days ago. The most
    recent months are the preliminary ERA5T, which can still be revised. It needs a free
    account, acceptance of the ERA5 license once on the CDS website, and the key in
    `~/.cdsapirc` (https://cds.climate.copernicus.eu/how-to-api). Requests wait in the CDS
    queue, from seconds to hours.
- **Choosing between them:** `era5_to_erf --source auto` (the default) uses the CDS when
  `~/.cdsapirc` exists and NCAR otherwise. Prefer `--source ncar` for dates older than about
  3 months: it needs no account and has no queue.
- **Precision:** the CDS sends GRIB packed to 16 bits per field, NCAR stores 32-bit floats.
  The ERF files written from the two agree to about 1e-6 relative.
- **Surface data:** `era5_to_erf` also writes surface files (SST, land-sea mask, fluxes),
  which ERF can use for the SST of the surface layer.
- **Citation:** Hersbach, H. et al. (2020), The ERA5 global reanalysis, Q. J. R. Meteorol.
  Soc. 146, 1999–2049, doi:10.1002/qj.3803.

## GFS

- erftools downloads the 0.25° GRIB2 files from NCAR's RDA, through the OSDF:
  - `d084001`, the forecasts: `gfs.0p25.YYYYMMDDHH.fFFF.grib2`. The default is hour 0, the
    analysis; `gfs_to_erf --forecast` gets every 3 hours to 120 hours.
  - `d083003`, the final analyses (`--product final`): `gdas1.fnl0p25.YYYYMMDDHH.f00.grib2`.
    These are made later, with more observations.
- Cycles are at 00, 06, 12 and 18 UTC. A start time between cycles has no analysis.
- The pressure-level files have relative humidity, not specific humidity. erftools computes
  the water vapor from RH and T on each level. Vertical velocity (from 100 hPa down) and cloud
  and rain water (from 50 hPa down) are zero above those levels.
- No surface files: `gfs_to_erf` writes the initial state only (one file per time).
- **For lateral forcing from GFS,** run `gfs_to_erf --forecast-hours H`. Each file is named
  with the cycle time and the forecast hour (`ERF_IC_2020_08_26_00_00_024.bin`), 3 hours
  apart, so `erf.custom_binary.data_interval_in_hrs = 3`. `--forecast` alone takes all 120
  hours.

## HRRR

- NOAA's archive on AWS: `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.YYYYMMDD/conus/`
  - `hrrr.tHHz.wrfprsfFF.grib2`: pressure levels. This is what WPS reads, with
    `Vtable.raphrrr`.
  - `hrrr.tHHz.wrfnatfFF.grib2`: native levels. This is what erftools' `NativeHRRR` reads.
  - erftools and `hrrr_diagnostics` download through Herbie (`herbie-data`), which also knows
    the Google and Azure copies.
- Only the continental US. A domain needs a margin from the HRRR edge, which ERF's
  `Exec/Tools/erfdomainadvisor.py` checks (`--hrrr-buffer`).
- The best route for HRRR is WPS → `met_em` → `erf.init_type = Metgrid` (route 2). Route 4,
  `NativeHRRR.to_wrfinput` and `to_wrfbdy`, is not yet verified against it (ERF issue #5511).

## Choosing

- **Hurricane or ocean case, past dates:** ERA5 from NCAR, route 3. Use the CDS only if the
  dates are within the last 3 months. If the CDS can't be reached, GFS is the alternative for
  recent dates.
- **Hurricane case, a forecast from a recent cycle:** GFS, route 3 with `--forecast`.
- **Terrain or land, continental US, after mid-2014, at a few km or finer:** HRRR through WPS,
  route 2.
- **Terrain or land, outside the US:** GFS or ERA5 through WPS, route 2.
- **The user has a WRF case:** route 1, no download. Lateral forcing from ERA5 can replace
  `wrfbdy`; see `inputs-lines.md`.
