# erftools commands

Install: `pip install "erftools[grib]"`. Add `performance` for MPI (`mpi4py`) and `dev` for
matplotlib. Each command takes `--help`.

## The case file

`era5_to_erf` and `gfs_to_erf` both read a case file of `key: value` lines:

```
year: 2020
month: 08
day: 26
time: 00:00
area: 50,-130,10,-50
```

- `time` is UTC, `HH:MM`, on the hour. For GFS it must be a cycle: 00, 06, 12 or 18.
- `area` is `lat_max, lon_min, lat_min, lon_max` in degrees, longitudes east positive. It is
  the area downloaded. The ERF domain is the largest box of the Lambert conformal projection
  that fits inside it, about 150 km in from its edges, and is written to
  `Output/domain_extents.txt`. Make the area larger than the domain wanted.
- The area must not reach or cross 180° longitude: the readers put longitudes in
  [-180, 180), so such a grid comes out broken (erftools#98). Use route 2 there.
- Example case files: `notebooks/era5/input_for_*` and `notebooks/gfs/input_for_*` in erftools
  (Hurricanes Laura, Henri, Ida, Idalia, Fiona).

## `era5_to_erf`

```bash
era5_to_erf case_file                                   # the case's time only
era5_to_erf case_file --forecast-hours 72 --interval-hours 3   # a series: 0, 3, ..., 72 h
srun -n 32 era5_to_erf case_file --forecast-hours 72 --interval-hours 3   # on 32 ranks
```

- **Options:**
  - `--source ncar | cds | auto` (default `auto`: CDS if `~/.cdsapirc` exists, else NCAR);
  - `--no-map`: skips the US map VTK file.
- **It writes:**
  - `Output/ERA5Data_3D/ERF_IC_YYYY_MM_DD_HH_MM.bin`: one per time. These are the initial
    state and the lateral-forcing files.
  - `Output/ERA5Data_Surface/*.bin`: surface files (SST, land-sea mask, fluxes), one per time.
  - `Output/domain_extents.txt`: the `geometry.prob_lo` and `prob_hi` lines.
  - `Output/VTK/3D`, `Output/VTK/Surface`: for ParaView or VisIt.
  - The downloads, in the current directory: `era5_3d_*.nc` and `era5_surf_*.nc` from NCAR,
    or `era5_3d_*.grib` and `era5_surf_*.grib` from the CDS.
- **Running it again** skips files already downloaded, so an interrupted series can be
  resumed.
- **Time:** about 80 s per time from NCAR for a 40° × 80° area on one rank. Most of it is
  reading 10 pressure-level fields through THREDDS. A series shares its times among the MPI
  ranks.

## `gfs_to_erf`

```bash
gfs_to_erf case_file                    # the analysis (forecast hour 0)
gfs_to_erf case_file --product final    # the final analysis (ds083.3), from 2015-07-08
gfs_to_erf case_file --forecast         # the forecast every 3 h to 120 h (41 files)
```

- **It writes:**
  - `Output/GFSData_3D/ERF_IC_YYYY_MM_DD_HH_MM_FFF.bin`, with `FFF` the forecast hour (with
    `--forecast`, the whole series: this is ERF's boundary folder);
  - `Output/GFS_*.vtk`;
  - `Output/domain_extents.txt`.
- **The GRIB2 downloads** (`gfs.0p25.*.grib2`, about 280 MB each) stay in the current
  directory. They can also be fed to WPS's ungrib with `Vtable.GFS` (route 2).

## HRRR

- **Route 2 (WPS):**
  1. Get the pressure-level files, `hrrr.tHHz.wrfprsf00.grib2`, one per hour, from
     `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.YYYYMMDD/conus/` (for example with
     `curl -O`), or with Herbie.
  2. Run ERF's `Exec/Tools/erfdomainadvisor.py` for the `namelist.wps`.
  3. Run WPS with `Vtable.raphrrr`.
- **Route 4 (no WPS, not yet verified):** in Python:
  ```python
  from erftools.preprocessing import NativeHRRR
  hrrr = NativeHRRR("2025-06-18 00:00")   # downloads the native-level file through Herbie
  ```
  then `to_wrfinput()` and `to_wrfbdy(bdy_width)`. Follow
  `notebooks/generate_inputs_from_hrrr.ipynb`, which also covers the static fields and the
  Noah-MP land state.
- **`hrrr_diagnostics`** only makes maps and VTK files of HRRR. It doesn't write ERF input.

## Checking a series

```bash
ls ERA5Data_3D/*.bin | head -3 && ls ERA5Data_3D/*.bin | wc -l
cat Output/domain_extents.txt
```

A series over H hours every I hours has H/I + 1 files. The first file's time must be the
case's time.
