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
- An area across 180° longitude is written with lon_max past 180: `area: -10,160,-45,200` is
  160 E to 160 W. (erftools older than erftools#104 gives a broken grid for such an area.)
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
  - `Output/VTK/3D`, `Output/VTK/Surface`: for ParaView or VisIt. These are the largest
    output, about 40 MB per time for a 20° × 25° area.
  - `USMap_LambertProj.vtk` (unless `--no-map`) and `Images/*.png` (profile plots), in the
    current directory.
  - The downloads, in the current directory: `era5_3d_*.nc` and `era5_surf_*.nc` from NCAR,
    or `era5_3d_*.grib` and `era5_surf_*.grib` from the CDS.
- **Running it again** skips files already downloaded, so an interrupted series can be
  resumed. The surface files are processed again, and against a CDS that can't be reached
  each run spends about 8 minutes retrying before it fails.
- **The surface data are done first.** A run that fails on the 3-D data leaves
  `Output/ERA5Data_Surface` filled and `Output/ERA5Data_3D` empty, with no
  `domain_extents.txt`.
- **Time:** about 80–110 s per time from NCAR on one rank when THREDDS is quiet, several
  minutes when it is busy. Most of it is reading 10 pressure-level fields. A failed read is
  retried, then read from NCAR's AWS copy. A series shares its times among the MPI ranks.

## `gfs_to_erf`

```bash
gfs_to_erf case_file                    # the analysis (forecast hour 0)
gfs_to_erf case_file --product final    # the final analysis (ds083.3), from 2015-07-08
gfs_to_erf case_file --forecast-hours 24   # the forecast every 3 h to 24 h (9 files)
gfs_to_erf case_file --forecast         # every 3 h to 120 h: always all 41 files, 12-20 GB
```

- **`--forecast-hours H`:** H is a multiple of 3, at most 120. Use it whenever the run is
  shorter than 120 h.
- **It writes:**
  - `Output/GFSData_3D/ERF_IC_YYYY_MM_DD_HH_MM_FFF.bin`, with `FFF` the forecast hour. With a
    forecast, this folder is the whole series and ERF's boundary folder.
  - `Output/GFS_*.vtk` and `Output/ERF_IC_*.vtk`, about 30 MB per time for a 20° × 25° area;
  - `Output/domain_extents.txt`;
  - `USMap_LambertProj.vtk` (unless `--no-map`) and `Images/*.png`, in the current directory.
- **The GRIB2 downloads** (`gfs.0p25.*.grib2`, 300–500 MB each, the whole globe) stay in the
  current directory. They can also be fed to WPS's ungrib with `Vtable.GFS` (route 2).

## HRRR

- **Route 2 (WPS):**
  1. In an ERF checkout, run the domain advisor:
     ```bash
     python3 Exec/Tools/erfdomainadvisor.py --lat 40.0 --lon -105.3 \
         --phenomenon downslope_windstorm --wind-from 270 --hours 6 \
         --start 2025-06-18_00 --outdir <case>/advisor
     ```
     - `--list` shows the phenomena.
     - It writes `namelist.wps`, a starting `inputs`, `report.txt` and `plan.json`.
     - Read its warnings: steep slopes, the terrain mismatch at the edges, and finer
       terrain data for fine nests.
     - Tell the user its cost estimate. A first run can drop the finest level
       (`--target-dx`).
     - It fetches terrain tiles over the network (`--dem none` skips this).
  2. Get the pressure-level files, `hrrr.tHHz.wrfprsf00.grib2`, one per hour, from
     `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.YYYYMMDD/conus/` (for example with
     `curl -O`), or with Herbie.
  3. Run WPS in the case directory:
     - set `geog_data_path` in `namelist.wps` to the WPS static data;
     - `geogrid.exe`;
     - `link_grib.csh <dir>/hrrr.t*z.wrfprsf00.grib2`;
     - `ln -sf <WPS>/ungrib/Variable_Tables/Vtable.raphrrr Vtable`;
     - `ungrib.exe`, then `metgrid.exe`.

     For GFS, the Vtable is `Vtable.GFS`.
  4. Check the inputs: `python3 Exec/Tools/check_erf_inputs.py inputs`. Before WPS has run,
     it reports the missing `met_em` files.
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
ls Output/ERA5Data_3D/*.bin | head -3; ls Output/ERA5Data_3D/*.bin | wc -l   # ERA5
ls Output/GFSData_3D/*.bin | head -3; ls Output/GFSData_3D/*.bin | wc -l     # GFS
cat Output/domain_extents.txt
```

A series over H hours every I hours has H/I + 1 files. The first file's time must be the
case's time. For route 2: `ls met_em.d01.*.nc` gives one file per hour, and
`ncdump -h met_em.d01.<first>.nc | grep -E "GRID_DIMENSION|DX|DY"` gives the grid.
