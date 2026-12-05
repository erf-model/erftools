# HRRR diagnostics

Maps, GIF animations and 3-D views of [HRRR](https://rapidrefresh.noaa.gov/hrrr/) forecasts
over a chosen region, for a range of hourly cycles.  This package only *looks at* HRRR data;
to make ERF input from HRRR (`wrfinput`, `wrfbdy`, a Noah-MP land state) see
`erftools.preprocessing` (`hrrr.py`, `hrrr_land.py`, `noahmp_input.py`).

It was moved here from ERF's `.Exec_dev/ASPIRE/Preprocessing/HRRR`.

## Install

The GRIB, map and download packages are in the `grib` extra, matplotlib in `dev`, and mpi4py
(optional, for running on several ranks) in `performance`:

```shell
pip install "erftools[grib,dev]"          # add ,performance for MPI
```

## Case file

```
year: 2025
month: 06
day: 18
time: 00:00
area: 40,-102,33,-93
```

An example, the Oklahoma-Kansas storm system of 18 June 2025, is
`notebooks/hrrr_diagnostics/input_for_OK_KS_MCS`.

`time` is the first HRRR cycle (on the hour, UTC).  `area` is the region as latitude maximum,
longitude minimum, latitude minimum, longitude maximum.  The maps use a Lambert conformal
projection centered on the region.

## Run

```shell
hrrr_diagnostics case_file --hours 48 --interval 1         # 2-D maps and GIFs, 48 cycles
hrrr_diagnostics case_file --3d --vtk                      # also 3-D fields and VTK, one cycle
mpirun -n 8 hrrr_diagnostics case_file --hours 48 --3d     # the cycles shared among 8 ranks
```

(`python -m erftools.hrrr_diagnostics` works too.)  `--hours` is the number of hours of
cycles from the start, the start included (default 1); `--interval` the hours between them.
`hrrr_diagnostics --help` lists the other options: where the GRIB2 files and the output go,
the archives to try (`--priority`, Herbie sources; default AWS, then Utah's Pando archive,
then Google), and `--full-files`.

Only the GRIB2 messages used are downloaded, with [Herbie](https://herbie.readthedocs.io):
about 8 MB a cycle for the 2-D fields and 200 MB for the 3-D ones, instead of the whole
140 MB and 400 MB files.  Files already downloaded are not fetched again.

## Output

`Output/maps/<field>/<field>_<valid time>.png`, and `Output/maps/gifs/<field>.gif` with one
frame per cycle.

**2-D fields** (surface product, forecast hour 1, so valid an hour after each cycle; hour 0
has no precipitation accumulation yet):

| key | field |
|---|---|
| `apcp` | total precipitation over the hour [kg m-2] |
| `prate` | precipitation rate [mm/hr] |
| `sbcape`, `mlcape`, `mucape` | surface-based, mixed-layer (90-0 mb) and most-unstable (255-0 mb) CAPE [J kg-1] |
| `cin` | convective inhibition of the most-unstable parcel (255-0 mb) [J kg-1] |
| `pwat` | precipitable water [kg m-2] |
| `ustm`, `vstm` | storm motion (0-6 km) [m s-1] |
| `st_hel` | storm-relative helicity, 0-1 km [m2 s-2] |
| `comp_rad_ref` | composite reflectivity, as HRRR computes it [dB] |

**3-D fields** (`--3d`; pressure-level analysis, forecast hour 0): temperature, geopotential
height, u, v, omega (the pressure vertical velocity [Pa s-1]), specific humidity, cloud, rain,
snow and graupel mixing ratios and relative humidity, on every pressure level all of them
have, from the bottom up.  The reflectivity is computed from rain, snow and graupel with the
formula of WRF's post-processing (`reflectivity_dbz`), and its column maximum is mapped
(`Output/maps/max_dbz`).  Levels below the ground hold HRRR's extrapolated values.

With `--vtk`, `Output/vtk/hrrr_3d_<valid time>.vtk` is a binary legacy VTK structured grid
of these fields at their geopotential heights, in the projection's x and y [m], and
`Output/vtk/us_state_borders.vtk` the state borders in the same coordinates, to overlay in
VisIt or ParaView.

## Changes from the ASPIRE scripts

- Downloads use Herbie and fetch only the messages used, from any of several archives.
- The 3-D fields are cropped to the area on HRRR's Lambert conformal grid, as the 2-D ones
  were; the old 3-D reader treated the grid as a regular lat/lon grid.  The 3-D output
  (VTK, the reflectivity map), all commented out before, is written.
- The 2-D field at several levels is chosen explicitly: the CIN of the 255-0 mb layer and the
  0-1 km helicity, the ones the old reader kept because they came last in the file.
- Maps are labeled with the valid time, not the cycle time.
- The vertical velocity is labeled `omega`: HRRR's is in Pa s-1.
- MPI is optional; without mpi4py, or on one rank, everything runs serially.

## Tests

`python tests/hrrr_diagnostics/test_hrrr_diagnostics.py`.  The test of a real file runs when
`ERFTOOLS_HRRR_SFC_GRIB` names an HRRR `wrfsfcf01` file (whole, or the subset downloaded here).
