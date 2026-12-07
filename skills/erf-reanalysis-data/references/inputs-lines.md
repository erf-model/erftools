# The inputs lines that connect ERF to the data

For each route, these are the lines of the ERF inputs file that name the data files and say
how ERF uses them. Fill them in from what was written: the file names, the interval between
files, and the extents. Mark what you could not fill as `USER:`. The rest of the inputs file
(mesh, time step, physics, output) is the user's. Have them start from one of these:

- route 1 or 4: the minimal inputs file in ERF's docs, "Running a WRF case in ERF"
  (`Docs/sphinx_doc/Initialization.rst`);
- route 2: `Exec/RegTests/MetGrid/inputs_metgrid_slm`, or the inputs file that
  `Exec/Tools/erfdomainadvisor.py` writes for an HRRR case;
- route 3: `Exec/CanonicalTests/Hurricanes/InputFiles/Katrina/inputs_Katrina_ERA5_CustomBinary`.

ERF's checker, `python3 Exec/Tools/check_erf_inputs.py inputs` (in an ERF checkout), checks
the whole file before a run.

The ERF docs behind these lines:
- "Ways to start a run" in `Docs/sphinx_doc/Initialization.rst`, with the CustomBinary route's
  steps, a minimal inputs file, how ERF times the files, and the forcing options;
- "Hurricanes" in `Docs/sphinx_doc/Hurricanes.rst`.

## Route 3: ERA5 through erftools (`CustomBinary`)

After `era5_to_erf case_file --forecast-hours H --interval-hours I`, copy
`Output/ERA5Data_3D` and `Output/ERA5Data_Surface` into the run directory. Then:

```
erf.init_type = CustomBinary
erf.custom_binary.init_file = "ERA5Data_3D/ERF_IC_2020_08_26_00_00.bin"   # the first file

stop_time = 259200    # USER: seconds from the start; at most the last file's (H x 3600)
# start_datetime = "2020-08-26 00:00:00"   # optional: the files don't record the date;
#                                            this gives it to ERF (radiation uses it)

# from Output/domain_extents.txt
geometry.prob_lo = -3001639.0 -1680796.0 0.0
geometry.prob_hi =  3001639.0  2056662.0 25000.0

geometry.is_periodic = 0 0 0
xlo.type = "Outflow"
xhi.type = "Outflow"
ylo.type = "Outflow"
yhi.type = "Outflow"
zlo.type = "surface_layer"
zhi.type = "SlipWall"

# lateral forcing toward the data
erf.custom_binary.lateral_forcing      = true
erf.custom_binary.boundary_data_dir    = "ERA5Data_3D"
erf.custom_binary.data_interval_in_hrs = 3.0      # era5_to_erf's --interval-hours
erf.custom_binary.lateral_sponge_strength = 0.3   # USER: starting values from ERF's docs
erf.custom_binary.lateral_sponge_length   = 144000
erf.custom_binary.zhi_sponge_damping  = true
erf.custom_binary.zhi_sponge_strength = 0.3
erf.custom_binary.zhi_sponge_length   = 5000.0

# SST and land-sea mask from the ERA5 surface files
erf.custom_binary.surface_forcing  = true
erf.custom_binary.surface_data_dir = "ERA5Data_Surface"
```

Notes:
- **The vertical extent:** `prob_hi`'s z of 25000 m is what erftools writes. The domain must
  stay below the data's top level and at least 4 cells inside the data in x and y. The
  extents erftools writes are already about 150 km inside the data.
- **How ERF times the files:** it takes the `.bin` files in each folder in alphabetical order
  as consecutive times, `data_interval_in_hrs` apart, starting at the initial state. It stops
  if the times in the names don't match. So:
  - the folders must hold only this case's files;
  - none may be missing;
  - `data_interval_in_hrs` must equal `--interval-hours`.
- **The initial-state file** can stay in the boundary folder, as above, or be copied into the
  run directory, as in the Katrina example (`init_file = "ERF_IC_2005_08_27_00_00.bin"`).
  Either way, it must be at the time of the folder's first file. ERF checks this.
- **A single time** (no `--forecast-hours`) gives no forcing. Leave out the
  `lateral_forcing`, `zhi_sponge` and `surface_forcing` lines and the folders. ERF
  interpolates the forcing between two files, so one file can't cover a run; it stops with
  "Not enough .bin files". For a time-varying SST, download a series.
- **A hurricane** also needs:
  - the Coriolis lines: `erf.use_coriolis = true` and `erf.coriolis_3d = true`
    (`erf.variable_coriolis` is already true for `CustomBinary`);
  - optionally the tracker, `erf.hurricane_tracker.output = true` with
    `erf.hurricane_tracker.eye_latitude` and `eye_longitude`, the storm's position at the
    start. Take it from NHC's best track (HURDAT2) or IBTrACS; don't guess it.

  See "Hurricanes" (`Docs/sphinx_doc/Hurricanes.rst`).

## Route 3: GFS through erftools (`CustomBinary`)

`gfs_to_erf case_file --forecast-hours H` writes the 3-hourly series to H hours into
`Output/GFSData_3D` (`ERF_IC_<YYYY_MM_DD_HH_MM>_<FFF>.bin`, FFF the forecast hour). Copy
that folder into the run directory. Then:

```
erf.init_type = CustomBinary
erf.custom_binary.init_file = "GFSData_3D/ERF_IC_2020_08_26_00_00_000.bin"   # forecast hour 0

stop_time = 86400     # USER: seconds; at most the last forecast hour x 3600 (H = 24 here)
# start_datetime = "2020-08-26 00:00:00"   # optional: gives ERF the date (radiation uses it)

# from Output/domain_extents.txt
geometry.prob_lo = -1014929.0 -915131.0 0.0
geometry.prob_hi =  1014929.0  956703.0 25000.0

geometry.is_periodic = 0 0 0
xlo.type = "Outflow"
xhi.type = "Outflow"
ylo.type = "Outflow"
yhi.type = "Outflow"
zlo.type = "surface_layer"
zhi.type = "SlipWall"

# lateral forcing toward the GFS forecast
erf.custom_binary.lateral_forcing      = true
erf.custom_binary.boundary_data_dir    = "GFSData_3D"
erf.custom_binary.data_interval_in_hrs = 3.0      # the GFS series is 3-hourly
erf.custom_binary.lateral_sponge_strength = 0.3   # USER: starting values from ERF's docs
erf.custom_binary.lateral_sponge_length   = 144000
erf.custom_binary.zhi_sponge_damping  = true
erf.custom_binary.zhi_sponge_strength = 0.3
erf.custom_binary.zhi_sponge_length   = 5000.0
```

Notes:
- **No surface lines:** GFS gives no surface files. For SST forcing from the data, use an
  ERA5 series (`era5_to_erf`), which writes them.
- **The analysis alone** (`gfs_to_erf case_file`, one file, `_000`): leave out the forcing
  lines.
- **A hurricane:** add the lines of the ERA5 route's notes.
- **Older erftools:** before erftools#97, `gfs_to_erf` wrote the files into `Output/`
  itself; with such a version, move them into `GFSData_3D/` first.

## Route 2: WPS `met_em` files (`Metgrid`)

For an HRRR case, prefer the inputs file that `Exec/Tools/erfdomainadvisor.py` writes. It
has these lines for its domain and nests, in its own form (`prob_lo`/`prob_hi`,
`amr.max_level`, `erf.nc_init_file_1`, ...). Check it against the lines below rather than
replacing it. Otherwise:

```
erf.init_type      = Metgrid
erf.nc_init_file_0 = "met_em.d01.2026-05-13_00:00:00.nc" "met_em.d01.2026-05-13_03:00:00.nc"
erf.real_width     = 5            # the lateral boundary data come from the met_em files
erf.terrain_type   = StaticFittedMesh

# must match the met_em grid
amr.n_cell           = 100 100 79           # x, y: WEST-EAST and SOUTH-NORTH_GRID_DIMENSION - 1; z: USER
geometry.prob_extent = 2500000.0 2500000.0 10000.0   # x, y: DX and DY times those; z: USER (the top)

geometry.is_periodic = 0 0 0
xlo.type = "Outflow"
xhi.type = "Outflow"
ylo.type = "Outflow"
yhi.type = "Outflow"
zlo.type = "surface_layer"
zhi.type = "SlipWall"
```

Notes:
- **The `met_em` files:** list every one, in time order. The first is the initial state, and
  all of them give the lateral boundary data, so at least two are needed. ERF takes the start
  time from the first.
- **The grid:** read the grid size and DX/DY from the first file's global attributes,
  for example `ncdump -h met_em.d01.*.nc | grep -E "GRID_DIMENSION|DX|DY"`.
- **Nests:** set `erf.nc_init_file_1` to the first `met_em.d02` file, and so on, with
  `amr.max_level` and the refinement ratios to match the WPS nests.
- **`erf.use_real_bcs`** is true by default for `Metgrid`, so it isn't needed.
- **`geometry.prob_extent`** or `geometry.prob_lo` and `prob_hi` both work; the extent counts
  from `prob_lo`, zero by default.
- **The land model:** with `erf.land_surface_model = SLM`, SLM starts from the first file.
  Noah-MP cannot start from `met_em` files yet (ERF issue #5514).
- **An HRRR case:** `erfdomainadvisor.py --lat .. --lon .. --phenomenon .. --start
  YYYY-MM-DD_HH` writes these lines, the `namelist.wps` and a starting inputs file.

## Route 1 or 4: `wrfinput` and `wrfbdy` (`WRFInput`)

```
erf.init_type      = WRFInput
erf.nc_init_file_0 = "wrfinput_d01"
erf.nc_bdy_file    = "wrfbdy_d01"
erf.real_width     = 5            # WRF's spec_bdy_width; at most the width in wrfbdy
erf.terrain_type   = StaticFittedMesh
zlo.type           = surface_layer
zhi.type           = SlipWall
```

Notes:
- **The grid comes from the file:** `amr.n_cell` and `geometry.prob_hi` can be left out.
  The start time is the file's `SIMULATION_START_DATE`, and `stop_time` counts from it.
- **For route 4,** `to_wrfbdy(bdy_width)` sets the width written. Set `erf.real_width` to at
  most that.
- **SST over time:** `erf.nc_low_file = "wrflowinp_d01"`.
- **Noah-MP:** leave `ERF_SETUP_FILE_01` out of `namelist.erf`, and ERF gives Noah-MP this
  same file.

## A `wrfinput` start forced by ERA5

This replaces `wrfbdy`. The terrain and land come from `wrfinput`, and the lateral and
surface forcing come from `era5_to_erf`'s files:

```
erf.init_type      = WRFInput
erf.nc_init_file_0 = "wrfinput_d01"
erf.use_real_bcs   = false        # no wrfbdy
erf.custom_binary.lateral_forcing      = true
erf.custom_binary.boundary_data_dir    = "ERA5Data_3D"
erf.custom_binary.data_interval_in_hrs = 3.0
erf.custom_binary.surface_forcing      = true
erf.custom_binary.surface_data_dir     = "ERA5Data_Surface"
erf.custom_binary.mask_check           = abort   # or warn / off: the ERA5 vs wrfinput land mask
```

Notes:
- **The case file's time and area:** the time must be `wrfinput`'s start time, and the
  area must cover the `wrfinput` domain.
- **Below the lowest data level** over terrain, the data take that level's values.
