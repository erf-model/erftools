# ERA5 pre-processor for ERF simulations

**The easiest way to do all of this is to ask an AI coding agent with erftools' agent skill,
[erf-reanalysis-data](../../skills/erf-reanalysis-data/SKILL.md)** (see
[skills/README.md](../../skills/README.md) to install it). It chooses the source, checks that
the data exist, runs `era5_to_erf`, checks the files and writes the ERF inputs lines. The
steps below are what it does.

`era5_to_erf` writes the initial condition file, the lateral forcing files and the surface
flux files for an ERF simulation (hurricanes, for example) from ERA5 data.  It is installed
with erftools (`pip install erftools`; add `[grib]` for CDS and `[performance]` for MPI).

1. Choose where the ERA5 data come from:
   - NSF NCAR's copy of ERA5 (dataset ds633.0, https://doi.org/10.5065/BH6N-5N20), with no
     account: `--source ncar`.  It is read through NCAR's THREDDS server, or the public copy on
     AWS if that can't be reached.  It runs a few months behind CDS.
   - The Copernicus Climate Data Store, for recent dates: `--source cds`.  Follow the steps at
     https://cds.climate.copernicus.eu/how-to-api to create a free account and the
     `~/.cdsapirc` file.

   By default (`--source auto`) era5_to_erf uses CDS when `~/.cdsapirc` exists and NCAR
   otherwise.  The two give the same ERF files to about one part in a million; see
   [Precision](#precision-of-the-two-sources) below.

2. Give the year, month, day, time and the geographical area to download in a case file.
For example, for August 26, 2020 at 00:00 (24 hour format):
```
year: 2020
month: 08
day: 26
time: 00:00
area: 50,-130,10,-50
```
The area is latitude maximum, longitude minimum, latitude minimum, longitude maximum. For an
area across 180 degrees, give the longitude maximum past 180: `area: -10,160,-45,200`
is 160 E to 160 W.

3. Run it in the directory where the output should go:
```
era5_to_erf <case_file>
```
for the case's time alone, or
```
srun -n 32 era5_to_erf <case_file> --forecast-hours 72 --interval-hours 3
```
for every 3 hours over 72 hours, on 32 MPI ranks.  Files already downloaded (`era5_3d_*.grib` and
`era5_surf_*.grib` from CDS, `era5_3d_*.nc` and `era5_surf_*.nc` from NCAR) are not downloaded
again, so a run can be repeated or resumed.
`era5_to_erf --help` lists the options.

4. The VTK files to look at the data are in `Output/VTK/3D` (3-D data) and
`Output/VTK/Surface` (surface data), for VisIt or ParaView; `USMap_LambertProj.vtk` is the US
state borders on the same projection.

5. Copy these into the ERF run directory:
- `Output/ERA5Data_3D`: the binary files (`*.bin`) for the lateral forcing; the first one
  can be the initial condition file.
- `Output/ERA5Data_Surface`: the binary files (`*.bin`) for the surface fluxes.

The domain extents for the ERF run are in `Output/domain_extents.txt`.

Example case files for several hurricanes are in this directory (`input_for_*`).
`WriteICFromERA5Data.py`, which this used to be, still runs with its old arguments.

### Precision of the two sources

The two sources hold the same ERA5 values, stored at different precisions, so their numbers
agree only to the last bits:

- **CDS** sends GRIB, where each field is packed as integers (typically 16 bits) scaled to that
  field's range.  The step between representable values depends on the range, so the
  precision varies by field.  erftools decodes the values to double precision.
- **NCAR** stores ERA5 as single-precision (32-bit) floating point in netCDF, about 7
  significant digits.  erftools keeps that precision: the saved `era5_3d_*.nc` files are
  single precision, and `era5_surf_*.nc`, though saved in double precision, holds NCAR's
  single-precision values exactly.

Compared for one hour and area (2021-07-20 00 UTC, 35–39N, 124–120W):
- **identical:** the winds, vertical velocity, vorticity, cloud and rain water, SST, the
  surface fluxes and the land-sea mask;
- **within 9e-7 relative:** geopotential, temperature, specific and relative humidity,
  friction velocity and surface pressure (0.02 Pa).

The ERF files written from the two agree to within about 1e-6 relative.  ERF's custom binary
input files are themselves single precision, so the two sources are equally accurate for ERF.
Runs from different sources can still differ in their last digits, so compare a run only
with another from the same source when you need exact agreement.
`tests/preprocessing/test_era5_surface.py` and `test_era5_pressure.py` check this agreement;
run them with `ERFTOOLS_NETWORK_TESTS=1` and a CDS key.
