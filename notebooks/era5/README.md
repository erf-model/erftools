# ERA5 pre-processor for ERF simulations

`era5_to_erf` writes the initial condition file, the lateral forcing files and the surface
flux files for an ERF simulation (hurricanes, for example) from ERA5 data.  It is installed
with erftools (`pip install "erftools[grib]"`; add `performance` for MPI).

1. Follow the steps at https://cds.climate.copernicus.eu/how-to-api to create a free account
   and the `~/.cdsapirc` file, to download ERA5 data.  The surface data can also come from
   NSF NCAR's public copy of ERA5 on AWS (dataset ds633.0, https://doi.org/10.5065/BH6N-5N20),
   with no account: `--source ncar`.  It runs a few months behind CDS, so recent dates need
   CDS.  By default (`--source auto`) era5_to_erf uses CDS when `~/.cdsapirc` exists and NCAR
   otherwise.  The pressure-level data still come from CDS only (erftools#84).

2. Give the year, month, day, time and the geographical area to download in a case file.
For example, for August 26, 2020 at 00:00 (24 hour format):
```
year: 2020
month: 08
day: 26
time: 00:00
area: 50,-130,10,-50
```
The area is latitude maximum, longitude minimum, latitude minimum, longitude maximum.

3. Run it in the directory where the output should go:
```
era5_to_erf <case_file>
```
for the case's time alone, or
```
srun -n 32 era5_to_erf <case_file> --forecast-hours 72 --interval-hours 3
```
for every 3 hours over 72 hours, on 32 MPI ranks.  Files already downloaded (`era5_3d_*.grib`,
`era5_surf_*.grib`, or `era5_surf_*.nc` from NCAR) are not downloaded again, so a run can be repeated or resumed.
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
