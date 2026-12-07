# Read weather data from GFS and write the initial condition file for ERF

**The easiest way to do all of this is to ask an AI coding agent with erftools' agent skill,
[erf-reanalysis-data](../../skills/erf-reanalysis-data/SKILL.md)** (see
[skills/README.md](../../skills/README.md) to install it). It checks that the data exist, runs
`gfs_to_erf`, checks the files and writes the ERF inputs lines. The steps below are what it
does.

`gfs_to_erf` writes the initial condition file for an ERF simulation (hurricanes, for
example) from GFS data in NCAR's archive.  It is installed with erftools
(`pip install "erftools[grib]"`).

1. Give the year, month, day, time and the geographical area to download in a case file.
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

2. Run it in the directory where the output should go:
```
gfs_to_erf <case_file>
```
This uses the GFS analysis (the forecast's hour 0); `--product final` uses the final
analysis instead, and `--forecast` the forecast every 3 hours to 120 hours (41 files of about
300 MB each).  `--forecast-hours H` stops the forecast at H hours, a multiple of 3: for
example `gfs_to_erf <case_file> --forecast-hours 24` downloads 9 files.  Files already
downloaded are not downloaded again.  `gfs_to_erf --help` lists the options.

3. The initial condition file is written into `Output/GFSData_3D`
(`ERF_IC_<YYYY_MM_DD_HH_MM>_<forecast hour>.bin`); with `--forecast`, that folder holds the
whole series, one file every 3 hours, for the lateral forcing.  Copy `Output/GFSData_3D` into
the ERF run directory and set `erf.custom_binary.boundary_data_dir = GFSData_3D` and
`erf.custom_binary.data_interval_in_hrs = 3`; the first file is the initial condition file.
VTK files to look at the data (in VisIt or ParaView) are written into `Output`;
`USMap_LambertProj.vtk` is the US state borders on the same projection.  The domain extents
for the ERF run are in `Output/domain_extents.txt`.

   The files used to be written into `Output` itself; ERF's documentation has always named
`Output/GFSData_3D`.

## Examples

Example case files are in this directory (`input_for_*`):

1. Run `gfs_to_erf input_for_Laura`.
2. Look at the VTK files in `Output` in VisIt or ParaView.

`WriteICFromGFSData.py`, which this used to be, still runs with its old arguments.
