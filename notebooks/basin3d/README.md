# BASIN-3D data to a basic ERF run over the basin

<!-- links checked 2026-12-14: each answered 200 with the page named here -->

`basin3d_erf.ipynb` starts from [BASIN-3D](https://github.com/BASIN-3D/basin3d) data instead of an
ARM site or a hand-picked case:

1. **Fetch basin data with BASIN-3D** (`pip install basin3d`, account-free — no API tokens, unlike
   CDS-ERA5). The notebook shows several fetches: one USGS stream-gage site (its lat/lon, name and
   observed properties), the site's watershed (the 8-digit HUC subbasin) and parent basin, the gage
   network in a box around the site, and multi-site daily discharge time series. basin3d also ships
   `epa`, `essdive`, `ameriflux` and `arm` plugins (the last two need tokens); USGS, EPA and ESS-DIVE
   are account-free.
2. **Start a basic ERF simulation over that basin.** This is a new comparison route running in
   parallel to the `skills/erf-reanalysis-data` skill: BASIN-3D serves point/watershed observations,
   not gridded fields, so — like the `era5/` and `gfs/` notebooks — the gridded initial and
   boundary data come from a reanalysis route. The notebook uses the skill's route 3 (CustomBinary,
   as in `notebooks/gfs/`): the gage's lat/lon and a date from the fetched data define a case file,
   `gfs_to_erf` (NCAR's account-free GFS archive) writes ERF's CustomBinary files and
   `Output/domain_extents.txt`, and the notebook writes the ERF `inputs` file — with a **station
   at the gage site**, as in `arm_comparison/inputs_station_M1` — checks it with ERF's
   `check_erf_inputs.py`, and runs ERF with `mpirun`. (The skill's ERA5/GFS routes,
   `era5_to_erf`/`gfs_to_erf`, work the same way when their archives answer.) Note the skill marks
   route 4 "not yet verified" against route 2: treat the run as an experimental demonstration of the
   pipeline, not a validated initialization.
3. **Plot ERF output beside the BASIN-3D observations** with the same
   `erftools.postprocessing.plotting` helpers (`read_station`, `model_column`) that
   `notebooks/arm_comparison` uses to compare ERF station output with ARM files — showing the
   plotting generalizes beyond ARM. (`paired()` aligns any observation series with the model when
   the variable matches; USGS gives streamflow, so here the series are plotted side by side.)

## Files in this directory

- `README.md` — this file.
- `basin3d_erf.ipynb` — the notebook.
- `jupytext_at_nersc.png` — screenshot of jupytext on NERSC JupyterHub, shown above.
- `.gitignore` — ignores `run/`, where the notebook writes everything it downloads and produces.

## Requirements

- A Python env with `pip install "erftools[dev,grib]" "basin3d==1.4.0"` and a Jupyter kernel for it.
  (basin3d 1.4.0 pins `pydantic<2`; erftools works with the pydantic 1.10.x it pulls in, but pin
  both if you build a clean env.)
- Network access to USGS NWIS (`waterservices.usgs.gov`) and NCAR's GFS archive through the RDA
  director (`osdf-director.osg-htc.org`). Everything is account-free.
- An ERF executable built from an ERF checkout: set `ERF_HOME` to the ERF checkout (as in ERF's
  own `Build/cmake.sh`) or `ERF_EXE` to the executable directly
  (`export ERF_EXE=$ERF_HOME/Exec/ERF3d.gnu.TEST.MPI.NC.ex`). For an executable outside the
  checkout's `Exec/` (a CMake build directory, say), set both: the notebook finds ERF's
  `check_erf_inputs.py` through `ERF_HOME`. The run needs station output
  (`erf.station_names`), so build from a recent `erf-model/ERF` development, e.g.
  `cd Exec && make -j` in your ERF checkout.
- About 20 minutes and ~1.5 GB of downloads (USGS NWIS JSON; three whole-globe GFS grib2 files,
  ~500 MB each, for the 00/03/06 forecast hours).

## Run it

```shell
cd notebooks/basin3d
jupyter nbconvert --to notebook --execute --inplace basin3d_erf.ipynb \
    --ExecutePreprocessor.timeout=2400 --ExecutePreprocessor.kernel_name=<your kernel>
```

or open the notebook in JupyterLab and "Restart & Run All".

## Outputs (in `run/`, untracked)

- `case_file`, `Output/GFSData_3D/ERF_IC_*.bin` (initial state and lateral forcing) and
  `Output/domain_extents.txt` — from `gfs_to_erf`;
- `inputs` — the ERF inputs file the notebook writes;
- `plt000000`, `plt000150`, `plt000300` — ERF plotfiles (every `erf.plot_per_1` = 300 s); `Output_Stations/ElkCreek.dat` — the station file at
  the gage site; `erf.log` — the run's log.

## Markdown-editable copy of the notebook

On NERSC JupyterHub you can keep a plain-markdown twin of the `.ipynb` — editable in any editor,
synced both ways — with [jupytext](https://jupytext.readthedocs.io/) using the MyST markdown format
(the same `.md`-notebook format [MyST-MD](https://mystmd.org/) / `mystmd` executes):

![jupytext on NERSC JupyterHub](jupytext_at_nersc.png)

```shell
pip install jupytext            # or use the jupytext that ships with NERSC JupyterHub
cd notebooks/basin3d
jupytext --set-formats ipynb,md:myst basin3d_erf.ipynb   # creates basin3d_erf.md beside the notebook
# ... edit basin3d_erf.md in your editor, or open it as a notebook in JupyterLab ...
jupytext --sync basin3d_erf.ipynb                        # syncs both directions: md -> ipynb and ipynb -> md
```

`mystmd` can then execute/render the markdown notebook like any MyST document (`myst build`, or
"Execute" in a MyST-aware JupyterLab). Add `basin3d_erf.md` to `.gitignore` if you don't want to
commit the markdown twin (only the `.ipynb` is committed here).

## Data citations

- USGS Water Data for the Nation, USGS National Water Information System,
  https://doi.org/10.5066/F7P55KJN (returned in the BASIN-3D response's citations).
- NOAA/NCEP Global Forecast System (GFS 0.25 degree), via NCAR's RDA archive (ds084.1).
