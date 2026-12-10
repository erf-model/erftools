# ERF station output against ARM observations

These examples plot what an ERF run wrote at a station beside what a DOE
[Atmospheric Radiation Measurement (ARM)](https://www.arm.gov/) site measured there. They use
`erftools.postprocessing.plotting`, and they run offline on a constructed sample.

<!-- links checked 2026-12-09: each answered 200 with the page named here -->

## What ERF writes, and the tools for looking at it

ERF writes AMReX plotfiles, NetCDF if asked, and, for comparisons with towers and surface
stations, one ASCII time series per station. ERF's documentation says how to ask for each, in
[Plotfiles](https://erf.readthedocs.io/en/latest/Plotfiles.html) and the
[Station Time Series](https://erf.readthedocs.io/en/latest/Inputs.html#station-time-series)
section of its inputs page, and covers the plotfile viewers in
[Visualization](https://erf.readthedocs.io/en/latest/Visualization.html). AMReX's
[Visualization chapter](https://amrex-codes.github.io/amrex/docs_html/Visualization_Chapter.html)
is the general reference for every plotfile tool below.

- **AMReXplorer**: a desktop viewer for exploring AMReX plotfiles interactively, which draws
  ERF's terrain-following and stretched grids from the node positions in the plotfile
  ([AMReXplorer](https://github.com/AMReX-Codes/amrexplorer), the address ERF's Visualization page gives).
- **yt**: Python analysis and plots of plotfiles, including slices, projections and profiles
  ([yt](https://yt-project.org/)). erftools uses it in `erftools/plotting.py`, whose
  `plot_slice_latlon` draws a slice on a map, and in `erftools.postprocessing.Plotfile`, which
  `plotting.slices` reads through. Reach for yt for anything over a plotfile's whole domain or
  its refinement levels.
- **ParaView**: 3-D views, including terrain-fitted meshes, with a scriptable Python
  (`pvpython`) for making the same picture again from a script ([ParaView](https://www.paraview.org/)).
  Reach for it for 3-D or terrain-following views. There is no pvpython script in this directory.
- **VisIt**: another 3-D viewer of AMReX plotfiles, with its own Python interface
  ([VisIt](https://visit-dav.github.io/visit-website/)).

The plots here are matplotlib. They compare a model series with an observed one, and each
writes a JSON sidecar beside its PNG with the input files' sha256 and the numbers in its title.

## Plots in this directory

<!-- the list below is checked by tests/notebooks/test_arm_comparison.py: every file it names exists, and every example file is in it -->
- `make_sample.py`: writes the constructed sample (below).
- `inputs_station_M1`: the ERF inputs lines that make ERF write a station file like the sample's.
- Accumulated precipitation against the gauge for one day: `plotting station ... --variable precipitation`.
- Temperature and 10 m wind against the surface station: `plotting station ... --variable temperature` and
  `--variable wind_speed_10m`.
- A Taylor diagram of several of those pairs: `plotting taylor`.

## The sample

`python make_sample.py` writes `sample/`. Everything in it is **made up**, in the layouts ERF and
ARM use. It is not ERF output, and it is not ARM data; each file says so.

- `sample/Output_Stations/M1.dat`: one day of an ERF station file at ARM's SAIL M1 site,
  every 300 s. It holds `precip_total_accum` (ERF's 2-D diagnostic of the accumulated surface
  precipitation, liquid-water equivalent, kg/m² = mm), and `temp` and `wind_speed` 10 m above
  the local terrain.
- `sample/ARM_pluvio/gucwbpluvio2M1.a1.20211224.000000.nc`: one-minute Pluvio precipitation,
  laid out as ARM's `gucwbpluvio2M1.a1`. It has a four-hour gap, as real gauges do.
- `sample/ARM_met/gucmetM1.b1.20211224.000000.cdf`: one-minute surface meteorology, laid out
  as ARM's `gucmetM1.b1`.

For a real comparison, download the datastreams for the run's days as `plot_arm`'s
[README](../../erftools/observations/README.md) describes. Add the station lines of
`inputs_station_M1` to the run's inputs file.

## Run it

```shell
python make_sample.py
python -m erftools.postprocessing.plotting station sample/Output_Stations/M1.dat sample/ARM_pluvio --variable precipitation --outdir plots
python -m erftools.postprocessing.plotting station sample/Output_Stations/M1.dat sample/ARM_met --variable temperature --outdir plots
python -m erftools.postprocessing.plotting station sample/Output_Stations/M1.dat sample/ARM_met --variable wind_speed_10m --outdir plots
python -m erftools.postprocessing.plotting taylor --point sample/Output_Stations/M1.dat sample/ARM_met temperature \
    --point sample/Output_Stations/M1.dat sample/ARM_met wind_speed_10m --outdir plots
```

Each writes a PNG and a `.json` sidecar into `plots/` and prints the plot's title. Install
first with `pip install "erftools[dev]"` (matplotlib).

## Reading the precipitation plot

The figure has two curves on one UTC axis, both starting from zero at the first time they can
be compared: the gauge in black, ERF in red.

- **The gauge's variable.** It is Pluvio's `accum_nrt`, the precipitation in each sampling
  interval, summed. ARM describes it as filtered and delayed by 5 minutes. The other choice is
  the bucket's content, `pluvio_bucket_nrt` (`--arm-variable pluvio_bucket_nrt`). It is already
  cumulative, but it drops when the bucket is emptied. The examples use `accum_nrt` because
  each value is an amount, so a sum over any window is the precipitation in that window.
- **How the times are paired.** By the interval end: an ARM stamp ends its interval, so the
  observed total at a model time is the one up to the last stamp at or before it.
- **The gap.** Where the gauge has no data the black curve breaks, and after it the black curve
  is a lower bound.
- **The title.** It prints the totals, the bias and the RMSE over the paired times.
- **The sidecar.** It records which ERF field was used (`precip_total_accum`, else
  `precip_accum`, else `rain_accum`, which is rain only and misses snow in the cold season).
  It also records the pairing rule and the input files' sha256.
