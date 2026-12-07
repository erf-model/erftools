# Plots of ARM surface observations

`plot_arm` plots the data of a surface station of the DOE
[Atmospheric Radiation Measurement (ARM)](https://www.arm.gov/) user facility, to compare with
an ERF run: time series of the station's variables and a map of where the station is.

It was moved here from ERF's `.Exec_dev/ASPIRE/Preprocessing/ARM` (by way of
`notebooks/arm/PlotARMData.py`).

## Install

The plots need matplotlib (in erftools' `dev` extra) and the map needs cartopy (in the `grib`
extra):

```shell
pip install "erftools[dev,grib]"
```

The first map draws state borders from Natural Earth, which cartopy downloads once.

## Get the data

Downloading ARM data needs a free account and an access token:

1. Register: [ARM user registration](https://adc.arm.gov/armuserreg/new)
2. Log in for the token: [ARM SSO login](https://sso.arm.gov/arm/login)

Then install ARM's download tool, and download a datastream between two dates
(`YYYY-MM-DD`), for example the surface meteorology at the Southern Great Plains central
facility, `sgpmetE13.b1`:

```shell
pip install git+https://code.ornl.gov/ofg/armlive_getfiles.git
getARMFiles -u <username>:<token> -ds sgpmetE13.b1 -s 2025-04-02 -e 2025-04-07
```

## Plot it

```shell
plot_arm <dir-of-the-files>
```

writes into `ARMPlots/` (`--outdir` to change it):

- `tbrg_precip_total_corr_accumulated.png`: the tipping-bucket precipitation, accumulated from
  the first time;
- `wspd_arith_mean.png`, `temp_mean.png`, `rh_mean.png`: wind speed, temperature and relative
  humidity;
- `ARM_station_location.png`: a map 1000 km across around the station (`--map-box-km` to
  change it, `--no-map` to skip it).

These are the variables of ARM's surface-meteorology datastreams (`*met*.b1`).  It plots the
ones the files have and says which are missing.  For other variables, or other datastreams:

```shell
plot_arm <dir> --list                          # the files' variables, with units
plot_arm <dir> --variables temp_mean,atmos_pressure
```
