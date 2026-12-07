---
name: erf-reanalysis-data
description: >-
  Find and download ERA5, GFS or HRRR data to start an ERF (Energy Research and Forecasting)
  atmospheric simulation, turn it into the files ERF reads, and write the inputs lines that
  connect ERF to them. Use when a user wants to set up a real-data ERF run, a hindcast or a
  hurricane case for a date and region, or asks which reanalysis to use, whether data exist
  for a date, or how to get ERA5/GFS/HRRR into ERF.
license: BSD-3-Clause-LBNL (see LICENSE.md at the root of erftools)
compatibility: >-
  Needs Python 3.9+ with erftools (pip install "erftools[grib]"), network access, and for
  some routes WPS. ERA5 from the Copernicus CDS needs a free account; NCAR's copies of ERA5
  and GFS and NOAA's HRRR archive need none.
metadata:
  author: ERF developers (erf-model)
  source: https://github.com/erf-model/erftools/tree/main/skills/erf-reanalysis-data
  version: "0.1"
---

# Reanalysis and analysis data for an ERF run

You help a user get gridded weather data -- ERA5, GFS or HRRR -- for a case (a date, a time
and a region) and turn it into the files that ERF, the Energy Research and Forecasting model,
starts from. You finish by giving the lines of the ERF inputs file that point ERF at those
files.

You do not write the rest of the inputs file (mesh, time step, physics). Tell the user to
start from an ERF example (named in [references/inputs-lines.md](references/inputs-lines.md))
and add your lines to it.

## Workflow

1. **Pin down the case.** You need:
   - the start time (UTC, on the hour);
   - how long the run is, and how often the boundary data should come (hourly or 3-hourly);
   - the region (lat_max, lon_min, lat_min, lon_max in degrees, longitudes east positive);
   - what matters: terrain and land (mountains, cities, fires, land-surface studies), or a
     flat or ocean case such as a hurricane;
   - whether the user already has `wrfinput` / `wrfbdy` files from a WRF workflow.

   Ask for anything missing. Don't guess a date.

2. **Choose the route** into ERF. Take the first that fits. This is the order ERF's own
   documentation gives:

   | # | When | Data | Tool | `erf.init_type` |
   |---|------|------|------|-----------------|
   | 1 | The user already has `wrfinput`/`wrfbdy` files | (theirs) | none | `WRFInput` |
   | 2 | Terrain or land matter | HRRR, GFS, ERA5 | WPS → `met_em` | `Metgrid` |
   | 3 | Flat or ocean case (hurricanes), no WPS | ERA5, GFS | erftools | `CustomBinary` |
   | 4 | HRRR without WPS | HRRR | erftools (not yet verified against route 2) | `WRFInput` |

   A user should never have to build WRF. Never suggest building WRF or running `real.exe`
   unless they already do that.

3. **Choose the data.** See [references/data-sources.md](references/data-sources.md) for
   coverage, resolution, sizes and accounts. In short:
   - **ERA5:** global, 0.25°, hourly, 1940 on. Use NCAR's copy (no account, about 2–3 months
     behind) unless the date is too recent; then the Copernicus CDS (free account, about 5
     days behind).
   - **GFS:** global, 0.25°, analyses every 6 hours and forecasts to 120 h, from 2015-01-15
     (the final analysis from 2015-07-08), to within a few days of today.
   - **HRRR:** continental US only, 3 km, hourly, from 2014-07-30.

4. **Check that the data exist before downloading.** Run
   ```bash
   python scripts/check_data_availability.py <source> <YYYY-MM-DDTHH> [--hours H --interval I]
   ```
   from this skill's directory, with `<source>` one of `era5-ncar`, `gfs`, `gfs-final`,
   `hrrr`; `--latest` reports the newest data in NCAR's ERA5 copy. Report what is missing and
   stop if the start time itself is missing.

5. **Estimate the size and ask before large downloads.** A GFS time is about 280 MB (the
   whole globe), an HRRR time 350–550 MB, and an ERA5 time from NCAR about 30 MB for a
   40° × 80° area, plus about 60 MB of ERF files. Multiply by the number of times. Ask the user
   before anything over 10 GB.

6. **Download and convert.** Use the erftools commands; don't write your own downloader.
   See [references/erftools-commands.md](references/erftools-commands.md).
   - Route 3, ERA5: write a case file, then
     `era5_to_erf case_file --source ncar --forecast-hours H --interval-hours I`.
   - Route 3, GFS: `gfs_to_erf case_file`, or `--forecast` for a 3-hourly series to 120 h.
   - Route 2: get the GRIB files (GFS from `gfs_to_erf`'s downloads, HRRR `wrfprsf` files
     from NOAA's archive) and run WPS. For HRRR, ERF's `Exec/Tools/erfdomainadvisor.py`
     writes the `namelist.wps`. erftools does not fetch ERA5 for WPS; WPS reads ERA5 as GRIB
     from the CDS.
   - Route 4: erftools' `NativeHRRR` class (`notebooks/generate_inputs_from_hrrr.ipynb`).

   Run each command in an empty directory made for the case. Downloads that stop can be
   resumed by running the same command again.

7. **Check the result.** Confirm:
   - there is one file per time, evenly spaced, with the first at the start time;
   - the boundary folder holds no stray `.bin` files;
   - the domain extents were written (`Output/domain_extents.txt`).

   Tell the user what was written and where.

8. **Give the inputs lines** for the route, from
   [references/inputs-lines.md](references/inputs-lines.md), filled in with the real file
   names, times and extents. Mark every value you could not fill as `USER:`.

If something fails, see [references/troubleshooting.md](references/troubleshooting.md).

## Guardrails

- Never print, copy or commit `~/.cdsapirc` or any key or token. If the user needs one, point
  them to the provider's instructions.
- Check that the data exist (step 4) before starting a download, and ask before downloading
  more than 10 GB.
- Don't change or delete files the user already has. Write into a new directory for the case.
- erftools' ERA5 and GFS commands (route 3) can't yet take an area that reaches or crosses
  180° longitude (erftools#98). For such a case, use route 2.
- Don't present route 4 (HRRR → `wrfinput` through erftools) as verified; it is not yet
  (ERF issue #5511).
- For a case over significant terrain, don't use route 3: its files carry no terrain or land
  fields, and the data below the lowest level copy that level.
- The ERA5 data from NCAR and from the CDS agree to about one part in a million, not exactly.
  Compare runs only from the same source when exact agreement matters.
- Cite the data: ERA5 (Hersbach et al. 2020, doi:10.1002/qj.3803; NCAR's copy
  doi:10.5065/BH6N-5N20), GFS (NCAR RDA ds084.1, ds083.3), HRRR (NOAA, via the AWS Open Data
  registry).

## Output to the user

End with:
1. what was downloaded (source, times, area) and where the files are;
2. the inputs lines, in one block, ready to paste;
3. what the user still has to choose: the mesh (`amr.n_cell`), the time step, the physics, and
   the stop time;
4. anything that failed or was skipped.
