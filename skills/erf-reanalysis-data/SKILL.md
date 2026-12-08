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
   - what matters: terrain and land (mountains, cities, fires, land-surface studies), or a
     flat or ocean case such as a hurricane;
   - whether the user already has `wrfinput` / `wrfbdy` files from a WRF workflow;
   - where, in the form the route needs (step 2 decides the route):
     - **routes 3 and 4 (erftools):** the region to download, as lat_max, lon_min, lat_min,
       lon_max in degrees, longitudes east positive (across 180°, lon_max past 180:
       `160,200` for 160 E to 160 W);
     - **route 2 with HRRR:** a point of interest, the kind of event (for example a
       downslope windstorm, a wildfire, a sea breeze) and, if it matters, the wind direction.
       ERF's domain advisor builds the domain from these.

   Ask for anything missing. Don't guess a date. For a hurricane, the storm's position at
   the start (for ERF's tracker) comes from NHC's best track (HURDAT2) or, outside the
   Atlantic and eastern Pacific, IBTrACS. Don't guess it.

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
   from this skill's directory, with `<source>` one of `era5-ncar`, `era5-cds`, `gfs`,
   `gfs-final`, `hrrr`. `--latest` reports the newest data in NCAR's ERA5 copy. Report what is
   missing, and stop if the start time itself is missing. Know what it checks:
   - **`era5-ncar`:** one file per day, which holds all its hours; it reports 1 file for 5
     times on one day. It checks NCAR's AWS copy. erftools reads NCAR's THREDDS server first,
     which can be busy even when the check passes.
   - **`era5-cds`:** only that the CDS answers. Whether it has the data needs an account. If it
     can't be reached, don't start a CDS download: it would fail after about 8 minutes.
   - **`gfs`, `gfs-final`, `hrrr`:** every file.

5. **Estimate the size and ask before large downloads.** Per time:
   - **GFS:** 300–500 MB (the whole globe; recent files are larger);
   - **HRRR:** 350–550 MB;
   - **ERA5 from NCAR:** about 5–30 MB, depending on the area.

   On top of the downloads come about 10 MB of ERF files per time for a 20° × 25° area, and
   VTK files for viewing. The VTK files are the largest part: about 35–40 MB per time for that
   area, and no option turns them off. Multiply by the number of times. Ask the user before
   anything over 10 GB.

6. **Download and convert.** Use the erftools commands; don't write your own downloader.
   See [references/erftools-commands.md](references/erftools-commands.md).
   - Route 3, ERA5: write a case file, then
     `era5_to_erf case_file --source ncar --forecast-hours H --interval-hours I`.
   - Route 3, GFS: `gfs_to_erf case_file` for the analysis, or
     `gfs_to_erf case_file --forecast-hours H` for a 3-hourly series to H hours. Don't use
     `--forecast` alone for a shorter run: it always takes all 41 times to 120 h.
   - Route 2: get the GRIB files (GFS from `gfs_to_erf`'s downloads, HRRR `wrfprsf` files
     from NOAA's archive). For HRRR, run ERF's `Exec/Tools/erfdomainadvisor.py` first. It
     writes the `namelist.wps`, a starting inputs file and a cost estimate. Tell the user
     the cost: its defaults can come to thousands of core-hours. Then run WPS (the steps are
     in [references/erftools-commands.md](references/erftools-commands.md)). erftools does not
     fetch ERA5 for WPS; WPS reads ERA5 as GRIB from the CDS.
   - Route 4: erftools' `NativeHRRR` class (`notebooks/generate_inputs_from_hrrr.ipynb`).
     `NativeHRRR(start_date, subset=True)` downloads only the records it reads (about 430 of
     the 650 MB of a 2021 analysis file); without it, the whole file is downloaded as before.

   Run each command in an empty directory made for the case. A download that stops can be
   resumed by running the same command again: finished files are kept. If it fails the same
   way twice, stop and report it, rather than looping.

   **If WPS isn't installed** for a route 2 case, prepare everything up to WPS (the data
   check, the advisor's files, a download script) and say exactly what remains. Mention
   route 4 only as the unverified alternative. Don't switch to route 3 for a terrain case.

7. **Check the result.**
   - **Route 3:**
     - one `.bin` file per time in `Output/ERA5Data_3D` or `Output/GFSData_3D`;
     - the files evenly spaced, with the first at the start time;
     - no stray `.bin` files;
     - `Output/domain_extents.txt` written.
   - **Route 2:**
     - one `met_em.d01` file per boundary time, plus one `met_em.d0N` per nest at the start;
     - the grid size and DX/DY in the first file's header (`ncdump -h`) match `amr.n_cell`
       and the extent in the inputs.

   Tell the user what was written and where. A run that failed partway can leave some
   folders filled and others empty: for example, ERA5 surface files without the 3-D files or
   `domain_extents.txt`. Say so, and don't give inputs lines for files that aren't there.

8. **Give the inputs lines** for the route, from
   [references/inputs-lines.md](references/inputs-lines.md), filled in with the real file
   names, times and extents. Mark every value you could not fill as `USER:`.

If something fails, see [references/troubleshooting.md](references/troubleshooting.md).

## When the source can't be reached

- **ERA5 from the CDS** (dates within about the last 3 months, which NCAR doesn't have yet):
  - say so;
  - give the command to rerun when the CDS is back;
  - offer GFS as a labeled alternative for route 3, within the size the user approved.
- **Don't mix sources** in one folder or one run: for example, ERA5 surface files with a
  GFS initial state.

## Guardrails

- Never print, copy or commit `~/.cdsapirc` or any key or token. If the user needs one, point
  them to the provider's instructions.
- Check that the data exist (step 4) before starting a download, and ask before downloading
  more than 10 GB.
- Don't change or delete files the user already has. Write into a new directory for the case.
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
   the stop time (at most the last data time);
4. anything that failed or was skipped.
