# When something fails

## Downloads

| Message or symptom | Cause | What to do |
|---|---|---|
| `era5_to_erf` stops after about 8 minutes with an error naming CDS | The CDS can't be reached (outage, DNS, network) | `scripts/check_data_availability.py era5-cds` checks in seconds; see https://status.ecmwf.int. For dates more than about 3 months old use `--source ncar`. For recent dates, offer GFS (route 3) as a labelled alternative, or rerun when the CDS is back |
| A CDS error saying a licence has not been accepted | The ERA5 license hasn't been accepted on the CDS website | The user accepts it once, logged in, on the dataset's download page |
| CDS 401 / authentication error | Missing or wrong key in `~/.cdsapirc` | The user fixes the file following https://cds.climate.copernicus.eu/how-to-api. Don't print the file |
| A CDS request sits "queued" for a long time | The CDS queue is busy | Wait, or use `--source ncar` if the date allows |
| NCAR: "max connections reached", or `RuntimeError: NetCDF: Access failure` | NCAR's THREDDS server is busy: it refuses the open, or drops a read partway | erftools retries 3 times, at the open and during the read, then reads the AWS copy (slower, about 50 s per field). If it still stops (an erftools older than this fix, or AWS failing too), run the same command again; finished times are kept |
| NCAR: no file for the date | The date is newer than NCAR's copy (about 2–3 months behind) | `python scripts/check_data_availability.py era5-ncar --latest`; use the CDS for newer dates |
| GFS: 404 | No such cycle: not 00/06/12/18 UTC, before 2015-01-15 (2015-07-08 for `--product final`), or within the last day or two | Check with `scripts/check_data_availability.py gfs ...`; choose a cycle that exists |
| `Download of ... failed` with a certificate error | An old NCAR URL | Update erftools: it reads NCAR's GFS archive through `osdf-director.osg-htc.org` |
| A download stopped | Network | Run the same command again; finished files are kept, and `.part` files are restarted. If it fails the same way twice, stop and report |
| `Output/ERA5Data_Surface` has files but `Output/ERA5Data_3D` is empty, with no `domain_extents.txt` | `era5_to_erf` failed on the 3-D data after finishing the surface data | The case is incomplete: rerun, and give no inputs lines until the 3-D files are there |
| `gfs_to_erf --forecast` downloads 12–20 GB | `--forecast` always takes all 120 hours | Use `--forecast-hours H` |

## The ERF run

| Message | Cause | What to do |
|---|---|---|
| ERF stops naming two boundary files that are not `data_interval_in_hrs` apart | A file missing, a stray `.bin` file, files from two sources, or the wrong interval | The folder must hold only this series; set `erf.custom_binary.data_interval_in_hrs` to `--interval-hours` (3 for GFS) |
| ERF stops: the first file isn't at the time of the initial state | `erf.custom_binary.init_file` is not the series' first time | Use the first file of the series as the initial state |
| "Not enough .bin files to cover time" | `stop_time` is past the last file | Shorten the run or download a longer series |
| The domain is outside the data | `geometry.prob_lo`/`prob_hi` not from `domain_extents.txt`, or a z top above the data | Use the extents erftools wrote; keep the top below the top data level |
| `start_datetime ... does not match SIMULATION START DATE` | A WRFInput or Metgrid run with a `start_datetime` different from the file's | Remove `start_datetime`; ERF takes the time from the file |
| Surface mask check aborts (`erf.custom_binary.mask_check`) | ERA5's land-sea mask disagrees with the `wrfinput`'s | Expected near coasts at coarse ERA5 resolution; `warn` to go on, after looking at the counts |
| A run over mountains from `CustomBinary` behaves badly near the ground | Route 3 has no terrain; data below the lowest level copy it | Use route 2 (Metgrid) or 1 for terrain |

## Choosing the wrong route

- **An area across 180° longitude given as `170,-170`:** the case file needs lon_max greater
  than lon_min. Write it as `170,190`. erftools older than erftools#104 can't take such an
  area at all; use route 2 there.
- **HRRR outside the continental US:** there is no data. Use GFS or ERA5.
- **The user asks to build WRF to get `wrfinput`:** don't. Use route 2 (WPS only), or route 4
  for HRRR.
