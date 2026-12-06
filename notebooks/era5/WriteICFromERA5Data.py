"""The era5_to_erf command (installed with erftools) does this now; this script stays so the
old way of running it still works:

    srun -n 32 python3 WriteICFromERA5Data.py <case_file> --do_forecast=true \\
        --forecast_time_hours=72 --interval_hours=3

is the same as

    srun -n 32 era5_to_erf <case_file> --forecast-hours 72 --interval-hours 3
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from erftools.preprocessing.cli import era5_main

if __name__ == "__main__":
    argv, series = [], []
    do_forecast = False
    for arg in sys.argv[1:]:
        key, _, value = arg.partition("=")
        if key == "--do_forecast":
            do_forecast = value.lower() == "true"
        elif key in ("--forecast_time_hours", "--interval_hours"):
            series += [key.replace("_", "-").replace("--forecast-time-hours", "--forecast-hours"), value]
        else:
            argv.append(arg)
    if do_forecast:
        argv += series
    print("Running: era5_to_erf " + " ".join(argv))
    era5_main(argv)
