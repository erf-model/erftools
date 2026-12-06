"""The gfs_to_erf command (installed with erftools) does this now; this script stays so the
old way of running it still works:

    python3 WriteICFromGFSData.py <case_file> [--do_forecast=true]

is the same as

    gfs_to_erf <case_file> [--forecast]
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from erftools.preprocessing.cli import gfs_main

if __name__ == "__main__":
    argv = []
    for arg in sys.argv[1:]:
        if arg.startswith("--do_forecast"):
            if arg.split("=", 1)[-1].lower() == "true":
                argv.append("--forecast")
        else:
            argv.append(arg)
    print("Running: gfs_to_erf " + " ".join(argv))
    gfs_main(argv)
