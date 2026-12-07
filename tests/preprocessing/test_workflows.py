"""Tests of the ERA5 and GFS workflows and their commands (era5_to_erf, gfs_to_erf), with the
download and read steps replaced: no network and no data needed.

    python tests/preprocessing/test_workflows.py
"""
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest import mock

try:
    import erftools.preprocessing.workflows  # noqa: F401
except ImportError:  # running from a source checkout without an install
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from erftools.preprocessing import cli, workflows
from erftools.preprocessing.case_file import read_case_file

LAURA = "year: 2020\nmonth: 08\nday: 26\ntime: 00:00\narea: 50,-130,10,-50\n"
HAVE_CDSAPI = importlib.util.find_spec("cdsapi") is not None


class InTempDir(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)
        with open("case", "w") as f:
            f.write(LAURA)
        self.out = contextlib.redirect_stdout(io.StringIO())
        self.out.__enter__()

    def tearDown(self):
        self.out.__exit__(None, None, None)
        os.chdir(self.cwd)
        self.tmp.cleanup()


def touch(name):
    with open(name, "w") as f:
        f.write("x")


class FakeComm:
    def __init__(self, rank, size):
        self.rank, self.size = rank, size

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def Barrier(self):
        pass


class TestCaseFile(InTempDir):
    def write(self, text):
        with open("c", "w") as f:
            f.write(text)
        return "c"

    def test_read(self):
        case = read_case_file("case")
        self.assertEqual(case, {"year": 2020, "month": 8, "day": 26, "time": "00:00",
                                "area": [50.0, -130.0, 10.0, -50.0]})

    def test_comments_and_case(self):
        case = read_case_file(self.write("# Laura\nYear: 2020\nmonth: 8\nday: 26\n"
                                         "time: 6:00\narea: 50, -130, 10, -50\n"))
        self.assertEqual((case["month"], case["time"]), (8, "06:00"))

    def test_errors(self):
        for text, words in [
                (LAURA.replace("day: 26\n", ""), "missing day"),
                (LAURA.replace("day: 26", "day: 31").replace("08", "09"), "valid date"),
                (LAURA.replace("00:00", "noon"), "valid date"),
                (LAURA.replace("50,-130,10,-50", "50,-130,10"), "four numbers"),
                (LAURA.replace("50,-130,10,-50", "10,-130,50,-50"), "lat_max"),
                (LAURA.replace("50,-130,10,-50", "50,-50,10,-130"), "lon_max")]:
            with self.assertRaises(ValueError) as e:
                read_case_file(self.write(text))
            self.assertIn(words, str(e.exception))


def fake_era5(log, source="cds"):
    """The ERA5 steps, recording their calls; the downloads touch the files they'd write."""
    def name(kind, dt):
        ext = ".nc" if source == "ncar" else ".grib"
        return f"era5_{kind}_{dt.strftime('%Y%m%d_%H%M')}{ext}"

    def times(case_file, hours=None, interval=None):
        c = read_case_file(case_file)
        start = datetime(c["year"], c["month"], c["day"], int(c["time"][:2]))
        return [start + timedelta(hours=h) for h in range(0, (hours or 0) + 1, interval or 1)]

    def download(kind, series):
        def f(case_file, *args):
            log.append((f"download_{kind}" + ("_series" if series else ""),) + args)
            for t in times(case_file, *args):
                touch(name(kind, t))
        return f

    return SimpleNamespace(
        case_time=lambda c: datetime(c["year"], c["month"], c["day"], int(c["time"][:2])),
        generate_timestamps=lambda s, h, i: [s + timedelta(hours=x) for x in range(0, h + 1, i)],
        name_3d=lambda dt: name("3d", dt), surface_name=lambda dt: name("surf", dt),
        download_3d=download("3d", False), download_3d_series=download("3d", True),
        download_surface=download("surf", False), download_surface_series=download("surf", True),
        read_3d=lambda f, lcc: log.append(("read_3d", f)),
        read_surface=lambda f, lcc: log.append(("read_surface", f)))


class TestERA5Workflow(InTempDir):
    def run_era5(self, *args, comm=None, cds=True, **kw):
        log = []
        with mock.patch.object(workflows, "_era5", lambda source="cds": fake_era5(log, source)), \
             mock.patch.object(workflows, "have_cds_credentials", lambda: cds):
            workflows.run_era5("case", *args, comm=comm or FakeComm(0, 1), **kw)
        return log

    def test_ncar(self):
        """NCAR needs no CDS key."""
        log = self.run_era5(source="ncar", cds=False)
        self.assertEqual(log, [("download_surf",), ("read_surface", "era5_surf_20200826_0000.nc"),
                               ("download_3d",), ("read_3d", "era5_3d_20200826_0000.nc")])

    def test_auto_without_cds_key_is_ncar(self):
        log = self.run_era5(cds=False)
        self.assertEqual(log[-1], ("read_3d", "era5_3d_20200826_0000.nc"))

    def test_auto_source(self):
        with mock.patch.object(workflows, "have_cds_credentials", lambda: True):
            self.assertEqual(workflows.era5_source("auto"), "cds")
            self.assertEqual(workflows.era5_source("ncar"), "ncar")
        with mock.patch.object(workflows, "have_cds_credentials", lambda: False):
            self.assertEqual(workflows.era5_source("auto"), "ncar")
        with self.assertRaises(ValueError):
            workflows.era5_source("aws")

    def test_cds_without_key_stops_before_downloading(self):
        with self.assertRaises(RuntimeError) as e:
            self.run_era5(source="cds", cds=False)
        self.assertIn("~/.cdsapirc", str(e.exception))
        self.assertFalse(os.path.exists("Output"))

    def test_one_time(self):
        os.makedirs("Output")
        touch("Output/domain_extents.txt")                     # an earlier case's
        log = self.run_era5()
        self.assertEqual(log, [("download_surf",), ("read_surface", "era5_surf_20200826_0000.grib"),
                               ("download_3d",), ("read_3d", "era5_3d_20200826_0000.grib")])
        for d in workflows.ERA5_OUTPUT_DIRS:
            self.assertTrue(os.path.isdir(d))
        self.assertTrue(os.path.isfile("USMap_LambertProj.vtk"))
        self.assertFalse(os.path.exists("Output/domain_extents.txt"))

    def test_series(self):
        log = self.run_era5(12, 6, write_map=False)
        self.assertEqual([e[0] for e in log], ["download_surf_series"] + ["read_surface"]*3
                         + ["download_3d_series"] + ["read_3d"]*3)
        self.assertEqual(log[0], ("download_surf_series", 12, 6))
        self.assertEqual(log[-1], ("read_3d", "era5_3d_20200826_1200.grib"))
        self.assertFalse(os.path.exists("USMap_LambertProj.vtk"))

    def test_ranks_share_the_series(self):
        log = self.run_era5(12, 3, comm=FakeComm(1, 2), write_map=False)
        read = [f for step, *f in log if step.startswith("read")]
        self.assertEqual(read, [["era5_surf_20200826_0300.grib"], ["era5_surf_20200826_0900.grib"],
                                ["era5_3d_20200826_0300.grib"], ["era5_3d_20200826_0900.grib"]])

    def test_one_time_on_rank_0_only(self):
        for name in ("era5_surf_20200826_0000.grib", "era5_3d_20200826_0000.grib"):
            touch(name)
        self.assertEqual(self.run_era5(comm=FakeComm(1, 4)), [])

    def test_missing_download(self):
        log = []
        steps = fake_era5(log)
        steps.download_surface = lambda case_file: None         # downloads nothing
        with mock.patch.object(workflows, "_era5", lambda source="cds": steps), \
             mock.patch.object(workflows, "have_cds_credentials", lambda: True):
            with self.assertRaises(FileNotFoundError):
                workflows.run_era5("case", comm=FakeComm(0, 1), write_map=False)
        self.assertEqual(log, [])

    def test_hours_together(self):
        with self.assertRaises(ValueError):
            self.run_era5(12)


def fake_gfs(log):
    def download(case_file, product):
        name = "gfs.0p25.2020082600.f000.grib2" if product == "forecast" else "gdas1.fnl0p25.2020082600.f00.grib2"
        log.append(("download", product))
        touch(name)
        return name, [50.0, -130.0, 10.0, -50.0]

    def download_series(case_file, forecast_hours=120):
        names = [f"gfs.0p25.2020082600.f{h:03d}.grib2" for h in range(0, forecast_hours + 1, 3)]
        log.append(("download_series", forecast_hours))
        for n in names:
            touch(n)
        return names, [50.0, -130.0, 10.0, -50.0]

    return SimpleNamespace(download=download, download_series=download_series,
                           read=lambda f, area, lcc: log.append(("read", f, tuple(area), lcc)))


class TestGFSWorkflow(InTempDir):
    def run_gfs(self, *args, **kw):
        log = []
        with mock.patch.object(workflows, "_gfs", lambda: fake_gfs(log)):
            workflows.run_gfs("case", *args, **kw)
        return log

    def test_analysis(self):
        log = self.run_gfs()
        self.assertEqual(log[0], ("download", "forecast"))
        step, name, area, lcc = log[1]
        self.assertEqual((step, name, area), ("read", "gfs.0p25.2020082600.f000.grib2",
                                              (50.0, -130.0, 10.0, -50.0)))
        self.assertIn("+lat_0=30.000000 +lon_0=-90.000000", lcc)   # centered on the area
        self.assertTrue(os.path.isdir("Output"))
        self.assertTrue(os.path.isfile("USMap_LambertProj.vtk"))

    def test_final_and_series(self):
        self.assertEqual(self.run_gfs(product="final")[1][1], "gdas1.fnl0p25.2020082600.f00.grib2")
        log = self.run_gfs(forecast=True, write_map=False)
        self.assertEqual(len(log), 1 + 41)
        self.assertEqual(log[-1][1], "gfs.0p25.2020082600.f120.grib2")
        with self.assertRaises(ValueError):
            self.run_gfs(forecast=True, product="final")

    def test_series_to_some_hours(self):
        log = self.run_gfs(forecast=True, write_map=False, forecast_hours=24)
        self.assertEqual(log[0], ("download_series", 24))
        self.assertEqual([e[1] for e in log[1:]],
                         [f"gfs.0p25.2020082600.f{h:03d}.grib2" for h in range(0, 25, 3)])


class TestCommands(InTempDir):
    def exits(self, main, argv):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as e:
                main(argv)
        return e.exception.code, err.getvalue()

    def test_gfs(self):
        with mock.patch.object(workflows, "run_gfs") as run:
            cli.gfs_main(["case", "--forecast", "--no-map"])
        run.assert_called_once_with("case", True, "forecast", write_map=False,
                                    forecast_hours=None)
        with mock.patch.object(workflows, "run_gfs") as run:
            cli.gfs_main(["case", "--forecast-hours", "24"])      # implies --forecast
        run.assert_called_once_with("case", True, "forecast", write_map=True, forecast_hours=24)
        code, err = self.exits(cli.gfs_main, ["case", "--forecast", "--product", "final"])
        self.assertEqual(code, 2)
        self.assertIn("--forecast", err)
        for bad in ("25", "0", "123"):
            code, err = self.exits(cli.gfs_main, ["case", "--forecast-hours", bad])
            self.assertEqual(code, 2)
            self.assertIn("multiple of 3", err)

    def test_era5(self):
        with mock.patch.object(workflows, "run_era5") as run:
            cli.era5_main(["case", "--forecast-hours", "72", "--interval-hours", "3"])
        args, kw = run.call_args
        self.assertEqual(args, ("case", 72, 3))
        self.assertTrue(kw["write_map"])
        self.assertEqual(kw["source"], "auto")
        with mock.patch.object(workflows, "run_era5") as run:
            cli.era5_main(["case", "--source", "ncar"])
        self.assertEqual(run.call_args[1]["source"], "ncar")
        code, err = self.exits(cli.era5_main, ["case", "--forecast-hours", "72"])
        self.assertEqual(code, 2)
        self.assertIn("go together", err)

    def test_bad_case_file_stops_before_downloading(self):
        with open("bad", "w") as f:
            f.write(LAURA.replace("50,-130,10,-50", "10,-130,50,-50"))
        for main, run in ((cli.gfs_main, "run_gfs"), (cli.era5_main, "run_era5")):
            with mock.patch.object(workflows, run) as r:
                code, _ = self.exits(main, ["bad"])
                self.assertIn("lat_max", code)
                r.assert_not_called()
            code, _ = self.exits(main, ["no_such_file"])
            self.assertIn("no_such_file", code)


class TestHelpers(InTempDir):
    def test_serial_without_mpi4py(self):
        from erftools.utils.mpi import comm_world, SerialComm
        with mock.patch.dict(sys.modules, {"mpi4py": None}):
            comm = comm_world()
        self.assertIsInstance(comm, SerialComm)
        self.assertEqual((comm.Get_rank(), comm.Get_size()), (0, 1))
        comm.Barrier()

    def test_us_map(self):
        import hashlib
        from erftools.utils.map import write_us_map
        from erftools.utils.projection import create_lcc_mapping
        write_us_map("map.vtk", create_lcc_mapping([50.0, -130.0, 10.0, -50.0]))
        with open("map.vtk", "rb") as f:
            # the map the GFS driver script wrote for Laura before this command replaced it
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(),
                             "0762f47b8a715271f43b01c13604d7bdf5fce5c867e1f348d045fa28101e1063")


@unittest.skipUnless(HAVE_CDSAPI, "needs cdsapi")
class TestERA5Download(InTempDir):
    def test_names_and_skip(self):
        from erftools.preprocessing.era5 import Download_ERA5Data as d3
        self.assertEqual(d3.era5_grib_name("surf", datetime(2020, 8, 26, 6)),
                         "era5_surf_20200826_0600.grib")
        self.assertEqual(d3.case_time(read_case_file("case")), datetime(2020, 8, 26, 0))

        client = mock.Mock()
        client.retrieve.side_effect = lambda dataset, request, target: touch(target)
        d3.download_one_timestep(client, "ds", {}, "new.grib", 0)
        client.retrieve.assert_called_once_with("ds", {}, "new.grib.part")
        self.assertEqual(sorted(os.listdir(".")), ["case", "new.grib"])
        d3.download_one_timestep(client, "ds", {}, "new.grib", 0)    # there now: skipped
        self.assertEqual(client.retrieve.call_count, 1)

    def test_bounded_retries(self):
        """CDS gives up in minutes, not hours, when it can't be reached (erftools#89)."""
        from erftools.preprocessing.era5 import Download_ERA5Data as d3
        with mock.patch("cdsapi.Client") as client:
            d3.cds_client()
        client.assert_called_once_with(retry_max=d3.CDS_RETRY_MAX, sleep_max=d3.CDS_SLEEP_MAX)
        # a download makes two requests before any data come, each with its own tries
        self.assertLessEqual(2 * d3.CDS_RETRY_MAX * d3.CDS_SLEEP_MAX, 10 * 60)

    def test_failure_names_cds_and_leaves_no_file(self):
        from erftools.preprocessing.era5 import Download_ERA5Data as d3

        def fail(dataset, request, target):
            touch(target)                                    # a partial download
            raise ConnectionError("Name or service not known")

        client = mock.Mock()
        client.retrieve.side_effect = fail
        with self.assertRaises(RuntimeError) as e:
            d3.download_one_timestep(client, "ds", {}, "new.grib", 0)
        for words in ("CDS", "Name or service not known", "~/.cdsapirc", "--source ncar"):
            self.assertIn(words, str(e.exception))
        self.assertEqual(os.listdir("."), ["case"])

    def test_every_download_uses_the_bounded_client(self):
        from erftools.preprocessing.era5 import Download_ERA5Data as d3
        from erftools.preprocessing.era5 import ReadERA5DataAndWriteERF_SurfBC as surf
        with mock.patch("cdsapi.Client") as client:
            client.return_value.retrieve.side_effect = lambda dataset, request, target: touch(target)
            d3.Download_ERA5_Data("case")
            surf.Download_ERA5_SurfaceData("case")
            d3.Download_ERA5_ForecastData("case", 3, 3)
            surf.Download_ERA5_ForecastSurfaceData("case", 3, 3)
        self.assertEqual(client.call_count, 4)
        for call in client.call_args_list:
            self.assertEqual(call.kwargs, {"retry_max": d3.CDS_RETRY_MAX, "sleep_max": d3.CDS_SLEEP_MAX})

    def test_one_time_downloads_skip_existing(self):
        from erftools.preprocessing.era5 import Download_ERA5Data as d3
        from erftools.preprocessing.era5 import ReadERA5DataAndWriteERF_SurfBC as surf
        touch("era5_3d_20200826_0000.grib")
        touch("era5_surf_20200826_0000.grib")
        with mock.patch("cdsapi.Client") as client:
            self.assertEqual(d3.Download_ERA5_Data("case")[0], "era5_3d_20200826_0000.grib")
            self.assertEqual(surf.Download_ERA5_SurfaceData("case")[0],
                             ["era5_surf_20200826_0000.grib"])
        client.return_value.retrieve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
