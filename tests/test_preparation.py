"""The preparation record: each erftools step that turns HRRR, ERA5 or GFS into ERF's inputs and forcing, in order, with
its arguments, every choice it made and who made it (the default or the caller), and the hashes of its source files.

The record accumulates in erftools_preparation.json in the preparation directory (ERFTOOLS_PREPARATION_DIR, else the
current directory); erftools_provenance.txt, which ERF copies into job_info, carries it as key: value lines.
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

from erftools import preparation, provenance
from erftools.preparation import RECORD_FILE, note_choice, note_source, prep_step, read_record
from erftools.provenance import PROVENANCE_FILE, write_provenance_file

COMMIT = "eec83ec4" + "0" * 32


@pytest.fixture(autouse=True)
def prep_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ERFTOOLS_PREPARATION_DIR", str(tmp_path))
    for var in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(provenance, "erftools_provenance",
                        lambda dist=None: {"commit": COMMIT, "version": "0.1.1", "tree": "clean", "source": "git+https://x"})
    return tmp_path


@prep_step("levels", choices={"vertical levels": "nlev", "vertical stretching": ("dzstretch_s", "dzstretch_u")})
def levels(nlev, dzbot=50.0, dzstretch_s=1.3, dzstretch_u=1.1):
    return nlev


@prep_step("download", choices={"era5 source": "source"})
def download(case_file, source="auto", files=()):
    note_choice("era5 source", "ncar" if source == "auto" else source)
    for f in files:
        note_source(f)


def test_a_step_records_its_name_args_and_who_made_each_choice(prep_dir):
    levels(40, dzstretch_u=1.05)
    [step] = read_record()["steps"]
    assert step["n"] == 1 and step["name"] == "levels"
    assert step["args"] == {"nlev": 40, "dzbot": 50.0, "dzstretch_s": 1.3, "dzstretch_u": 1.05}
    assert step["choices"] == [
        {"name": "vertical levels", "value": "40", "by": "caller"},
        {"name": "vertical stretching", "value": "dzstretch_s=1.3 dzstretch_u=1.05", "by": "caller"},
    ]


def test_a_choice_left_to_its_defaults_is_by_default(prep_dir):
    levels(40)
    choices = {c["name"]: c for c in read_record()["steps"][0]["choices"]}
    assert choices["vertical stretching"] == {"name": "vertical stretching", "value": "dzstretch_s=1.3 dzstretch_u=1.1",
                                              "by": "default"}


def test_a_choice_resolved_inside_the_step_keeps_who_made_it(prep_dir):
    download("case")
    download("case", source="cds")
    s1, s2 = read_record()["steps"]
    assert s1["choices"] == [{"name": "era5 source", "value": "ncar", "by": "default"}]
    assert s2["choices"] == [{"name": "era5 source", "value": "cds", "by": "caller"}]


def test_steps_accumulate_in_order(prep_dir):
    levels(40)
    download("case")
    levels(50)
    assert [(s["n"], s["name"]) for s in read_record()["steps"]] == [(1, "levels"), (2, "download"), (3, "levels")]


def test_sources_are_hashed_and_named_by_basename_only(prep_dir, tmp_path):
    src = tmp_path / "data" / "e5.pl.20210801.grb"
    src.parent.mkdir()
    src.write_bytes(b"grib bytes")
    download("case", files=[str(src)])
    [s] = read_record()["steps"][0]["sources"]
    assert s == {"file": "e5.pl.20210801.grb", "sha256": hashlib.sha256(b"grib bytes").hexdigest()}
    assert str(tmp_path) not in (prep_dir / RECORD_FILE).read_text()


def test_a_missing_source_is_recorded_as_missing_not_skipped(prep_dir):
    download("case", files=["/nowhere/absent.grb"])
    assert read_record()["steps"][0]["sources"] == [{"file": "absent.grb", "sha256": "missing"}]


def test_a_source_given_with_a_trailing_separator_keeps_its_name(prep_dir, tmp_path):
    src = tmp_path / "geog_src"
    src.mkdir()
    download("case", files=[str(src) + os.sep])
    assert read_record()["steps"][0]["sources"] == [{"file": "geog_src", "sha256": "missing"}]


def test_a_failed_step_is_not_recorded(prep_dir):
    @prep_step("fails")
    def fails():
        raise RuntimeError("no data")
    with pytest.raises(RuntimeError):
        fails()
    assert read_record()["steps"] == []


def test_only_rank_zero_records(prep_dir, monkeypatch):
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "3")
    levels(40)
    assert read_record()["steps"] == []
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "0")
    levels(40)
    assert len(read_record()["steps"]) == 1


def test_a_nested_step_is_one_step(prep_dir):
    @prep_step("outer")
    def outer():
        levels(40)
    outer()
    assert [s["name"] for s in read_record()["steps"]] == ["outer"]


def test_a_choice_with_no_parameter_must_say_who_made_it(prep_dir):
    @prep_step("perturb", choices={"perturbation": None})
    def perturb(amplitude=None):
        note_choice("perturbation", "none")
    with pytest.raises(ValueError):
        perturb()

    @prep_step("perturb2", choices={"perturbation": None})
    def perturb2():
        note_choice("perturbation", "none", by="default")
    perturb2()
    assert read_record()["steps"][-1]["choices"] == [{"name": "perturbation", "value": "none", "by": "default"}]


def test_note_outside_a_step_is_an_error():
    with pytest.raises(RuntimeError):
        note_choice("interpolation", "linear")


def test_choice_names_come_from_the_vocabulary():
    with pytest.raises(ValueError):
        @prep_step("bad", choices={"vertical level": "nlev"})
        def bad(nlev):
            pass


def test_the_provenance_file_carries_the_steps_as_lines(prep_dir, tmp_path):
    src = tmp_path / "hrrr.grib2"
    src.write_bytes(b"x")
    levels(40)
    download("case", files=[str(src)])
    lines = Path(write_provenance_file(prep_dir)).read_text().splitlines()
    assert lines[0] == f"erftools commit: {COMMIT}"
    assert "erftools step 1: levels" in lines
    assert "erftools step 1 args: nlev=40 dzbot=50.0 dzstretch_s=1.3 dzstretch_u=1.1" in lines
    assert "erftools step 1 choice vertical levels: 40 (caller)" in lines
    assert "erftools step 1 choice vertical stretching: dzstretch_s=1.3 dzstretch_u=1.1 (default)" in lines
    assert "erftools step 2 choice era5 source: ncar (default)" in lines
    assert f"erftools step 2 source: sha256:{hashlib.sha256(b'x').hexdigest()} hrrr.grib2" in lines


def test_the_json_sidecar_carries_erftools_and_the_steps(prep_dir):
    levels(40)
    rec = json.loads((prep_dir / RECORD_FILE).read_text())
    assert rec["erftools"]["commit"] == COMMIT
    assert rec["steps"][0]["name"] == "levels"


def test_args_that_are_paths_are_written_as_basenames(prep_dir, tmp_path):
    download(str(tmp_path / "cases" / "input_for_Henri"))
    assert read_record()["steps"][0]["args"]["case_file"] == "input_for_Henri"



def test_a_forward_slash_path_is_a_basename_where_the_separator_is_a_backslash(prep_dir, monkeypatch):
    monkeypatch.setattr(preparation.os, "sep", "\\")         # as on Windows, where forward-slash paths and URLs are common too
    download("/data/cases/input_for_Henri", files=["/nowhere/absent.grb/"])
    step = read_record()["steps"][0]
    assert step["args"]["case_file"] == "input_for_Henri"
    assert step["sources"] == [{"file": "absent.grb", "sha256": "missing"}]

def test_no_line_is_blank_and_none_is_a_marker(prep_dir):
    levels(40)
    for ln in Path(write_provenance_file(prep_dir)).read_text().splitlines():
        assert ln.split(":", 1)[1].strip()
        assert not ln.startswith("ERF_PROVENANCE")


def test_reset_starts_a_new_record(prep_dir):
    levels(40)
    preparation.reset()
    assert read_record()["steps"] == []


# --- the arguments a record can hold ---------------------------------------------------------------------------------

def test_datasets_and_arrays_are_described_not_dumped(prep_dir):
    import numpy as np

    class Dataset:
        pass

    @prep_step("big")
    def big(ds, arr, opts=None):
        pass
    big(Dataset(), np.zeros((3, 4)), opts={"a": 1})
    args = read_record()["steps"][0]["args"]
    assert args == {"ds": "<Dataset>", "arr": "<ndarray 3x4>", "opts": "<dict>"}


def test_a_method_step_does_not_record_self(prep_dir):
    class Reader:
        @prep_step("read", choices={"hrrr subset": "subset"})
        def __init__(self, when, subset=False):
            self.when = when
    Reader("2021-08-01T00")
    step = read_record()["steps"][0]
    assert step["args"] == {"when": "2021-08-01T00", "subset": False}


def test_a_choice_naming_a_missing_parameter_is_an_error():
    with pytest.raises(ValueError):
        @prep_step("typo", choices={"vertical levels": "nlevs"})
        def typo(nlev):
            pass


# --- the erftools steps that are instrumented ------------------------------------------------------------------------

EXPECTED_STEPS = {
    "erftools.preprocessing.workflows:run_era5": ("era5_to_erf", {"era5 source", "time series", "projection", "domain margins",
                                                  "vertical levels", "interpolation", "perturbation"}),
    "erftools.preprocessing.workflows:run_gfs": ("gfs_to_erf", {"gfs product", "time series", "projection", "domain margins",
                                                 "vertical levels", "interpolation", "perturbation"}),
    "erftools.wrf.real:get_zlevels_auto": ("vertical_levels", {"vertical levels", "vertical stretching", "model top"}),
    "erftools.preprocessing.terrain_remap:smooth_121": ("terrain_smoothing", {"terrain smoothing"}),
    "erftools.preprocessing.terrain_remap:remap_snapshot": ("hrrr_terrain_remap", {"terrain mapping", "vertical levels",
                                                            "model top", "interpolation", "perturbation"}),
    "erftools.preprocessing.noahmp_input:add_noahmp_land_state": ("noahmp_land_state", {"snow method", "soil fallback",
                                                                  "soil layers", "interpolation"}),
    "erftools.geog.pipeline:run": ("erf_geog", {"land-use source", "interpolation", "terrain smoothing"}),
    "erftools.preprocessing.hrrr:NativeHRRR.__init__": ("hrrr_read", {"hrrr subset"}),
}


@pytest.mark.parametrize("target", sorted(EXPECTED_STEPS))
def test_each_preparation_step_is_instrumented_with_its_choices(target):
    import importlib
    mod, attr = target.split(":")
    obj = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    name, choices = EXPECTED_STEPS[target]
    assert obj.__prep_step__["name"] == name
    assert set(obj.__prep_step__["choices"]) == choices


def test_get_zlevels_auto_records_levels_stretching_and_top(prep_dir):
    from erftools.wrf.real import get_zlevels_auto
    get_zlevels_auto(50, dzstretch_s=1.2)
    [step] = read_record()["steps"]
    c = {x["name"]: x for x in step["choices"]}
    assert c["vertical levels"] == {"name": "vertical levels", "value": "50", "by": "caller"}
    assert c["vertical stretching"]["by"] == "caller" and "dzstretch_s=1.2" in c["vertical stretching"]["value"]
    assert c["model top"] == {"name": "model top", "value": "5000.0", "by": "default"}


def test_smooth_121_records_its_passes(prep_dir):
    import numpy as np
    from erftools.preprocessing.terrain_remap import smooth_121
    smooth_121(np.ones((5, 5)), passes=2)
    [step] = read_record()["steps"]
    assert step["choices"] == [{"name": "terrain smoothing", "value": "1-2-1, 2 passes", "by": "caller"}]


def test_run_era5_records_the_resolved_source_and_hashes_every_file(prep_dir, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from erftools.preprocessing import workflows
    monkeypatch.chdir(tmp_path)
    (tmp_path / "case").write_text("year: 2021\nmonth: 8\nday: 21\ntime: 00:00\narea: 45, -80, 35, -65\n")

    def named(kind):
        return lambda dt: f"era5_{kind}_{dt}.grib"

    def write(names):
        def dl(*a, **k):
            for n in names:
                Path(n).write_bytes(n.encode())
        return dl
    fake = SimpleNamespace(case_time=lambda case: "T0", generate_timestamps=None,
                           name_3d=named("3d"), surface_name=named("surf"),
                           download_3d=write(["era5_3d_T0.grib"]), download_surface=write(["era5_surf_T0.grib"]),
                           download_3d_series=None, download_surface_series=None,
                           read_3d=lambda f, lc: None, read_surface=lambda f, lc: None)
    monkeypatch.setattr(workflows, "_era5", lambda source: fake)
    monkeypatch.setattr(workflows, "have_cds_credentials", lambda: False)
    monkeypatch.setattr(workflows, "create_lcc_mapping", lambda area: None)
    workflows.run_era5("case", write_map=False)
    [step] = read_record()["steps"]
    c = {x["name"]: x for x in step["choices"]}
    assert c["era5 source"] == {"name": "era5 source", "value": "ncar", "by": "default"}
    assert c["time series"] == {"name": "time series", "value": "forecast_hours=None interval_hours=None", "by": "default"}
    assert c["perturbation"] == {"name": "perturbation", "value": "none", "by": "default"}
    assert c["vertical levels"]["value"] == "ERA5's 37 pressure levels, less any dropped, plus a surface level"
    assert c["interpolation"]["value"] == ("bilinear in latitude and longitude onto the ERF columns, on the source pressure "
                                           "levels; surface BC from sea points, nearest point inland")
    assert sorted(s["file"] for s in step["sources"]) == ["era5_3d_T0.grib", "era5_surf_T0.grib"]
    assert all(len(s["sha256"]) == 64 for s in step["sources"])


def test_datetimes_are_recorded_as_iso_times(prep_dir):
    from datetime import datetime

    @prep_step("when")
    def when(t):
        pass
    when(datetime(2021, 8, 1, 12))
    assert read_record()["steps"][0]["args"] == {"t": "2021-08-01T12:00:00"}


def test_the_case_commands_start_a_new_record(prep_dir, monkeypatch, tmp_path):
    from erftools.preprocessing import cli, workflows
    levels(40)
    (tmp_path / "case").write_text("year: 2021\nmonth: 8\nday: 21\ntime: 00:00\narea: 45, -80, 35, -65\n")
    called = []
    monkeypatch.setattr(workflows, "run_era5", lambda *a, **k: called.append("era5"))
    monkeypatch.setattr(workflows, "run_gfs", lambda *a, **k: called.append("gfs"))
    cli.era5_main([str(tmp_path / "case")])
    assert called == ["era5"] and read_record()["steps"] == []
    levels(40)
    cli.gfs_main([str(tmp_path / "case")])
    assert called == ["era5", "gfs"] and read_record()["steps"] == []


def test_the_test_suite_records_nowhere_near_the_checkout():
    import os
    assert os.environ["ERFTOOLS_PREPARATION_DIR"] != os.getcwd()


# --- a forgotten reset() shows in job_info ----------------------------------------------------------------------------

def test_the_record_and_each_step_carry_utc_times(prep_dir):
    import re
    preparation.reset()
    levels(40)
    rec = read_record()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", rec["started"])
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", rec["steps"][0]["utc"])


def test_the_first_step_line_says_when_the_record_started_and_how_many_steps(prep_dir):
    preparation.reset()
    levels(40)
    download("case")
    lines = preparation.record_lines()
    started = read_record()["started"]
    assert lines[0] == f"erftools record started {started}; 2 steps"


def test_a_record_without_a_start_says_so(prep_dir):
    levels(40)  # no reset(): a record begun by its first step
    assert preparation.record_lines()[0].startswith("erftools record started ")


def test_steps_naming_more_than_one_case_are_flagged(prep_dir):
    preparation.reset()
    download("case_a")
    download("case_b")
    lines = preparation.record_lines()
    assert "erftools record warning: the steps name more than one case (case_file: case_a, case_b)" in lines


def test_one_case_gives_no_warning(prep_dir):
    preparation.reset()
    download("case_a")
    levels(40)
    download("case_a")
    assert not any("warning" in ln for ln in preparation.record_lines())


def test_reset_stamps_the_start_before_any_step(prep_dir):
    preparation.reset()
    rec = read_record()
    assert rec["steps"] == [] and rec["started"].endswith("Z")


# --- the run register reads one digest per step (sources_digest, sources_count) ---------------------------------------

def test_each_step_carries_a_digest_of_its_sources_as_the_register_computes_it(prep_dir, tmp_path):
    a, b = tmp_path / "b_file.grb", tmp_path / "a_file.grb"
    a.write_bytes(b"B")
    b.write_bytes(b"A")
    download("case", files=[str(a), str(b), "/nowhere/c_file.grb"])
    step = read_record()["steps"][0]
    lines = "".join(f"{s} {f}\n" for f, s in sorted([("a_file.grb", hashlib.sha256(b"A").hexdigest()),
                                                       ("b_file.grb", hashlib.sha256(b"B").hexdigest()),
                                                       ("c_file.grb", "missing")]))
    assert step["sources_count"] == 3
    assert step["sources_digest"] == hashlib.sha256(lines.encode()).hexdigest()


def test_a_step_without_sources_has_the_digest_of_nothing(prep_dir):
    levels(40)
    step = read_record()["steps"][0]
    assert step["sources_count"] == 0 and step["sources_digest"] == hashlib.sha256(b"").hexdigest()


def test_the_digest_definition_is_written_in_the_module():
    assert '"<sha256> <basename>\\n"' in preparation.__doc__
    assert "sorted by basename" in preparation.__doc__


def test_the_digest_does_not_depend_on_the_order_of_same_named_sources(prep_dir):
    s1 = [{"file": "x.grb", "sha256": "b" * 64}, {"file": "x.grb", "sha256": "a" * 64}]
    assert preparation.sources_digest(s1) == preparation.sources_digest(list(reversed(s1)))


def test_a_passed_in_hash_is_normalised_or_refused(prep_dir):
    @prep_step("geogish")
    def geogish(h):
        note_source("/data/modis/", sha256=h)
    geogish("sha256:" + "AB" * 32)
    assert read_record()["steps"][0]["sources"] == [{"file": "modis", "sha256": "ab" * 32}]
    with pytest.raises(ValueError):
        geogish("not-a-hash")
