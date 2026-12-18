"""erftools records which erftools built a run's inputs or forcing, in a small file beside them that ERF copies into
every job_info through erf.job_info_extra.

The commit comes from erftools' own install record (direct_url.json): a git install names it there, and a directory
install of a git checkout is read with git. Anything else records the version and says "erftools: not recorded".
"""
import json
import os
import subprocess
import sys
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

from erftools import provenance
from erftools.provenance import PROVENANCE_FILE, erftools_provenance, provenance_lines, write_provenance_file

COMMIT = "eec83ec4" + "0" * 32


def fake_dist(tmp_path, version="0.1.1", direct_url=None):
    """An installed erftools as importlib.metadata sees it: a dist-info directory with METADATA and, for a URL or
    directory install, direct_url.json."""
    d = tmp_path / f"erftools-{version}.dist-info"
    d.mkdir()
    (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: erftools\nVersion: {version}\n")
    if direct_url is not None:
        (d / "direct_url.json").write_text(json.dumps(direct_url))
    return PathDistribution(d)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def checkout(tmp_path):
    repo = tmp_path / "erftools_src"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "README.md").write_text("erftools\n")
    git(repo, "add", "README.md")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "-m", "init")
    return repo


def test_git_install_records_the_commit_from_direct_url(tmp_path):
    dist = fake_dist(tmp_path, direct_url={
        "url": "https://github.com/erf-model/erftools",
        "vcs_info": {"vcs": "git", "commit_id": COMMIT, "requested_revision": "main"}})
    p = erftools_provenance(dist)
    assert p == {"commit": COMMIT, "version": "0.1.1", "tree": "clean",
                 "source": "git+https://github.com/erf-model/erftools@main"}
    assert provenance_lines(p) == [f"erftools commit: {COMMIT}", "erftools version: 0.1.1", "erftools tree: clean",
                                   "erftools source: git+https://github.com/erf-model/erftools@main"]


def test_git_install_without_a_requested_revision_names_the_default_branch_url(tmp_path):
    dist = fake_dist(tmp_path, direct_url={"url": "https://github.com/erf-model/erftools",
                                           "vcs_info": {"vcs": "git", "commit_id": COMMIT}})
    assert erftools_provenance(dist)["source"] == "git+https://github.com/erf-model/erftools"


def test_directory_install_of_a_clean_checkout_reads_the_commit_with_git(tmp_path):
    repo = checkout(tmp_path)
    dist = fake_dist(tmp_path, direct_url={"url": repo.as_uri(), "dir_info": {"editable": True}})
    p = erftools_provenance(dist)
    assert p["commit"] == git(repo, "rev-parse", "HEAD")
    assert p["tree"] == "clean"
    assert p["source"] == "local checkout (editable install)"


def test_directory_install_with_a_modified_tracked_file_is_dirty(tmp_path):
    repo = checkout(tmp_path)
    (repo / "README.md").write_text("changed\n")
    dist = fake_dist(tmp_path, direct_url={"url": repo.as_uri(), "dir_info": {"editable": True}})
    p = erftools_provenance(dist)
    assert p["commit"] == git(repo, "rev-parse", "HEAD")
    assert p["tree"] == "dirty"


def test_non_editable_directory_install_is_not_recorded_even_from_a_checkout(tmp_path):
    # pip install . copied the code at install time; the checkout may have moved since, so its HEAD would be a guess
    repo = checkout(tmp_path)
    dist = fake_dist(tmp_path, direct_url={"url": repo.as_uri(), "dir_info": {}})
    (repo / "README.md").write_text("moved on\n")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "-am", "later")
    assert provenance_lines(erftools_provenance(dist)) == ["erftools: not recorded", "erftools version: 0.1.1"]


def test_credentials_in_the_git_url_are_not_recorded(tmp_path):
    dist = fake_dist(tmp_path, direct_url={
        "url": "https://user:TOKEN@github.com:443/erf-model/erftools",
        "vcs_info": {"vcs": "git", "commit_id": COMMIT, "requested_revision": "main"}})
    p = erftools_provenance(dist)
    assert p["source"] == "git+https://github.com:443/erf-model/erftools@main"
    assert not any("TOKEN" in ln or "user" in ln for ln in provenance_lines(p))


def test_untracked_files_alone_leave_the_tree_clean(tmp_path):
    # an editable install leaves erftools.egg-info and __pycache__ in the checkout; those are not changes to the code
    repo = checkout(tmp_path)
    (repo / "erftools.egg-info").mkdir()
    (repo / "erftools.egg-info" / "PKG-INFO").write_text("Name: erftools\n")  # git status lists files, not empty dirs
    assert git(repo, "status", "--porcelain")  # untracked, as an editable install leaves it
    dist = fake_dist(tmp_path, direct_url={"url": repo.as_uri(), "dir_info": {"editable": True}})
    assert erftools_provenance(dist)["tree"] == "clean"


def test_directory_install_that_is_not_a_git_checkout_is_not_recorded(tmp_path):
    src = tmp_path / "unpacked"
    src.mkdir()
    dist = fake_dist(tmp_path, direct_url={"url": src.as_uri(), "dir_info": {}})
    p = erftools_provenance(dist)
    assert p["commit"] is None
    assert provenance_lines(p) == ["erftools: not recorded", "erftools version: 0.1.1"]


def test_wheel_install_records_the_version_only(tmp_path):
    p = erftools_provenance(fake_dist(tmp_path, version="0.2.0"))
    assert provenance_lines(p) == ["erftools: not recorded", "erftools version: 0.2.0"]


def test_archive_url_install_records_the_version_only(tmp_path):
    dist = fake_dist(tmp_path, direct_url={"url": "https://example.org/erftools-0.1.1.tar.gz", "archive_info": {}})
    assert provenance_lines(erftools_provenance(dist))[0] == "erftools: not recorded"


def test_unreadable_direct_url_is_not_recorded_not_an_error(tmp_path):
    dist = fake_dist(tmp_path)
    (Path(dist._path) / "direct_url.json").write_text("{not json")
    assert provenance_lines(erftools_provenance(dist))[0] == "erftools: not recorded"


def test_no_install_record_at_all_is_not_recorded(monkeypatch):
    monkeypatch.setattr(provenance, "_distribution", lambda: None)
    assert provenance_lines(erftools_provenance()) == ["erftools: not recorded", "erftools version: unknown"]


def test_commit_must_be_a_full_hex_hash(tmp_path):
    dist = fake_dist(tmp_path, direct_url={"url": "https://github.com/erf-model/erftools",
                                           "vcs_info": {"vcs": "git", "commit_id": "main\nERF_PROVENANCE_BEGIN"}})
    assert provenance_lines(erftools_provenance(dist))[0] == "erftools: not recorded"


def test_file_has_no_provenance_marker_and_no_blank_field(tmp_path):
    for p in ({"commit": COMMIT, "version": "0.1.1", "tree": "clean", "source": "git+https://x"},
              {"commit": None, "version": "0.1.1", "tree": None, "source": None}):
        path = write_provenance_file(tmp_path, p)
        lines = Path(path).read_text().splitlines()
        assert lines and all(":" in ln and ln.split(":", 1)[1].strip() for ln in lines)
        assert not any(ln.startswith("ERF_PROVENANCE") for ln in lines)


def test_write_provenance_file_goes_beside_the_inputs_and_replaces_an_old_one(tmp_path):
    (tmp_path / PROVENANCE_FILE).write_text("erftools commit: old\n")
    p = {"commit": COMMIT, "version": "0.1.1", "tree": "clean", "source": "git+https://x"}
    path = write_provenance_file(tmp_path, p)
    assert path == str(tmp_path / PROVENANCE_FILE)
    assert Path(path).read_text().splitlines()[0] == f"erftools commit: {COMMIT}"
    assert sorted(os.listdir(tmp_path)) == [PROVENANCE_FILE]  # no temporary file left behind


# --- the inputs erftools writes name the file -------------------------------------------------------------------------

def minimal_inputs(tmp_path, *extra):
    """ERFInputs read from a small deck, as a user or wrf_namelist_to_erf gives it."""
    from erftools.inputs import ERFInputs
    deck = tmp_path / "deck_in"
    deck.write_text("\n".join(["max_step = 2", "amr.n_cell = 4 4 4", "geometry.prob_extent = 1 1 1",
                               "geometry.is_periodic = 1 1 0", "zlo.type = SlipWall", "zhi.type = SlipWall", *extra]) + "\n")
    return ERFInputs(str(deck))


def fixed(monkeypatch):
    monkeypatch.setattr(provenance, "erftools_provenance",
                        lambda dist=None: {"commit": COMMIT, "version": "0.1.1", "tree": "clean", "source": "git+https://x"})


def test_erfinputs_write_puts_the_file_beside_the_inputs_and_names_it(tmp_path, monkeypatch):
    fixed(monkeypatch)
    minimal_inputs(tmp_path).write(str(tmp_path / "inputs"))
    text = (tmp_path / "inputs").read_text()
    assert [ln for ln in text.splitlines() if ln.startswith("erf.job_info_extra")] == \
        [f"erf.job_info_extra = {PROVENANCE_FILE}"]
    assert (tmp_path / PROVENANCE_FILE).read_text().splitlines()[0] == f"erftools commit: {COMMIT}"


def test_erfinputs_write_to_stdout_writes_no_file(tmp_path, monkeypatch, capsys):
    fixed(monkeypatch)
    monkeypatch.chdir(tmp_path)
    minimal_inputs(tmp_path).write()
    assert "job_info_extra" not in capsys.readouterr().out
    assert not (tmp_path / PROVENANCE_FILE).exists()


def test_erfinputs_keeps_a_workflow_job_info_extra_and_warns(tmp_path, monkeypatch):
    fixed(monkeypatch)
    with pytest.warns(UserWarning, match=PROVENANCE_FILE):
        minimal_inputs(tmp_path, "erf.job_info_extra = workflow.txt").write(str(tmp_path / "inputs"))
    lines = [ln for ln in (tmp_path / "inputs").read_text().splitlines() if ln.startswith("erf.job_info_extra")]
    assert lines == ["erf.job_info_extra = workflow.txt"]
    assert (tmp_path / PROVENANCE_FILE).exists()


# --- an inputs file written by hand or by a skill ---------------------------------------------------------------------

def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "erftools.provenance", *args], capture_output=True, text=True)


def test_cli_adds_the_line_once_to_an_existing_inputs_file(tmp_path):
    inp = tmp_path / "inputs"
    inp.write_text("max_step = 2\n")
    for _ in range(2):
        r = run_cli(str(inp))
        assert r.returncode == 0, r.stderr
    assert inp.read_text().count("erf.job_info_extra") == 1
    assert inp.read_text().endswith(f"erf.job_info_extra = {PROVENANCE_FILE}\n")
    first = (tmp_path / PROVENANCE_FILE).read_text().splitlines()[0]
    assert first.startswith("erftools commit: ") or first == "erftools: not recorded"


def test_cli_leaves_another_job_info_extra_and_fails(tmp_path):
    inp = tmp_path / "inputs"
    inp.write_text("erf.job_info_extra = workflow.txt\n")
    r = run_cli(str(inp))
    assert r.returncode == 2 and PROVENANCE_FILE in r.stderr
    assert inp.read_text() == "erf.job_info_extra = workflow.txt\n"



def test_cli_takes_the_file_spelled_with_dot_slash_as_its_own(tmp_path):
    inp = tmp_path / "inputs"
    inp.write_text(f"erf.job_info_extra = ./{PROVENANCE_FILE}\n")
    r = run_cli(str(inp))
    assert r.returncode == 0, r.stderr
    assert inp.read_text() == f"erf.job_info_extra = ./{PROVENANCE_FILE}\n"


def test_cli_names_the_job_info_extra_that_conflicts(tmp_path):
    inp = tmp_path / "inputs"
    inp.write_text(f"erf.job_info_extra = {PROVENANCE_FILE}\nerf.job_info_extra = workflow.txt\n")
    r = run_cli(str(inp))
    assert r.returncode == 2 and "erf.job_info_extra = workflow.txt;" in r.stderr, r.stderr


def test_the_inputs_line_takes_equivalent_spellings_of_the_file_as_its_own(tmp_path, monkeypatch, recwarn):
    fixed(monkeypatch)
    for existing in (f"./{PROVENANCE_FILE}", str(tmp_path / PROVENANCE_FILE), f"{tmp_path}/./{PROVENANCE_FILE}"):
        assert provenance.job_info_extra_line(existing, str(tmp_path)) == f"erf.job_info_extra = {PROVENANCE_FILE}", existing
    assert not [w for w in recwarn if PROVENANCE_FILE in str(w.message)]
    with pytest.warns(UserWarning, match="other/erftools_provenance.txt"):
        assert provenance.job_info_extra_line("other/erftools_provenance.txt", str(tmp_path)) == \
            "erf.job_info_extra = other/erftools_provenance.txt"



def test_an_absolute_path_counts_when_the_file_is_written_to_a_relative_directory(tmp_path, monkeypatch, recwarn):
    fixed(monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert provenance.job_info_extra_line(str(tmp_path / PROVENANCE_FILE), ".") == f"erf.job_info_extra = {PROVENANCE_FILE}"
    assert not [w for w in recwarn if PROVENANCE_FILE in str(w.message)]

# --- the forcing erftools writes gets the file too ----------------------------------------------------------------------

def test_domain_extents_file_gets_the_provenance_file_beside_it(tmp_path, monkeypatch):
    import numpy as np
    from erftools.preprocessing.erf_grid import find_erf_domain_extents
    fixed(monkeypatch)
    nx = ny = 40
    x, y = np.meshgrid(np.linspace(0, 2e6, ny), np.linspace(0, 2e6, nx))
    find_erf_domain_extents(x, y, nx, ny, extents_file=str(tmp_path / "forcing" / "domain_extents.txt"))
    assert (tmp_path / "forcing" / PROVENANCE_FILE).read_text().splitlines()[0] == f"erftools commit: {COMMIT}"
