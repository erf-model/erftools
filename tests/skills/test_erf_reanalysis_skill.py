"""Tests of the agent skill skills/erf-reanalysis-data: its format (the Agent Skills spec), that
every command, option and file it names exists, and its availability-check script.

- ERF_HOME=<an ERF checkout> also checks that every erf.* input it names is in ERF.
- ERFTOOLS_NETWORK_TESTS=1 also asks the archives.

    python tests/skills/test_erf_reanalysis_skill.py
"""
import contextlib
import importlib.util
import io
import os
import re
import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills" / "erf-reanalysis-data"
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "check_data_availability", SKILL / "scripts" / "check_data_availability.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

NETWORK = os.environ.get("ERFTOOLS_NETWORK_TESTS") == "1"
ERF_HOME = os.environ.get("ERF_HOME", "")


def frontmatter(text):
    """The SKILL.md frontmatter as {key: value}, with folded (>) values joined."""
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert m, "SKILL.md has no frontmatter"
    out, key = {}, None
    for line in m.group(1).splitlines():
        if line and not line.startswith(" "):
            key, _, value = line.partition(":")
            out[key] = value.strip()
        elif key:
            out[key] = (out[key] + " " + line.strip()).strip()
    for k, v in out.items():
        if v.startswith(">"):
            out[k] = v[1:].lstrip("-").strip()
    return out


def skill_texts():
    return {p: p.read_text() for p in sorted(SKILL.rglob("*.md"))}


def code_snippets(text):
    """The commands the text gives: each line of a fenced code block, and each inline code
    span."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            out.append(line.split("#", 1)[0])
        else:
            out += re.findall(r"`([^`]+)`", line)
    return out


class TestFormat(unittest.TestCase):
    def test_frontmatter(self):
        fm = frontmatter((SKILL / "SKILL.md").read_text())
        self.assertEqual(fm["name"], SKILL.name)                  # matches the directory
        self.assertRegex(fm["name"], r"^[a-z0-9]+(-[a-z0-9]+)*$")
        self.assertLessEqual(len(fm["name"]), 64)
        self.assertTrue(0 < len(fm["description"]) <= 1024)
        self.assertLessEqual(len(fm["compatibility"]), 500)

    def test_length(self):
        self.assertLess(len((SKILL / "SKILL.md").read_text().splitlines()), 500)

    def test_links_exist(self):
        for path, text in skill_texts().items():
            for target in re.findall(r"\]\(([^)#]+)\)", text):
                if "://" in target:
                    continue
                self.assertTrue((path.parent / target).exists(), f"{path.name}: {target}")

    def test_no_client_specific_paths(self):
        """Portable: no Claude-only skill paths or variables."""
        for path, text in skill_texts().items():
            self.assertNotIn(".claude/skills", text, path.name)
            self.assertNotIn("${CLAUDE_SKILL_DIR}", text, path.name)


class TestNamesExist(unittest.TestCase):
    """Every command and option the skill names is one erftools has."""

    def options(self, parser):
        return {s for a in parser._actions for s in a.option_strings}

    def test_command_options(self):
        from erftools.preprocessing.cli import era5_parser, gfs_parser
        parsers = {"era5_to_erf": era5_parser(), "gfs_to_erf": gfs_parser(),
                   "check_data_availability.py": check_parser()}
        for path, text in skill_texts().items():
            for line in code_snippets(text):
                for cmd, parser in parsers.items():
                    if cmd not in line:
                        continue
                    have = self.options(parser)
                    for opt in re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", line.split(cmd, 1)[1]):
                        self.assertIn(opt, have, f"{path.name}: {cmd} {opt}")

    def test_sources_and_products(self):
        from erftools.preprocessing.cli import era5_parser, gfs_parser
        src = next(a for a in era5_parser()._actions if "--source" in a.option_strings)
        prod = next(a for a in gfs_parser()._actions if "--product" in a.option_strings)
        text = "\n".join(skill_texts().values())
        for value in re.findall(r"--source (\w+)", text):
            self.assertIn(value, src.choices)
        for value in re.findall(r"--product (\w+)", text):
            self.assertIn(value, prod.choices)
        for value in re.findall(r"check_data_availability\.py ([\w-]+|<)", text):
            if value != "<":
                self.assertIn(value, check.SOURCES)

    def test_erftools_names(self):
        hrrr = (ROOT / "erftools" / "preprocessing" / "hrrr.py").read_text()   # needs herbie to import
        for name in ("class NativeHRRR", "def to_wrfinput", "def to_wrfbdy", "subset=False", "def native_search"):
            self.assertIn(name, hrrr)
        self.assertIn("NativeHRRR(start_date, subset=True)", (SKILL / "SKILL.md").read_text())
        for f in ("notebooks/generate_inputs_from_hrrr.ipynb", "notebooks/era5/input_for_Laura",
                  "notebooks/gfs/input_for_Laura", "LICENSE.md", "copyright.txt"):
            self.assertTrue((ROOT / f).exists(), f)

    def test_output_names(self):
        """The output folders and file names the skill gives are the ones erftools writes."""
        from erftools.preprocessing import workflows
        text = "\n".join(skill_texts().values())
        source = Path(workflows.__file__).read_text()
        source += (ROOT / "erftools/preprocessing/gfs/ReadGFSDataAndWriteERF_IC.py").read_text()
        for name in ("Output/domain_extents.txt", "Output/ERA5Data_3D", "Output/ERA5Data_Surface",
                     "Output/GFSData_3D"):
            self.assertIn(name, text)
            self.assertIn(name, source)

    @unittest.skipUnless(ERF_HOME, "set ERF_HOME to an ERF checkout")
    def test_erf_inputs_exist(self):
        """Every erf.* input in the skill is read by ERF's source or named in its docs."""
        erf = Path(ERF_HOME)
        corpus = "\n".join(p.read_text(errors="ignore")
                           for d in ("Source", "Docs/sphinx_doc")
                           for p in (erf / d).rglob("*") if p.suffix in (".cpp", ".H", ".rst"))
        names = set()
        for text in skill_texts().values():
            names |= set(re.findall(r"\berf\.((?:custom_binary\.|hurricane_tracker\.)?[a-z_0-9]+)",
                                    text))
        names -= {"py"}
        for n in sorted(names):
            leaf = n.split(".")[-1]
            self.assertIn(leaf, corpus, f"erf.{n}")
        for tool in ("Exec/Tools/erfdomainadvisor.py", "Exec/Tools/check_erf_inputs.py",
                     "Exec/RegTests/MetGrid/inputs_metgrid_slm",
                     "Exec/CanonicalTests/Hurricanes/InputFiles/Katrina/"
                     "inputs_Katrina_ERA5_CustomBinary",
                     "Docs/sphinx_doc/Hurricanes.rst"):
            self.assertTrue((erf / tool).exists(), tool)


def check_parser():
    """The availability script's argument parser, built by running its --help."""
    import argparse
    holder = {}
    real = argparse.ArgumentParser.parse_args

    def grab(self, *a, **k):
        holder["p"] = self
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = grab
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                check.main([])
            except SystemExit:
                pass
    finally:
        argparse.ArgumentParser.parse_args = real
    return holder["p"]


class TestAvailabilityScript(unittest.TestCase):
    T = datetime(2020, 8, 26, 0)

    def test_urls_match_erftools(self):
        from erftools.preprocessing.era5.pressure_sources import ncar_pressure_file
        from erftools.preprocessing.era5.surface_sources import NCAR_URLS
        from erftools.preprocessing.gfs import Download_GFSData as g
        self.assertEqual(check.url_for("era5-ncar", self.T),
                         f"{NCAR_URLS[1]}/{ncar_pressure_file('t', self.T)}")
        case = {"year": ["2020"], "month": ["08"], "day": ["26"], "time": ["00:00"]}
        self.assertEqual(check.url_for("gfs", self.T), g.construct_url_filename(case)[0])
        self.assertEqual(check.url_for("gfs-final", self.T),
                         g.construct_url_filename(case, "final")[0])
        self.assertEqual(check.url_for("gfs", self.T, 24),
                         g.generate_urls_for_24_hours(case)[0][8])

    def test_times(self):
        days = check.wanted("era5-ncar", self.T, 48, 3)
        self.assertEqual([d.split()[0] for d, _ in days], ["2020-08-26", "2020-08-27", "2020-08-28"])
        self.assertIn("holds 00, 03, 06, 09, 12, 15, 18, 21 UTC", days[0][0])   # one file a day
        self.assertIn("holds 00 UTC", days[2][0])
        self.assertEqual(len(check.wanted("gfs", self.T, 120)), 41)
        self.assertEqual(len(check.wanted("gfs-final", self.T, 24)), 5)
        self.assertEqual(len(check.wanted("hrrr", self.T, 6)), 7)
        with self.assertRaises(ValueError):
            check.wanted("gfs", datetime(2020, 8, 26, 3))
        with self.assertRaises(ValueError):
            check.wanted("gfs-final", self.T, 12, 3)

    def test_parse_time(self):
        for text in ("2020-08-26T00", "2020-08-26T00:00", "2020-08-26 00:00", "2020082600"):
            self.assertEqual(check.parse_time(text), self.T)
        with self.assertRaises(Exception):
            check.parse_time("2020-08-26T00:30")

    def test_cds_probe(self):
        """era5-cds only asks whether the CDS answers: any HTTP status is an answer."""
        import urllib.error
        from unittest import mock
        err = urllib.error.HTTPError(check.CDS_PROBE, 401, "no key", {}, None)
        with mock.patch.object(check.urllib.request, "urlopen", side_effect=err):
            self.assertTrue(check.cds_reachable())
        with mock.patch.object(check.urllib.request, "urlopen",
                               side_effect=urllib.error.URLError("Name or service not known")):
            self.assertFalse(check.cds_reachable())
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(check.main(["era5-cds", "2026-11-30T00"]), 2)
        self.assertIn("CANNOT BE REACHED", out.getvalue())

    @unittest.skipUnless(NETWORK, "set ERFTOOLS_NETWORK_TESTS=1")
    def test_archives(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(check.main(["gfs", "2020-08-26T00", "--hours", "3"]), 0)
            self.assertEqual(check.main(["hrrr", "2014-07-30T17", "--hours", "1"]), 1)
            self.assertEqual(check.main(["era5-ncar", "--latest"]), 0)
        self.assertIn("MISSING  2014-07-30 17Z", out.getvalue())
        self.assertGreater(check.latest_era5_ncar(), datetime(2026, 1, 1))


if __name__ == "__main__":
    unittest.main()
