"""Which erftools built a run's inputs or forcing, for the run's job_info.

erftools writes ``erftools_provenance.txt`` beside the inputs and forcing it writes, and the inputs name it with
``erf.job_info_extra``, so ERF copies it into every ``job_info`` the run writes (the "Workflow Information" section).
The file holds ``key: value`` lines::

    erftools commit: <40-hex commit>
    erftools version: 0.1.1
    erftools tree: clean
    erftools source: git+https://github.com/erf-model/erftools@main

The commit is read from erftools' own install record, never guessed:

* a git install (``pip install git+https://...``) names the commit in ``direct_url.json``; pip built it from a fresh
  clone at that commit, so the tree is clean;
* an editable install (``pip install -e .``) of a git checkout runs the checkout's code, so it is read with ``git``:
  the commit of ``HEAD``, and ``dirty`` if a tracked file differs from it (untracked files, such as
  ``erftools.egg-info``, are not changes to the code);
* anything else (a wheel, an archive, a plain ``pip install .``, whose copied code the checkout may since have moved
  past) gives the package version and the line ``erftools: not recorded``. The field is never left blank.

Credentials in an install URL (``https://user:token@...``) are never written.

For an inputs file written by hand or by an agent skill, ``python -m erftools.provenance <inputs>`` writes the file
beside it and adds the ``erf.job_info_extra`` line once.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings
from importlib import metadata
from urllib.parse import unquote, urlparse

PROVENANCE_FILE = "erftools_provenance.txt"
NOT_RECORDED = "erftools: not recorded"
_HEX40 = re.compile(r"[0-9a-f]{40}")


def _distribution():
    try:
        return metadata.distribution("erftools")
    except metadata.PackageNotFoundError:
        return None


def _git(path, *args):
    try:
        r = subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _commit_or_none(value):
    value = (value or "").strip().lower()
    return value if _HEX40.fullmatch(value) else None


def erftools_provenance(dist=None):
    """{"commit", "version", "tree", "source"} for the installed erftools (or for ``dist``, an
    importlib.metadata Distribution). ``commit`` is None when the install record does not give one."""
    dist = dist if dist is not None else _distribution()
    rec = {"commit": None, "version": "unknown", "tree": None, "source": None}
    if dist is None:
        return rec
    rec["version"] = dist.version or "unknown"
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "null")
    except (ValueError, OSError):
        direct = None
    if not isinstance(direct, dict):
        return rec
    url = direct.get("url", "")
    vcs = direct.get("vcs_info")
    if isinstance(vcs, dict) and vcs.get("vcs") == "git":
        commit = _commit_or_none(vcs.get("commit_id"))
        if commit:
            rev = vcs.get("requested_revision")
            rec.update(commit=commit, tree="clean", source=f"git+{_without_credentials(url)}" + (f"@{rev}" if rev else ""))
        return rec
    dir_info = direct.get("dir_info")
    parsed = urlparse(url)
    # Only an editable install runs the checkout's own code. A plain directory install copied the code when it was
    # installed, and the checkout may have moved since: its HEAD now would be a guess, so nothing is recorded.
    if isinstance(dir_info, dict) and dir_info.get("editable") and parsed.scheme == "file":
        path = unquote(parsed.path)
        commit = _commit_or_none(_git(path, "rev-parse", "HEAD"))
        if commit:
            status = _git(path, "status", "--porcelain", "--untracked-files=no")
            tree = "unknown" if status is None else ("dirty" if status else "clean")
            rec.update(commit=commit, tree=tree, source="local checkout (editable install)")
    return rec


def _without_credentials(url):
    """The URL with any user:password@ removed, so a token in the install URL never reaches job_info."""
    parsed = urlparse(url)
    if parsed.username is None and parsed.password is None:
        return url
    host = parsed.hostname or ""
    if ":" in host:  # an IPv6 address
        host = f"[{host}]"
    netloc = host + (f":{parsed.port}" if parsed.port else "")
    return parsed._replace(netloc=netloc).geturl()


def provenance_lines(rec):
    """The file's lines for a record from erftools_provenance()."""
    if not rec.get("commit"):
        return [NOT_RECORDED, f"erftools version: {rec.get('version') or 'unknown'}"]
    lines = [f"erftools commit: {rec['commit']}", f"erftools version: {rec.get('version') or 'unknown'}",
             f"erftools tree: {rec.get('tree') or 'unknown'}"]
    if rec.get("source"):
        lines.append(f"erftools source: {rec['source']}")
    return lines


def write_provenance_file(directory, rec=None, extra_lines=()):
    """Write PROVENANCE_FILE in ``directory``, whole and then renamed (ranks writing at once leave one complete file,
    and an older one is replaced): erftools' commit lines, then the preparation record's steps
    (erftools.preparation), then ``extra_lines`` (``key: value`` lines, such as an ensemble member's). Returns its path."""
    from erftools import preparation
    rec = rec if rec is not None else erftools_provenance()
    directory = os.fspath(directory) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".erftools_provenance.")
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(provenance_lines(rec) + preparation.record_lines() + list(extra_lines)) + "\n")
    path = os.path.join(directory, PROVENANCE_FILE)
    os.replace(tmp, path)
    return path


def job_info_extra_line(existing=None, directory="."):
    """Write the file in ``directory`` and return the inputs line naming it. When the inputs already name another
    file (``existing``), keep that line, and warn that erftools' lines are not linked."""
    path = write_provenance_file(directory)
    if existing and not _names_this_file(existing, path):
        warnings.warn(f"erf.job_info_extra = {existing} is kept, so the job_info will not carry {path}; "
                      f"add its lines to {existing}")
        return f"erf.job_info_extra = {str(existing).strip()}"
    return f"erf.job_info_extra = {PROVENANCE_FILE}"


def _names_this_file(value, path):
    """Whether an erf.job_info_extra value names the provenance file erftools wrote at ``path``: its plain name (as
    ERF reads it, from the run directory), the same spelled with ./, or the same path. Any other path is another file."""
    v = os.path.normpath(str(value).strip())
    return v in (PROVENANCE_FILE, os.path.normpath(path)) or (os.path.isabs(v) and v == os.path.abspath(path))


_EXTRA_RE = re.compile(r"^\s*erf\.job_info_extra\s*=\s*(\S*)")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m erftools.provenance <ERF inputs file>", file=sys.stderr)
        return 1
    inputs = argv[0]
    with open(inputs) as f:
        text = f.read()
    named = [m.group(1) for m in map(_EXTRA_RE.match, text.splitlines()) if m]
    path = write_provenance_file(os.path.dirname(inputs) or ".")
    others = [n for n in named if not _names_this_file(n, path)]
    if others:
        print(f"{inputs} already sets erf.job_info_extra = {others[0]}; left unchanged. Add the lines of {path} "
              f"to that file so the job_info carries them.", file=sys.stderr)
        return 2
    if not named:
        with open(inputs, "a") as f:
            f.write(("" if text.endswith("\n") or not text else "\n") + f"erf.job_info_extra = {PROVENANCE_FILE}\n")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
