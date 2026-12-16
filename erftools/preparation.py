"""The preparation record: each erftools step that turned HRRR, ERA5 or GFS data into ERF's inputs and forcing, in
order, with its arguments, every choice it made and who made it (``default`` or ``caller``), and the sha256 of each
source file it read.

A step is a function decorated with :func:`prep_step`. Its choices are named from a fixed vocabulary and tied to the
function's parameters, so who made each one is read from the call itself: ``caller`` when any of its parameters was
passed, ``default`` otherwise. A value the step settles inside (an "auto" source resolved to one) is given with
:func:`note_choice`; a source file with :func:`note_source`.

The record accumulates in ``erftools_preparation.json`` in the preparation directory (``ERFTOOLS_PREPARATION_DIR``,
else the current directory), across separate commands, until :func:`reset`. ``era5_to_erf`` and ``gfs_to_erf``, which
prepare a whole case, start a new record; a notebook or script that prepares a case step by step calls
``erftools.preparation.reset()`` first, or an earlier case's steps stay in the record. ``erftools_provenance.txt``, which ERF
copies into job_info through ``erf.job_info_extra``, carries it as ``key: value`` lines::

    erftools step 1: era5_to_erf
    erftools step 1 args: case_file=input_for_Henri forecast_hours=72 interval_hours=3 source=auto
    erftools step 1 choice era5 source: ncar (default)
    erftools step 1 source: sha256:<64 hex> e5.oper.an.pl.20210821.grb

The record stays where the preparation ran (ERFTOOLS_PREPARATION_DIR or the current directory), while the
provenance file goes beside the inputs: a notebook that writes its inputs into another folder still carries the
record from where it ran, which is right when that record is this one case's. The record and each step carry a UTC
time, the first provenance line says when the record started and how many steps it holds, and a line is added when
the steps name more than one case_file or area, so a forgotten reset() shows in job_info.

The JSON sidecar is what a run register reads. Besides its full list of sources, each step carries
``sources_count`` and ``sources_digest``, so a register can keep one digest per step. The digest is the sha256 (lowercase
hex) of the step's sources written one per line as ``"<sha256> <basename>\\n"``, sorted by basename, then by sha256 for
sources sharing a base name, with the sha256 in lowercase hex and no ``sha256:`` prefix (a source that could not be
read gives ``missing`` in place of its sha256);
a step without sources has the digest of nothing. The digest can be recomputed from the sidecar's list or from the
``source`` lines in job_info.

Paths are never written: path arguments and source files appear by their base name. Any string containing a "/" is
reduced the same way, so a non-path argument with a slash (a URL, a unit) keeps only its last part. Under MPI only
rank 0 records. A step that raises is not recorded, and a step called from inside another step is part of the outer
one.
"""
import contextvars
import datetime
import functools
import hashlib
import inspect
import json
import os
import tempfile

RECORD_FILE = "erftools_preparation.json"
#: Arguments that name the case a step prepares: steps naming more than one are flagged (a forgotten reset()).
CASE_ARGS = ("case_file", "area")


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

#: The choice names a step may record. Step-specific choices are added here as steps are instrumented.
CHOICES = (
    "vertical levels", "vertical stretching", "terrain mapping", "terrain smoothing", "interpolation",
    "land-use source", "perturbation", "perturbation seed", "perturbation amplitude",
    "era5 source", "gfs product", "time series", "domain margins", "projection", "snow method", "soil fallback",
    "soil layers", "hrrr subset", "model top",
)

_current = contextvars.ContextVar("erftools_prep_step", default=None)


def directory():
    return os.environ.get("ERFTOOLS_PREPARATION_DIR") or os.getcwd()


def _record_path():
    return os.path.join(directory(), RECORD_FILE)


def _rank():
    for var in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID"):
        if os.environ.get(var, "").isdigit():
            return int(os.environ[var])
    return 0


def read_record():
    """The record so far: {"erftools": {...}, "steps": [...]}."""
    try:
        with open(_record_path()) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        rec = {}
    rec.setdefault("steps", [])
    return rec


def _write_record(rec):
    from erftools import provenance
    rec["erftools"] = {k: v for k, v in provenance.erftools_provenance().items()}
    d = directory()
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".erftools_preparation.")
    with os.fdopen(fd, "w") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
    os.replace(tmp, _record_path())


def reset():
    """Start a new record (a new case)."""
    if _rank() == 0:
        _write_record({"started": _utc(), "steps": []})


def _basename(path):
    """The last part of a path, a trailing separator ignored; "/" counts as a separator on every system."""
    seps = "/" + os.sep
    return os.path.basename(path.rstrip(seps)) or path


def _text(value):
    """A value as one line: paths by base name, sequences space-separated."""
    if isinstance(value, (list, tuple)):
        return " ".join(_text(v) for v in value)
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if isinstance(value, str):
        if "/" in value or os.sep in value:
            value = _basename(value)
        return " ".join(value.split())
    return str(value)


def _arg(value):
    """An argument as the record holds it: numbers, strings (paths by base name) and short lists of them as they are;
    anything else (a dataset, an array, a dict) described by its type, never dumped."""
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, (str, os.PathLike)):
        return _text(value)
    if isinstance(value, (list, tuple)) and len(value) <= 16 and all(isinstance(v, (bool, int, float, str)) for v in value):
        return [_arg(v) for v in value]
    shape = getattr(value, "shape", None)
    if isinstance(shape, tuple):
        return f"<{type(value).__name__} {'x'.join(str(n) for n in shape)}>"
    return f"<{type(value).__name__}>"


def prep_step(name, choices=None):
    """Decorate a preparation step. ``choices`` maps a choice name to the parameter (or tuple of parameters) it is
    made with, or to None for a choice the step records itself with note_choice(..., by=...). A choice whose value the
    step settles inside (an "auto" resolved) names its parameter here and gives the value with note_choice."""
    choices = dict(choices or {})
    for c in choices:
        if c not in CHOICES:
            raise ValueError(f"choice {c!r} is not in erftools.preparation.CHOICES")

    def wrap(fn):
        sig = inspect.signature(fn)
        for cname, params in choices.items():
            for p in ((params,) if isinstance(params, str) else tuple(params or ())):
                if p not in sig.parameters:
                    raise ValueError(f"choice {cname!r}: {fn.__qualname__} has no parameter {p!r}")

        @functools.wraps(fn)
        def run(*args, **kwargs):
            if _current.get() is not None or _rank() != 0:
                return fn(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            passed = set(bound.arguments)
            bound.apply_defaults()
            recorded = {}
            for k, v in bound.arguments.items():
                kind = sig.parameters[k].kind
                if k == "self" or kind == inspect.Parameter.VAR_POSITIONAL:
                    continue
                if kind == inspect.Parameter.VAR_KEYWORD:  # options passed through **kw: each by its own name
                    recorded.update({kk: _arg(vv) for kk, vv in v.items()})
                    passed |= set(v)
                else:
                    recorded[k] = _arg(v)
            step = {"name": name, "args": recorded,
                    "choices": [], "sources": [], "_passed": passed, "_params": choices}
            for cname, params in choices.items():
                if params is None:
                    continue
                params = (params,) if isinstance(params, str) else tuple(params)
                if len(params) == 1:
                    value = _text(bound.arguments[params[0]])
                else:
                    value = " ".join(f"{p}={_text(bound.arguments[p])}" for p in params)
                step["choices"].append({"name": cname, "value": value,
                                        "by": "caller" if passed & set(params) else "default"})
            token = _current.set(step)
            try:
                result = fn(*args, **kwargs)
            finally:
                _current.reset(token)
            rec = read_record()
            rec.setdefault("started", _utc())  # a record begun by its first step, without reset()
            step = {k: v for k, v in step.items() if not k.startswith("_")}
            step = {"n": len(rec["steps"]) + 1, "utc": _utc(), **step, **sources_digest(step["sources"])}
            rec["steps"].append(step)
            _write_record(rec)
            return result
        run.__prep_step__ = {"name": name, "choices": dict(choices)}
        return run
    return wrap


def note_choice(cname, value, by=None):
    """Record a choice the running step settles itself. ``by`` defaults to ``caller`` when the parameter the step
    declared for it was passed, and ``default`` otherwise."""
    step = _current.get()
    if step is None:
        if _rank() != 0:
            return
        raise RuntimeError("note_choice() outside a prep_step")
    if cname not in CHOICES:
        raise ValueError(f"choice {cname!r} is not in erftools.preparation.CHOICES")
    if by is None:
        params = step["_params"].get(cname)
        if params is None:
            raise ValueError(f"note_choice({cname!r}): the step declares no parameter for it, so say who made it (by=)")
        params = (params,) if isinstance(params, str) else tuple(params)
        by = "caller" if step["_passed"] & set(params) else "default"
    step["choices"] = [c for c in step["choices"] if c["name"] != cname]
    step["choices"].append({"name": cname, "value": _text(value), "by": by})


def note_source(path, sha256=None):
    """Record a source file the running step read, by base name and sha256 ("missing" if it cannot be read). A
    dataset that already carries its own hash (a geog source's index file) passes it as sha256."""
    step = _current.get()
    if step is None:
        if _rank() != 0:
            return
        raise RuntimeError("note_source() outside a prep_step")
    if sha256 is not None:
        # a hash passed in is held to the digest's form: lowercase hex, no prefix, or "missing"
        given = str(sha256).strip().lower()
        given = given[len("sha256:"):] if given.startswith("sha256:") else given
        if given != "missing" and not (len(given) == 64 and all(c in "0123456789abcdef" for c in given)):
            raise ValueError(f"note_source({path!r}): {sha256!r} is not a sha256")
        step["sources"].append({"file": _basename(os.fspath(path)), "sha256": given})
        return
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        digest = h.hexdigest()
    except OSError:
        digest = "missing"
    step["sources"].append({"file": _basename(os.fspath(path)), "sha256": digest})


def sources_digest(sources):
    """{"sources_count", "sources_digest"} for a step's sources, as the module docstring defines the digest."""
    lines = "".join(f"{s['sha256']} {s['file']}\n" for s in sorted(sources, key=lambda s: (s["file"], s["sha256"])))
    return {"sources_count": len(sources), "sources_digest": hashlib.sha256(lines.encode()).hexdigest()}


def record_lines(rec=None):
    """The record's steps as provenance-file lines."""
    rec = rec if rec is not None else read_record()
    steps = rec.get("steps", [])
    if not steps:
        return []
    lines = [f"erftools record started {rec.get('started', 'unknown')}; {len(steps)} steps"]
    for key in CASE_ARGS:
        named = sorted({str(s["args"][key]) for s in steps if s.get("args", {}).get(key) is not None})
        if len(named) > 1:
            lines.append(f"erftools record warning: the steps name more than one case ({key}: {', '.join(named)})")
    for s in steps:
        n = s["n"]
        lines.append(f"erftools step {n}: {s['name']}")
        if s["args"]:
            lines.append(f"erftools step {n} args: " + " ".join(f"{k}={_text(v)}" for k, v in s["args"].items()))
        for c in s["choices"]:
            lines.append(f"erftools step {n} choice {c['name']}: {c['value'] or 'none'} ({c['by']})")
        for src in s["sources"]:
            sha = src["sha256"] if src["sha256"] == "missing" else f"sha256:{src['sha256']}"
            lines.append(f"erftools step {n} source: {sha} {src['file']}")
    return lines
