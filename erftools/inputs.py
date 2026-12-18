import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from dateutil import parser

import click
import contextlib
import numpy as np

# parameters parsed by AMReX's ParmParse
from .erfparms import AMRParms, GeometryParms, ERFParms, check_unknown_params
from . import provenance


def parmparse(prefix, ppdata):
    return {key[len(prefix)+1:]: val
            for key,val in ppdata.items()
            if key.startswith(prefix+'.')}

# https://stackoverflow.com/questions/17602878/how-to-handle-both-with-open-and-sys-stdout-nicely
@contextlib.contextmanager
def open_file_or_stdout(fpath=None):
    if (fpath is not None):
        f = open(fpath, 'w')
    else:
        f = sys.stdout
    try:
        yield f
    finally:
        if f is not sys.stdout:
            f.close()

def bool_to_str(bval):
    return str(bval).lower()

def list_to_str(mylist,dtype=None):
    if dtype is None:
        return ' '.join([f'{val:.8g}' for val in mylist])
    else:
        return ' '.join([f'{dtype(val):.8g}' for val in mylist])

def strs_to_str(mylist):
    return ' '.join([s.strip('"').strip("'") for s in mylist])

def to_datetime(dt):
    # ensure that we have a datetime object, parse if needed
    if isinstance(dt, datetime):
        return dt
    elif isinstance(dt, list):
        assert len(dt) == 2, 'expected date string + time string'
        dt = ' '.join(dt)
        dt = dt.strip('"')
    return parser.parse(dt)


def _tokens(text, fpath):
    """[(token, whether a counted line break comes before it)] of an inputs file, scanned as AMReX ParmParse scans it: between tokens, '#'
    starts a comment whose line break is not counted, and a backslash right before a line break joins the lines; '=' is a token of its own;
    a token that starts with a double quote runs to the closing quote, across lines, and keeps its quotes; a value that starts with '(',
    '[' or '{' ends at its matching closing bracket, across the spaces where this parser splits it, so a backslash and a line break
    right after that bracket join the lines (`(1 2)\\` does; `f(1)\\` keeps its backslash). Unlike AMReX, '#' also ends a token that it
    touches (`1#x` is the value 1 and a comment), and a parenthesised, bracketed or braced value or a triple-quoted string that holds
    spaces is split at them, where AMReX reads each as one token (as erftools' parser did before)."""
    tokens, i, n, line_break = [], 0, len(text), False
    depth = 0                                            # open brackets of a value that started with one
    while i < n:
        ch = text[i]
        if ch == '#':                                    # a comment: its line break is consumed, not counted
            end = text.find('\n', i)
            i = n if end < 0 else end + 1
        elif ch == '\\' and text.startswith(('\n', '\r'), i + 1):  # a backslash between tokens, right before a line break: joined
            i += 3 if text.startswith('\r\n', i + 1) else 2
        elif ch.isspace():
            line_break = line_break or ch == '\n'
            i += 1
        else:
            if ch == '=':
                end, depth = i + 1, 0
            elif ch == '"':
                end = text.find('"', i + 1) + 1
                if end == 0:
                    raise ValueError(f'{fpath}: a double quote that is never closed')
            else:
                end, closed = i, -1
                while end < n and not text[end].isspace() and text[end] not in '=#':
                    c = text[end]
                    if c == '\\' and closed == end - 1 and text.startswith(('\n', '\r'), end + 1):
                        break                    # AMReX ends a bracket-opened value at its matching bracket: this backslash joins
                    if c in '([{' and (depth or end in (i, closed + 1)):
                        depth += 1
                    elif c in ')]}' and depth:
                        depth -= 1
                        closed = end if not depth else closed
                    end += 1
            tokens.append((text[i:end], line_break))
            line_break, i = False, end
    return tokens


def _definitions(fpath):
    """[(key, [values])] of one inputs file, in order, by the rules in parse_input; FILE and UNSET are returned as written."""
    with open(fpath, 'r', newline='') as f:
        tokens = _tokens(f.read(), fpath)                # (token, a counted line break since the token before)
    defs, key, vals = [], None, []

    def close():
        if key is not None:
            defs.append((key, list(vals)))

    i = 0
    while i < len(tokens):
        tok, starts_line = tokens[i]
        if i + 1 < len(tokens) and tokens[i + 1][0] == '=' and tok != '=':
            close()
            key, vals = tok, []
            i += 2
            continue
        if tok == '=':
            raise ValueError(f'{fpath}: "=" without a key')
        if key is None:
            raise ValueError(f'{fpath}: a value, {tok}, before any key')
        if tok == '\\':
            raise ValueError(f'{fpath}: {key} has a \\ that is not the last character of its line')
        if starts_line:
            raise ValueError(f'{fpath}: {key} continues on a new line ({tok}) without a \\ at the end of the line before')
        vals.append(tok)
        i += 1
    close()
    return defs


def parse_input(fpath):
    """{key: value or [values]} of an ERF inputs file, read by AMReX ParmParse's rules:

    - '#' starts a comment that runs to the end of the line (outside double quotes). AMReX starts one only between tokens, so it reads
      `1#x` as one value; this parser, like erftools before it, cuts at the '#';
    - a backslash continues a definition onto the next line only as the line's last character and between tokens (after a space, '=',
      a closing quote, or the closing bracket of a value that opens with a bracket); one attached to a value is part of that value (`1\\`
      and `f(1)\\` keep it), and one standing alone anywhere else is an error;
    - a value that starts with a double quote runs to the closing quote, across lines; a '#' inside it is not a comment;
    - a line that ends in a comment also continues: AMReX consumes a comment's line break without counting it, so a bare value on the next
      line joins the definition (`amr.n_cell = 576 1  # note` then `600` is 576 1 600). A comment-only line neither counts nor undoes the
      line break before it;
    - `(...)`, `[...]`, `{...}` and triple-quoted values that hold spaces are split at them, where AMReX reads each as one value; ERF's
      inputs files rarely use them, and erftools' parser has always split them;
    - a definition runs until the next `key =`, so one line may hold several, and the spaces around '=' are optional;
    - any other value on a new line is an error, as AMReX aborts on it ("Multiple lines ... Must use \\ for line continuation").

    Across files, as ERF reads them (ERF_InputsName.H, which ERF's main runs before ParmParse):

    - `FILE = <name>` reads that file in its place (a FILE with more than one value is an ordinary key). The name is taken relative to the
      directory of the file that includes it, which is where ERF opens it when run from the deck's directory; ERF itself opens it from the
      run directory, with $AMREX_INPUTS_FILE_PREFIX in front. A file that includes itself, directly or through others, is an error;
    - a key set again overrides the first setting only when that setting came from a file included earlier by this file or by one that
      includes it (a base deck included first, then overridden). A key set twice in one file, in two files included side by side, or in a
      file and then in a file it includes afterwards is an error, as ERF aborts on it ("Duplicate inputs detected");
    - `UNSET = <keys>` drops the keys, which may then be set again.

    Not followed: `[name]` table headers, and the `#if AMREX_SPACEDIM` / `#ifdef AMREX_USE_GPU` regions ParmParse applies (read here as
    comments, so both branches are read). ERF's example inputs use neither.

    A single value is returned as a string, several as a list; quotes are stripped from each value.
    """
    pp, seen = {}, {}
    _read_definitions(Path(fpath), pp, seen, dict(includes=[], open_files=[], next_include=0))
    return pp


def _unquote(v):
    return v.strip('"').strip("'")


def _is_override(first, includes):
    """Whether a key set where `includes` are open (include instances, outermost first) overrides its setting where `first` were open: it
    does when that setting came from a file included earlier by this file or one that includes it (ERF_InputsName.H, is_override)."""
    return len(first) > len(includes) and first[:len(includes)] == includes


def _read_definitions(path, pp, seen, state):
    """Add one file's definitions, and those of the files it includes, to pp; seen holds {key: (file, include instances open)}."""
    canonical = path.resolve()
    if canonical in state['open_files']:
        raise ValueError(f'{path}: the file includes itself (FILE = ...)')
    state['open_files'].append(canonical)
    state['includes'].append(state['next_include'])
    state['next_include'] += 1
    for key, vals in _definitions(path):
        if key == 'FILE' and len(vals) == 1:
            _read_definitions(path.parent / _unquote(vals[0]), pp, seen, state)
            continue
        if key == 'UNSET':
            for k in vals:
                seen.pop(k, None)
                pp.pop(k, None)
            continue
        here = list(state['includes'])
        if key in seen and not _is_override(seen[key][1], here):
            raise ValueError(f'{path}: {key} is set again (first in {seen[key][0]}); ERF aborts on duplicate inputs')
        seen[key] = (path, here)
        pp[key] = _unquote(vals[0]) if len(vals) == 1 else [_unquote(v) for v in vals]
    state['includes'].pop()
    state['open_files'].pop()


class ERFInputs(object):
    """Input data container with validation and output"""

    def __init__(self,inpfile=None,**ppdata):
        if inpfile:
            ppdata = self.parse_input(inpfile)
        self.inpdict = ppdata

        # top level inputs
        self.max_step = int(ppdata.get('max_step',-1))
        self.start_time = float(ppdata.get('start_time',0.))
        self.stop_time = float(ppdata.get('stop_time',1e34))

        self.start_datetime = ppdata.get('start_datetime',None)
        if self.start_datetime is not None:
            self.start_datetime = to_datetime(self.start_datetime)
        self.stop_datetime = ppdata.get('stop_datetime',None)
        if self.stop_datetime is not None:
            self.stop_datetime = to_datetime(self.stop_datetime)

        # read amr, geometry, and erf inputs
        amrparms = parmparse('amr',ppdata)
        check_unknown_params(amrparms, AMRParms)
        self.amr = AMRParms(**amrparms)

        geomparms = parmparse('geometry',ppdata)
        check_unknown_params(geomparms, GeometryParms)
        self.geometry = GeometryParms(**geomparms)

        erfparms = parmparse('erf',ppdata)
        check_unknown_params(erfparms, ERFParms)
        self.erf = ERFParms(**erfparms)

        self.read_bcs(ppdata)
        self.read_refinement(ppdata)

        # read problem-specific inputs
        self.prob = parmparse('prob',ppdata)

        self.validate()

    def parse_input(self,fpath):
        return parse_input(fpath)

    def read_bcs(self,ppdata):
        if not self.geometry.is_periodic[0]:
            assert 'xlo.type' in ppdata.keys()
            assert 'xhi.type' in ppdata.keys()
            self.xlo = parmparse('xlo',ppdata)
            self.xhi = parmparse('xhi',ppdata)
        if not self.geometry.is_periodic[1]:
            assert 'ylo.type' in ppdata.keys()
            assert 'yhi.type' in ppdata.keys()
            self.ylo = parmparse('ylo',ppdata)
            self.yhi = parmparse('yhi',ppdata)
        if not self.geometry.is_periodic[2]:
            assert 'zlo.type' in ppdata.keys()
            assert 'zhi.type' in ppdata.keys()
            self.zlo = parmparse('zlo',ppdata)
            self.zhi = parmparse('zhi',ppdata)
            if self.zlo['type'] == 'surface_layer':
                self.most = parmparse('erf.most',ppdata)

    def read_refinement(self,ppdata):
        self.refine = {}
        for box in self.erf.refinement_indicators:
            self.refine[box] = parmparse(f'erf.{box}',ppdata)
            try:
                self.refine[box]['max_level'] = int(self.refine[box]['max_level'])
            except KeyError:
                pass

            if 'in_box_lo' in self.refine[box]:
                # static or dynamic refinement
                assert 'in_box_hi' in self.refine[box]
                self.refine[box]['in_box_lo'] = np.array(self.refine[box]['in_box_lo'],
                                                         dtype=float)
                self.refine[box]['in_box_hi'] = np.array(self.refine[box]['in_box_hi'],
                                                         dtype=float)
            else:
                # dynamic refinement
                assert 'field_name' in self.refine[box]

            if 'field_name' in self.refine[box]:
                tests = [parm for parm in self.refine[box]
                         if parm not in ['max_level','field_name',
                                         'in_box_lo','in_box_hi',
                                         'start_time','end_time']]
                assert len(tests) >= 1
                for test in tests:
                    # handle threshold values per level
                    try:
                        thresh = float(self.refine[box][test])
                    except TypeError:
                        thresh = [float(val) for val in self.refine[box][test]]
                    else:
                        thresh = [thresh]
                    self.refine[box][test] = thresh

    def validate(self):
        """Additional validation (outside of what is performed in
        erfparms.*) that depends on different parmparse tables
        """
        if self.erf.terrain_type.lower() != 'none':
            if self.erf.terrain_z_levels:
                nz = self.amr.n_cell[2]
                assert len(self.erf.terrain_z_levels) == nz+1

        for box,refineparams in self.refine.items():
            if 'max_level' in refineparams and \
                    refineparams['max_level'] > self.amr.max_level:
                warnings.warn(f'{box} refinement'
                              f' (max_level={refineparams["max_level"]})'
                              f' will be inactive with'
                              f' amr.max_level={self.amr.max_level}')
            if 'field_name' in refineparams and \
                    self.erf.regrid_int <= 0:
                warnings.warn(f'{box} dynamic refinement will be inactive'
                              f' with erf.regrid_int={self.erf.regrid_int}')

        if isinstance(self.erf.o3vmr, list):
            assert len(self.erf.o3vmr) == self.amr.n_cell[2]

    def write(self,fpath=None):
        with open_file_or_stdout(fpath) as f:
            f.write('# ------------------------------- INPUTS TO ERF -------------------------------\n')
            f.write('# written by erftools.inputs (https://github.com/erf-model/erftools)\n')
            if self.start_datetime and self.stop_datetime:
                f.write(f"""
max_step       = {self.max_step}
start_datetime = {self.start_datetime}  # epoch time: {self.start_time} s
stop_datetime  = {self.stop_datetime}  # epoch time: {self.stop_time} s
""")
            else:
                f.write(f"""
max_step    = {self.max_step}
start_time  = {self.start_time}
stop_time   = {self.stop_time}
""")
            if self.erf.restart:
                f.write(f"""
erf.restart = {self.erf.restart}
""")

            if self.erf.anelastic:
                f.write(f"""
erf.anelastic = {list_to_str(self.erf.anelastic)}
erf.use_fft   = {bool_to_str(self.erf.use_fft)}
erf.mg_v      = {bool_to_str(self.erf.mg_v)}
""")

            ########################################
            f.write('\n# PROBLEM SIZE & GEOMETRY')
            if self.geometry.prob_lo == (0,0,0):
                f.write(f"""
geometry.prob_extent = {list_to_str(self.geometry.prob_extent)}
amr.n_cell           = {list_to_str(self.amr.n_cell)}

geometry.is_periodic = {list_to_str(self.geometry.is_periodic)}
""")
            else:
                f.write(f"""
geometry.prob_lo = {list_to_str(self.geometry.prob_lo)}
geometry.prob_hi = {list_to_str(self.geometry.prob_hi)}
amr.n_cell       = {list_to_str(self.amr.n_cell)}

geometry.is_periodic = {list_to_str(self.geometry.is_periodic)}
""")
            if hasattr(self,'xlo'):
                f.write('\n')
                write_bc(f,'xlo',self.xlo)
                write_bc(f,'xhi',self.xhi)
            if hasattr(self,'ylo'):
                f.write('\n')
                write_bc(f,'ylo',self.ylo)
                write_bc(f,'yhi',self.yhi)
            if hasattr(self,'zlo'):
                f.write('\n')
                write_bc(f,'zlo',self.zlo)
                if self.zlo['type'] == 'surface_layer':
                    for key,val in self.most.items():
                        f.write(f'erf.most.{key} = {val}\n')
                write_bc(f,'zhi',self.zhi)

            ########################################
            f.write('\n# TIME STEP CONTROL\n')
            if self.erf.substepping_type != 'implicit':
                f.write(f'erf.substepping_type = {self.erf.substepping_type}\n')
            if self.erf.fixed_dt > 0:
                f.write(f'erf.fixed_dt         = {self.erf.fixed_dt}\n')
            else:
                f.write(f'erf.cfl              = {self.erf.cfl}\n')
            if self.erf.substepping_type.lower() != 'none':
                if self.erf.fixed_fast_dt > 0:
                    f.write(f'erf.fixed_fast_dt    = {self.erf.fixed_fast_dt}\n')
                elif self.erf.fixed_mri_dt_ratio > 0:
                    f.write('erf.fixed_mri_dt_ratio  = '
                            f'{self.erf.fixed_mri_dt_ratio}\n')
                else:
                    f.write('erf.substepping_cfl  = '
                            f'{self.erf.substepping_cfl}\n')

            ########################################
            f.write(f"""\n# DIAGNOSTICS & VERBOSITY
amr.v            = {self.amr.v}  # verbosity in Amr.cpp
erf.v            = {self.erf.v}  # verbosity in ERF.cpp
erf.sum_interval = {self.erf.sum_interval}  # timesteps between computing mass
""")

            ########################################
            f.write('\n# REFINEMENT / REGRIDDING\n')
            f.write(f'amr.max_level = {self.amr.max_level}\n')
            f.write(f'erf.regrid_int = {self.erf.regrid_int}\n')
            if len(self.erf.refinement_indicators) > 0:
                if len(self.amr.ref_ratio_vect) > 0:
                    f.write('amr.ref_ratio_vect = '
                            f'{list_to_str(self.amr.ref_ratio_vect)}\n')
                elif isinstance(self.amr.ref_ratio,list):
                    f.write('amr.ref_ratio = '
                            f'{list_to_str(self.amr.ref_ratio)}\n')
                else:
                    f.write(f'amr.ref_ratio = {self.amr.ref_ratio}\n')
                f.write('\nerf.refinement_indicators = '
                        f'{strs_to_str(self.erf.refinement_indicators)}\n')
            for box in self.erf.refinement_indicators:
                boxdict = self.refine[box]
                f.write('\n')
                if 'max_level' in boxdict.keys():
                    max_level = boxdict.pop('max_level')
                    f.write(f'erf.{box}.max_level = {max_level}\n')
                if 'in_box_lo' in boxdict.keys():
                    in_box_lo = list_to_str(boxdict.pop('in_box_lo'),float)
                    in_box_hi = list_to_str(boxdict.pop('in_box_hi'),float)
                    f.write(f'erf.{box}.in_box_lo = {in_box_lo}\n')
                    f.write(f'erf.{box}.in_box_hi = {in_box_hi}\n')
                if 'field_name' in boxdict.keys():
                    field_name = boxdict.pop('field_name')
                    f.write(f'erf.{box}.field_name = {field_name}\n')
                    if 'start_time' in boxdict.keys():
                        start_time = boxdict.pop('start_time')
                        f.write(f'erf.{box}.start_time = {start_time}\n')
                    if 'end_time' in boxdict.keys():
                        end_time = boxdict.pop('end_time')
                        f.write(f'erf.{box}.end_time   = {end_time}\n')
                    for key,vals in boxdict.items():
                        testval = list_to_str(vals,float)
                        f.write(f'erf.{box}.{key} = {testval}\n')

            ########################################
            if self.erf.grid_stretching_ratio > 1 or self.erf.have_terrain():
                f.write('\n# GRID STRETCHING / TERRAIN')
            if self.erf.grid_stretching_ratio > 1:
                f.write(f"""
erf.grid_stretching_ratio = {self.erf.grid_stretching_ratio}
erf.initial_dz            = {self.erf.initial_dz}
""")
            if self.erf.have_terrain():
                f.write(f"""
erf.terrain_type      = {self.erf.terrain_type}
erf.terrain_smoothing = {self.erf.terrain_smoothing}
""")
                if self.erf.terrain_z_levels:
                    f.write(f'erf.terrain_z_levels = {list_to_str(self.erf.terrain_z_levels)}\n')
                if len(self.erf.terrain_file_name) > 0:
                    f.write('erf.terrain_file_name = '
                            f'{self.erf.terrain_file_name}\n')

            ########################################
            f.write('\n# CHECKPOINT FILES\n')
            f.write(f'erf.check_file = {self.erf.check_file}\n')
            if self.erf.check_per > 0:
                f.write(f'erf.check_per  = {self.erf.check_per}\n')
            else:
                f.write(f'erf.check_int  = {self.erf.check_int}\n')

            ########################################
            f.write('\n# PLOTFILES\n')
            if self.erf.plotfile_type != 'amrex':
                f.write(f'erf.plotfile_type = {self.erf.plotfile_type}\n')

            f.write(f'erf.plot_file_1 = {self.erf.plot_file_1}\n')
            if self.erf.plot_per_1 > 0:
                f.write(f'erf.plot_per_1  = {self.erf.plot_per_1}\n')
            else:
                f.write(f'erf.plot_int_1  = {self.erf.plot_int_1}\n')
            f.write('erf.plot_vars_1 = '
                    f"{strs_to_str(self.erf.plot_vars_1)}\n")

            if (self.erf.plot_int_2 > 0) or (self.erf.plot_per_2 > 0):
                f.write(f'erf.plot_file_2 = {self.erf.plot_file_2}\n')
                if self.erf.plot_per_2 > 0:
                    f.write(f'erf.plot_per_2  = {self.erf.plot_per_2}\n')
                else:
                    f.write(f'erf.plot_int_2  = {self.erf.plot_int_2}\n')
                f.write('erf.plot_vars_2 = '
                        f"{strs_to_str(self.erf.plot_vars_2)}\n")

            ########################################
            if len(self.erf.data_log) > 0:
                f.write('\n# DATA COLLECTION\n')
                f.write(f"erf.data_log        = {strs_to_str(self.erf.data_log)}\n")
                f.write(f'erf.profile_int     = {self.erf.profile_int}\n')
                f.write(f'erf.destag_profiles = {bool_to_str(self.erf.destag_profiles)}\n')

            # tslist-like sampling
            if len(self.erf.sample_line_lo) > 0:
                nlines = len(self.erf.sample_line_lo) // 3
                assert len(self.erf.sample_line_lo) == 3*nlines, \
                        'Unexpected number of values sampling indices'
                f.write(f"""
erf.do_line_sampling = true
erf.line_sampling_vars = x_velocity y_velocity z_velocity theta qv pressure
erf.line_sampling_text_output = true
erf.sampler_interval = 1
erf.sample_line_lo   = {list_to_str(self.erf.sample_line_lo)}
erf.sample_line_hi   = {list_to_str(self.erf.sample_line_hi)}
erf.sample_line_dir  = {list_to_str(self.erf.sample_line_dir)}
""")

            ########################################
            f.write('\n# ADVECTION SCHEMES\n')
            for vartype in ['dycore','dryscal','moistscal']:
                for advdir in ['horiz','vert']:
                    advinp = f'{vartype}_{advdir}_adv_type'
                    advscheme = getattr(self.erf, advinp)
                    f.write(f'erf.{advinp} = {advscheme}\n')
                    if advscheme.startswith('Blended'):
                        upwinp = f'{vartype}_{advdir}_upw_frac'
                        upwinding = getattr(self.erf, upwinp)
                        f.write(f'erf.{upwinp} = {upwinding}\n')
            if self.erf.use_efficient_advection:
                f.write('erf.use_efficient_advection = true\n')
            if self.erf.use_mono_advection:
                f.write('erf.use_mono_advection = true\n')

            ########################################
            f.write('\n# DIFFUSIVE PHYSICS')
            if self.erf.molec_diff_type.startswith('Constant'):
                f.write(f"""
erf.molec_diff_type   = {self.erf.molec_diff_type}
erf.dynamic_viscosity = {self.erf.dynamic_viscosity}
erf.alpha_T           = {self.erf.alpha_T}
erf.alpha_C           = {self.erf.alpha_C}
""")
            lestypes = self.erf.les_type \
                    if isinstance(self.erf.les_type,list) \
                    else [self.erf.les_type]
            have_smag = ('Smagorinsky' in lestypes) or ('Smagorinsky2D' in lestypes)
            have_dear = ('Deardorff' in lestypes)
            if have_smag or have_dear:
                f.write(f'\nerf.les_type  = {strs_to_str(lestypes)}\n')
            if have_smag:
                Cs_list = self.erf.Cs if isinstance(self.erf.Cs,list) else [self.erf.Cs]
                comment = ' # Cs=0.25 is WRF default' if (0.25 in Cs_list) else ''
                f.write(f'erf.Cs        = {list_to_str(Cs_list)}{comment}\n')
            if have_dear:
                Ck_list = self.erf.Ck if isinstance(self.erf.Ck,list) else [self.erf.Ck]
                f.write(f'erf.Ck        = {list_to_str(Ck_list)}\n')
                f.write(f'erf.Ce        = {self.erf.Ce}\n')
                f.write(f'erf.Ce_wall   = {self.erf.Ce_wall}\n')
                f.write(f'erf.sigma_k   = {self.erf.sigma_k}\n')
                f.write(f'erf.theta_ref = {self.erf.theta_ref}\n')
            if have_smag or have_dear:
                f.write(f'erf.Pr_t      = {self.erf.Pr_t}\n')
                f.write(f'erf.Sc_t      = {self.erf.Sc_t}\n')

            pbltypes = self.erf.pbl_type \
                    if isinstance(self.erf.pbl_type,list) \
                    else [self.erf.pbl_type]
            if any([pblscheme != 'None' for pblscheme in pbltypes]):
                f.write(f'\nerf.pbl_type = {strs_to_str(pbltypes)}\n')
            if 'MYNN25' in pbltypes or 'MYNNEDMF' in pbltypes:
                for key,val in self.inpdict.items():
                    if key.startswith('erf.pbl_mynn') or ('QKE' in key):
                        f.write(f'{key} = {float(val):g}\n')
            if 'YSU' in pbltypes:
                for key,val in self.inpdict.items():
                    if key.startswith('erf.pbl_ysu'):
                        f.write(f'{key} = {float(val):g}\n')

            ########################################
            if self.erf.moisture_model != 'None':
                f.write(f"""\n# MOISTURE
erf.moisture_model = {self.erf.moisture_model}
""")

            ########################################
            if self.erf.radiation_model != 'None':
                f.write(f"""\n# RADIATION
erf.radiation_model   = {self.erf.radiation_model}
erf.rad_freq_in_steps = {self.erf.rad_freq_in_steps}
erf.rad_write_fluxes  = {bool_to_str(self.erf.rad_write_fluxes)}
erf.co2vmr            = {self.erf.co2vmr}
""")
                if isinstance(self.erf.o3vmr, (list,np.ndarray)):
                    f.write(f'erf.o3vmr             = {list_to_str(self.erf.o3vmr)}')
                else:
                    f.write(f'erf.o3vmr             = {self.erf.o3vmr}')
                f.write(f"""
erf.n2ovmr            = {self.erf.n2ovmr}
erf.covmr             = {self.erf.covmr}
erf.ch4vmr            = {self.erf.ch4vmr}
erf.o2vmr             = {self.erf.o2vmr}
erf.n2vmr             = {self.erf.n2vmr}
erf.rrtmgp_file_path  = {self.erf.rrtmgp_file_path}
""")

            ########################################
            if self.erf.land_surface_model != 'None':
                f.write(f"""\n# LAND SURFACE
erf.land_surface_model = {self.erf.land_surface_model}
""")

            ########################################
            f.write(f"""\n# FORCING TERMS
erf.use_gravity = {bool_to_str(self.erf.use_gravity)}
erf.use_coriolis = {bool_to_str(self.erf.use_coriolis)}
""")
            if self.erf.use_coriolis:
                f.write(f'erf.coriolis_3d = {bool_to_str(self.erf.coriolis_3d)}\n')
                if self.erf.latitude != 90.:
                    f.write(f'erf.latitude = {self.erf.latitude}\n')
                if self.erf.rotational_time_period != 86400.:
                    f.write(f'erf.rotational_time_period = {self.erf.rotational_time_period}\n')

            if (self.erf.abl_driver_type == 'GeostrophicWind') \
                    and (len(self.erf.abl_geo_wind_table) > 0):
                f.write(f"""
erf.abl_driver_type    = GeostrophicWind
erf.abl_geo_wind_table = {self.erf.abl_geo_wind_table}
""")
            elif (self.erf.abl_driver_type == 'GeostrophicWind') \
                    and (self.erf.abl_geo_wind != (0,0,0)):
                f.write(f"""
erf.abl_driver_type = GeostrophicWind
erf.abl_geo_wind    = {list_to_str(self.erf.abl_geo_wind)}
""")
                if len(self.erf.abl_geo_wind_table) > 0:
                    f.write(f'erf.abl_geo_wind_table = {self.erf.latitude}\n')
            elif (self.erf.abl_driver_type == 'PressureGradient') \
                    and (self.erf.abl_pressure_grad != (0,0,0)):
                f.write(f"""
erf.abl_driver_type   = PressureGradient
erf.abl_pressure_grad = {list_to_str(self.erf.abl_pressure_grad)}
""")

            have_rayleigh = (  self.erf.rayleigh_damp_U \
                            or self.erf.rayleigh_damp_V \
                            or self.erf.rayleigh_damp_W \
                            or self.erf.rayleigh_damp_T)
            if have_rayleigh:
                f.write('\n')
            if self.erf.rayleigh_damp_U:
                f.write(f'erf.rayleigh_damp_U   = {bool_to_str(self.erf.rayleigh_damp_U)}\n')
            if self.erf.rayleigh_damp_V:
                f.write(f'erf.rayleigh_damp_V   = {bool_to_str(self.erf.rayleigh_damp_V)}\n')
            if self.erf.rayleigh_damp_W:
                f.write(f'erf.rayleigh_damp_W   = {bool_to_str(self.erf.rayleigh_damp_W)}\n')
            if self.erf.rayleigh_damp_T:
                f.write(f'erf.rayleigh_damp_T   = {bool_to_str(self.erf.rayleigh_damp_T)}\n')
            if have_rayleigh:
                f.write(f'erf.rayleigh_zdamp    = {self.erf.rayleigh_zdamp}\n')
                f.write(f'erf.rayleigh_dampcoef = {self.erf.rayleigh_dampcoef}\n')
            if self.erf.w_damping:
                f.write(f'erf.w_damping         = true\n')
            if self.erf.beta_s != 0.1:
                f.write(f'erf.beta_s            = {self.erf.beta_s}\n')

            if self.erf.nudging_from_input_sounding:
                f.write(f"""
erf.nudging_from_input_sounding = true
erf.input_sounding_file = {strs_to_str(self.erf.input_sounding_file)}
erf.input_sounding_time = {list_to_str(self.erf.input_sounding_time)}
""")
            elif isinstance(self.erf.input_sounding_file, str):
                f.write(f'\nerf.input_sounding_file = {self.erf.input_sounding_file}\n')

            ########################################
            f.write('\n# INITIALIZATION')
            if self.erf.init_type.lower() == 'input_sounding':
                f.write(f"""
erf.init_type           = input_sounding
erf.init_sounding_ideal = {bool_to_str(self.erf.init_sounding_ideal)}
""")
            elif self.erf.init_type.lower() == 'wrfinput':
                f.write('\nerf.init_type      = wrfinput\n')
                nc_init_files = [
                    param for param in dir(self.erf)
                    if param.startswith('nc_init_file_')]
                for initfile in nc_init_files:
                    f.write(f'erf.{initfile} = {getattr(self.erf,initfile)}\n')
                if self.erf.use_real_bcs:
                    f.write(f"""
erf.use_real_bcs   = {bool_to_str(self.erf.use_real_bcs)}
erf.nc_bdy_file    = {self.erf.nc_bdy_file}
erf.real_width     = {self.erf.real_width}
erf.real_set_width = {self.erf.real_set_width}
""")
                else:
                    f.write('\n')
                if self.erf.nc_low_file:
                    f.write('erf.nc_low_file    = {self.erf.nc_low_file}')
            elif self.erf.init_type.lower() == 'metgrid':
                f.write(f"""
erf.init_type      = metgrid
erf.nc_init_file_0 = {strs_to_str(self.erf.nc_init_file_0)}
""")
                for key,val in self.inpdict.items():
                    if key.startswith('erf.metgrid'):
                        try:
                            float(val)
                        except ValueError:
                            f.write(f'{key} = {bool_to_str(val)}\n')
                        else:
                            f.write(f'{key} = {float(val):g}\n')
            else:
                f.write(f'\nerf.init_type = {self.erf.init_type}\n')

            if fpath is not None:
                # which erftools wrote these inputs: a file beside them that ERF copies into every job_info
                f.write('\n# WORKFLOW INFORMATION (copied into job_info)\n')
                existing = self.erf.job_info_extra
                if isinstance(existing, list):
                    existing = ' '.join(existing)
                f.write(provenance.job_info_extra_line(existing, os.path.dirname(fpath) or '.') + '\n')


def write_bc(f, bcname, bcdict):
    f.write(f"{bcname}.type = {bcdict['type']}\n")
    for key,val in bcdict.items():
        if key=='type':
            continue
        if isinstance(val, str):
            f.write(f"{bcname}.{key} = {val}\n")
        elif isinstance(val, float):
            f.write(f"{bcname}.{key} = {float(val):g}\n")
        else:
            assert isinstance(val, list)
            f.write(f"{bcname}.{key} = {list_to_str(val,float)}\n")


@click.command()
@click.argument('input_file', type=click.Path(exists=True, readable=True))
def check_erf_input(input_file):
    """Validate ERF input file"""
    ERFInputs(input_file)
