"""A tiny HRRR-like wrfnat GRIB2 file and its wgrib2-style .idx, built with eccodes for the subset tests.

The grid is 5 x 4 points of HRRR's own Lambert conformal projection (sphere of radius 6370000 m, 38.5 N standard
parallel, 97.5 W), so NativeHRRR's grid set-up accepts it. Every field is a smooth function of position plus a constant
per record, so two records never hold the same values. The records are the ones NativeHRRR reads (nine variables on HRRR's
50 hybrid levels, eight surface variables) plus records it does not read (TKE on the hybrid levels, VIS at the surface, TMP
at 2 m), so a subset that dropped a needed record, or kept an unneeded one, shows. The .idx uses the names, levels and
layout wgrib2 writes for HRRR (record:offset:d=YYYYMMDDHH:VAR:LEVEL:anl:).
"""
import numpy as np

NX, NY, DX = 5, 4, 3000.0
LEVELS = range(1, 51)                 # HRRR's 50 hybrid levels; calc_real needs all of them
REF = '2021122412'
HYBRID = ('HGT', 'UGRD', 'VGRD', 'VVEL', 'PRES', 'TMP', 'SPFH', 'CLMR', 'RWMR')
SURFACE = ('LAND', 'HGT', 'TMP', 'PRES', 'WEASD', 'SNOD', 'SNOWC', 'CNWAT')
# GRIB2 (discipline, category, number) for each wgrib2 name, from the WMO and NCEP tables wgrib2 uses
PARAMS = {'HGT': (0, 3, 5), 'UGRD': (0, 2, 2), 'VGRD': (0, 2, 3), 'VVEL': (0, 2, 8), 'PRES': (0, 3, 0), 'TMP': (0, 0, 0),
          'SPFH': (0, 1, 0), 'CLMR': (0, 1, 22), 'RWMR': (0, 1, 24), 'LAND': (2, 0, 0), 'WEASD': (0, 1, 13),
          'SNOD': (0, 1, 11), 'SNOWC': (0, 1, 42), 'CNWAT': (2, 0, 196), 'TKE': (0, 19, 11), 'VIS': (0, 19, 0)}
# typical magnitudes, so derived fields (theta, density, mixing ratios) stay physical
BASE = {'HGT': 300.0, 'UGRD': 5.0, 'VGRD': -3.0, 'VVEL': -0.1, 'PRES': 95000.0, 'TMP': 280.0, 'SPFH': 0.005,
        'CLMR': 1e-5, 'RWMR': 2e-6, 'LAND': 1.0, 'WEASD': 2.0, 'SNOD': 0.02, 'SNOWC': 40.0, 'CNWAT': 0.1,
        'TKE': 0.5, 'VIS': 20000.0}
NEEDED = [(v, f'{k} hybrid level') for k in LEVELS for v in HYBRID] + [(v, 'surface') for v in SURFACE]
EXTRA = [('TKE', f'{k} hybrid level') for k in LEVELS] + [('VIS', 'surface'), ('TMP', '2 m above ground')]


def _values(variable, level, n):
    yy, xx = np.mgrid[0:NY, 0:NX].astype(float)
    base = BASE[variable]
    if variable == 'PRES' and level.endswith('hybrid level'):
        base -= 1400.0 * (int(level.split()[0]) - 1)          # pressure falls with height
    if variable == 'HGT' and level.endswith('hybrid level'):
        base += 150.0 * int(level.split()[0])
    if variable == 'LAND':
        return np.where(xx > 1, 1.0, 0.0)
    return base * (1 + 0.01 * xx + 0.003 * yy) + 1e-6 * abs(base) * n


def _message(variable, level, n):
    import eccodes
    gid = eccodes.codes_grib_new_from_samples('GRIB2')
    eccodes.codes_set(gid, 'gridDefinitionTemplateNumber', 30)      # Lambert conformal
    eccodes.codes_set(gid, 'centre', 7)
    eccodes.codes_set(gid, 'shapeOfTheEarth', 1)
    eccodes.codes_set(gid, 'scaleFactorOfRadiusOfSphericalEarth', 0)
    eccodes.codes_set(gid, 'scaledValueOfRadiusOfSphericalEarth', 6370000)
    for key, value in (('Nx', NX), ('Ny', NY), ('DxInMetres', DX), ('DyInMetres', DX),
                       ('latitudeOfFirstGridPointInDegrees', 38.4), ('longitudeOfFirstGridPointInDegrees', 262.4),
                       ('LaDInDegrees', 38.5), ('LoVInDegrees', 262.5), ('Latin1InDegrees', 38.5), ('Latin2InDegrees', 38.5)):
        eccodes.codes_set(gid, key, value)
    eccodes.codes_set(gid, 'dataDate', int(REF[:8]))
    eccodes.codes_set(gid, 'dataTime', int(REF[8:]) * 100)
    eccodes.codes_set(gid, 'stepRange', '0')
    disc, cat, num = PARAMS[variable]
    eccodes.codes_set(gid, 'discipline', disc)
    eccodes.codes_set(gid, 'parameterCategory', cat)
    eccodes.codes_set(gid, 'parameterNumber', num)
    if level.endswith('hybrid level'):
        eccodes.codes_set(gid, 'typeOfFirstFixedSurface', 105)
        eccodes.codes_set(gid, 'scaleFactorOfFirstFixedSurface', 0)
        eccodes.codes_set(gid, 'scaledValueOfFirstFixedSurface', int(level.split()[0]))
    elif level == 'surface':
        eccodes.codes_set(gid, 'typeOfFirstFixedSurface', 1)
    else:                                                      # 2 m above ground
        eccodes.codes_set(gid, 'typeOfFirstFixedSurface', 103)
        eccodes.codes_set(gid, 'scaleFactorOfFirstFixedSurface', 0)
        eccodes.codes_set(gid, 'scaledValueOfFirstFixedSurface', 2)
    eccodes.codes_set(gid, 'typeOfSecondFixedSurface', 255)
    eccodes.codes_set(gid, 'bitsPerValue', 24)
    eccodes.codes_set_values(gid, _values(variable, level, n).ravel())
    data = eccodes.codes_get_message(gid)
    eccodes.codes_release(gid)
    return data


def records():
    """The fixture's records in file order: needed and extra interleaved, as HRRR interleaves its levels."""
    order = []
    for k in LEVELS:
        order += [(v, f'{k} hybrid level') for v in HYBRID] + [('TKE', f'{k} hybrid level')]
    order += [(v, 'surface') for v in SURFACE[:4]] + [('VIS', 'surface')] + [(v, 'surface') for v in SURFACE[4:]]
    order += [('TMP', '2 m above ground')]
    return order


_BUILT = {}


def write(path, leave_out=()):
    """The fixture at `path`, built once per set of left-out records and copied after that; returns its .idx text."""
    key = tuple(sorted(leave_out))
    if key not in _BUILT:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            idx = _build(d + '/f.grib2', leave_out)
            _BUILT[key] = (open(d + '/f.grib2', 'rb').read(), idx)
    data, idx = _BUILT[key]
    with open(path, 'wb') as f:
        f.write(data)
    return idx


def _build(path, leave_out=()):
    """Write the GRIB2 file at `path` and return its .idx text. `leave_out` holds (variable, level) records to omit
    from both, as a file that lacks them would."""
    lines, offset = [], 0
    with open(path, 'wb') as f:
        for n, (variable, level) in enumerate([r for r in records() if r not in set(leave_out)], 1):
            data = _message(variable, level, n)
            lines.append(f'{n}:{offset}:d={REF}:{variable}:{level}:anl:')
            f.write(data)
            offset += len(data)
    return '\n'.join(lines) + '\n'


def subset_bytes(path, idx_text, numbers):
    """The bytes of the chosen record numbers, back to back, as a byte-range download writes them."""
    rows = [line.split(':') for line in idx_text.splitlines()]
    starts = [int(r[1]) for r in rows]
    data = open(path, 'rb').read()
    ends = starts[1:] + [len(data)]
    return b''.join(data[starts[i]:ends[i]] for i, r in enumerate(rows) if int(r[0]) in numbers)
