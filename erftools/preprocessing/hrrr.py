from importlib import resources

import numpy as np
import xarray as xr

from erftools.xarray_io import cfgrib_engine
from scipy.interpolate import RegularGridInterpolator

import cartopy.crs as ccrs
from pyproj import Transformer
from herbie import Herbie

from ..constants import R_d, R_v, Cp_d, Cp_v, CONST_GRAV, p_0
from ..preparation import note_source, prep_step
from ..EOS import getPgivenRTh, getThgivenRandT, getThgivenPandT
from ..utils import get_hi_faces, get_lo_faces, get_w_from_omega
from ..wrf.real import RealInit


hrrr_projection = ccrs.LambertConformal(
    central_longitude=-97.5,
    central_latitude=38.5,
    standard_parallels=[38.5],
    globe=ccrs.Globe(
        ellipse="sphere",
        semimajor_axis=6370000,
        semiminor_axis=6370000,
    ),
)

# staggered levels (Benjamin et al. 2016 MWR)
hrrr_eta = np.array([1.0000, 0.9980, 0.9940, 0.9870, 0.9750, 0.9590, 0.9390,
                     0.9160, 0.8920, 0.8650, 0.8350, 0.8020, 0.7660, 0.7270,
                     0.6850, 0.6400, 0.5920, 0.5420, 0.4970, 0.4565, 0.4205,
                     0.3877, 0.3582, 0.3317, 0.3078, 0.2863, 0.2670, 0.2496,
                     0.2329, 0.2188, 0.2047, 0.1906, 0.1765, 0.1624, 0.1483,
                     0.1342, 0.1201, 0.1060, 0.0919, 0.0778, 0.0657, 0.0568,
                     0.0486, 0.0409, 0.0337, 0.0271, 0.0209, 0.0151, 0.0097,
                     0.0047, 0.0000])
hrrr_eta = xr.DataArray(hrrr_eta, dims='bottom_top_stag', name='eta')

# GRIB2 variable names
gribvars = [
    'HGT',  # geopotential height [m]
    'UGRD', # U-component of wind [m/s]
    'VGRD', # V-component of wind [m/s]
    'VVEL', # pressure vertical velocity [Pa/s]
    'PRES', # air pressure [Pa]
    'TMP',  # air temperature [K]
    'SPFH', # specific humidity [kg/kg]
    'CLMR', # cloud water mixing ratio [kg/kg]
    'RWMR', # rain water mixing ratio [kg/kg]
]
surfgribvars = [
    'LAND',
    'HGT',
    'TMP',
    'PRES'
]
# land-surface snow and canopy water, kept when the file has them:
# (cfgrib short name, GRIB2 variable name, name here, scale)
snowgribvars = [
    ('sdwe',  'WEASD', 'SNOW',   1.0),  # [kg/m2]
    ('sde',   'SNOD',  'SNOWH',  1.0),  # [m]
    ('snowc', 'SNOWC', 'SNOWC',  0.01), # [%] -> fraction
    ('cnwat', 'CNWAT', 'CANWAT', 1.0),  # [kg/m2]
]
# Other spellings the HRRR index uses for a variable: for some hours it names the hybrid-level cloud water CLWMR, not CLMR
# (erf-model/erftools#114). The GRIB records are the same, and cfgrib reads either as clwmr.
GRIB_SPELLINGS = {'CLMR': ('CLMR', 'CLWMR')}


def _spellings(variable):
    return GRIB_SPELLINGS.get(variable, (variable,))


def native_search(varlist=gribvars):
    """The Herbie search for exactly the records NativeHRRR reads from a wrfnat file: each
    variable in varlist on every hybrid level, under any of its spellings (GRIB_SPELLINGS), and the
    surface fields (surfgribvars, plus snow and canopy water when the file has them)."""
    surface = surfgribvars + [grib for _, grib, _, _ in snowgribvars]
    return (r':(?:' + '|'.join(s for v in varlist for s in _spellings(v)) + r'):\d+ hybrid level:'
            + r'|:(?:' + '|'.join(surface) + r'):surface:')


def missing_records(inventory, varlist=gribvars):
    """The records NativeHRRR needs that an inventory (Herbie.inventory) lacks, as
    'VAR:hybrid' or 'VAR:surface'. Snow and canopy water are optional, as for the whole file. A variable the index may
    spell another way (GRIB_SPELLINGS) is present under any of its spellings."""
    have = set(zip(inventory['variable'],
                   ['hybrid' if lev.endswith('hybrid level') else lev for lev in inventory['level']]))
    return ([f'{v}:hybrid' for v in varlist if not any((s, 'hybrid') in have for s in _spellings(v))]
            + [f'{v}:surface' for v in surfgribvars if (v, 'surface') not in have])


def get_hrrr_grid():
    with resources.files('erftools.data').joinpath('hrrr_v4_grid.npz') as fpath:
        grid = np.load(fpath)
    xx,yy = np.meshgrid(grid['x'], grid['y'])

    transformer = Transformer.from_crs(hrrr_projection, 'EPSG:4326')
    lat, lon = transformer.transform(xx, yy)

    return xr.Dataset(
        {
            'latitude':  (('y','x'), lat),
            'longitude': (('y','x'), lon),
        },
        coords={
            'x': grid['x'],
            'y': grid['y'],
        }
    )


class NativeHRRR(object):
    """Get HRRR analysis on native levels and calculate fields
    consistent with WRF
    """

    @prep_step("hrrr_read", choices={"hrrr subset": "subset"})
    def __init__(self,datetime,varlist=gribvars,verbose=False,save_dir=None,subset=False):
        """Download data from native levels, see
        https://www.nco.ncep.noaa.gov/pmb/products/hrrr/
        for data inventory

        subset=True downloads only the records read here (native_search), by byte range
        through the file's index, instead of the whole file (about 650 MB); a record it needs
        that the index lacks is refused before anything is downloaded.
        """
        self.datetime = datetime
        self.verbose = verbose
        # optional explicit download directory; None keeps Herbie's default
        herbie_kw = {} if save_dir is None else {'save_dir': save_dir}
        self.H = Herbie(datetime, model='hrrr', product='nat', **herbie_kw)
        self.search = None
        if subset:
            self.search = native_search(varlist)
            missing = missing_records(self.H.inventory(self.search), varlist)
            if missing:
                raise KeyError(f'the HRRR index has no {", ".join(missing)}; nothing was downloaded')
        self.H.download(self.search, verbose=True)
        note_source(self.H.get_localFilePath())
        self._combine_data(varlist)
        self._setup_hrrr_grid()

    def _combine_data(self,varlist):
        """Combine data from hybrid levels with surface data; rename
        like WRF
        """
        # This may through a "WrongLengthError"...
        #varstr = '|'.join(varlist)
        #ds = self.H.xarray(f':(?:{varstr}):\d+ hybrid') # get all levels
        #if isinstance(ds, list):
        #    ds = xr.merge(ds)

        #print('Retrieving hybrid-level variables:',end='')
        #dslist = []
        #for varn in gribvars:
        #    print(f' {varn}',end='',flush=True)
        #    dslist.append(self.H.xarray(f':{varn}:\d+ hybrid'))
        #print('')
        #ds = xr.merge(dslist)
        gribpath = self.H.get_localFilePath(self.search)
        ds = xr.open_dataset(gribpath,engine=cfgrib_engine(),
                             filter_by_keys={'typeOfLevel':'hybrid'})
        ds = ds.rename_vars({
            'u': 'U',
            'v': 'V',
            'clwmr': 'QCLOUD',
            'rwmr' : 'QRAIN',
        })

        #print('Retrieving surface variables:',end='')
        #dslist = []
        #for varn in surfgribvars:
        #    print(f' {varn}',end='',flush=True)
        #    dslist.append(self.H.xarray(f':{varn}:surface:anl'))
        #print('')
        #surf = xr.merge(dslist)
        surf = xr.open_dataset(gribpath,engine=cfgrib_engine(),
                               filter_by_keys={'stepType':'instant',
                                               'typeOfLevel':'surface'})
        ds['LANDMASK'] = surf['lsm']
        ds['SST']      = surf['t']
        ds['HGT']      = surf['orog']
        ds['PSFC']     = surf['sp']
        # land-surface snow and canopy water, kept when the file has them (to_wrfinput does
        # not write them; see hrrr_land.snow_from_hrrr)
        for short, _, name, scale in snowgribvars:
            if short in surf:
                ds[name] = surf[short] * scale

        if self.verbose:
            print(ds)
        self.ds = ds

    def _setup_hrrr_grid(self):
        lat = self.ds.coords['latitude']
        lon = self.ds.coords['longitude']
        self.xlim = {}
        self.ylim = {}
        # note: transform_points returns an (n,3) array
        self.xlim['sw'],self.ylim['sw'] = \
            hrrr_projection.transform_point(
                    lon.isel(x= 0,y= 0), lat.isel(x= 0,y= 0), ccrs.Geodetic())
        self.xlim['se'],self.ylim['se'] = \
            hrrr_projection.transform_point(
                    lon.isel(x=-1,y= 0), lat.isel(x=-1,y= 0), ccrs.Geodetic())
        self.xlim['ne'],self.ylim['ne'] = \
            hrrr_projection.transform_point(
                    lon.isel(x=-1,y=-1), lat.isel(x=-1,y=-1), ccrs.Geodetic())
        self.xlim['nw'],self.ylim['nw'] = \
            hrrr_projection.transform_point(
                    lon.isel(x= 0,y=-1), lat.isel(x= 0,y=-1), ccrs.Geodetic())

        # SANITY CHECK: our transformed grid is Cartesian
        assert np.allclose(self.xlim['sw'], self.xlim['nw'])
        assert np.allclose(self.xlim['se'], self.xlim['ne'])
        assert np.allclose(self.ylim['sw'], self.ylim['se'])
        assert np.allclose(self.ylim['nw'], self.ylim['ne'])

        # 1-D x array from y=0
        x1 = hrrr_projection.transform_points(ccrs.Geodetic(),
                                              lon.isel(y=0), lat.isel(y=0))
        assert np.allclose(x1[:,1], x1[0,1]) # y values are ~constant
        self.x1 = x1[:,0]

        # 1-D y array from x=0
        y1 = hrrr_projection.transform_points(ccrs.Geodetic(),
                                              lon.isel(x=0), lat.isel(x=0))
        assert np.allclose(y1[:,0], y1[0,0]) # x values are ~constant
        self.y1 = y1[:,1]

        # create dimension coordinates
        self.ds = self.ds.assign_coords(x=self.x1, y=self.y1)

        # initialize output grids
        self.xg = None
        self.yg = None
        self.xg_u = None
        self.yg_u = None
        self.xg_v = None
        self.yg_v = None

    def __getitem__(self,key):
        return self.ds[key]

    def inventory(self):
        return self.H.inventory()

    def clip(self,xmin,xmax,ymin,ymax,inplace=False):
        """Clip the dataset based on x,y ranges in HRRR projected
        coordinates. If `inplace==False`, return a copy of the clipped
        dataset.
        """
        xlo = self.x1[self.x1 < xmin][-1]
        xhi = self.x1[self.x1 > xmax][0]
        ylo = self.y1[self.y1 < ymin][-1]
        yhi = self.y1[self.y1 > ymax][0]
        ds = self.ds.sel(x=slice(xlo,xhi), y=slice(ylo,yhi))
        ds = ds.rename_dims(x='west_east',
                            y='south_north',
                            hybrid='bottom_top')
        if inplace:
            self.ds = ds
        else:
            return ds

    def _compare_arrays(self,arr1,arr2,checktype):
        if isinstance(arr1, xr.DataArray):
            arr1 = arr1.values
        if isinstance(arr2, xr.DataArray):
            arr2 = arr2.values
        if checktype == 'assert':
            assert np.allclose(arr1, arr2)
        elif checktype == 'warn':
            if not np.allclose(arr1, arr2):
                abserr = np.abs(arr2 - arr1)
                relerr = np.abs((arr2 - arr1) / arr1)
                print(f'\x1b[31mWARNING: abserr={np.max(abserr):g} relerr={np.max(relerr)}\x1b[0m')
        else:
            print('Skipping check, unknown type=',checktype)

    def calculate(self,check='assert'):
        """Do all calculations to provide a consistent wrf-like dataset

        `check` can be "warn" or "assert"
        """
        self.interpolate_na(inplace=True)
        self.derive_fields(check,inplace=True)
        self.calc_real(inplace=True)
        self.calc_perts(check,inplace=True)

    def interpolate_na(self,inplace=False):
        """Linearly interpolate between hybrid levels to remove any
        NaNs. If `inplace==False`, return a copy of the interpolated
        dataset.
        """
        if inplace:
            ds = self.ds
        else:
            ds = self.ds.copy()
        for varn in self.ds.variables:
            try:
                nnan = np.count_nonzero(~np.isfinite(ds[varn]))
            except TypeError:
                continue
            if nnan > 0:
                if self.verbose:
                    print(varn,nnan,'NaNs')
                ds[varn] = ds[varn].interpolate_na('bottom_top')
        if not inplace:
            return ds

    def derive_fields(self,check='assert',inplace=False):
        """Calculate additional field quantities. If `inplace==False`,
        return a copy of the updated dataset.

        Calculated quantities include:
        - moist potential temperature (THM)
        - dry potential temperature (T)
        - water vapor mixing ratio (QVAPOR)
        - vertical velocity (W)
        - pressure at top of domain (PTOP)
        """
        # pull out working vars
        omega = self.ds['w']
        p_tot = self.ds['pres']
        Tair  = self.ds['t']
        q     = self.ds['q']
        gh    = self.ds['gh']

        if inplace:
            self.ds = self.ds.drop_vars(['w','pres','t','q','gh'])
            ds = self.ds
        else:
            ds = self.ds.copy()
            ds = ds.drop_vars(['w','pres','t','q','gh'])

        # water vapor mixing ratio, from definition of specified humidity
        qv = q / (1-q)
        ds['QVAPOR'] = qv

        # partial density of dry air (moisture reduces rho_d)
        rho_d = p_tot / (R_d * Tair) / (1 + R_v/R_d*qv)
        rho_m = rho_d * (1 + qv)

        # partial pressure of dry air
        p_dry = rho_d * R_d * Tair

        # perturbation _dry_ potential temperature [K]
        th_d = Tair * (p_0/p_tot)**(R_d/Cp_d)
        th_m = th_d * (1 + R_v/R_d*qv)
        ds['T'] = th_d - 300.0
        ds['THM'] = th_m - 300.0

        # total density of a parcel of air
        qt = ds['QVAPOR'] + ds['QCLOUD'] + ds['QRAIN']
        rho_t = rho_d * (1 + qt)

        # recover vertical velocity from hydrostatic equation
        ds['W'] = get_w_from_omega(omega, rho_m)

        # extrapolate pressure to top face
        p1 = p_tot.isel(bottom_top=-2).values
        p2 = p_tot.isel(bottom_top=-1).values
        ptop_faces = p2 + 0.5*(p2-p1)
        ptop = ptop_faces.max()
        ds['P_TOP'] = ptop

        # save for later
        self.p_dry = p_dry
        self.p_tot = p_tot
        self.rho_d = rho_d
        self.Tair = Tair
        self.gh = gh

        if check:
            self._compare_arrays(getPgivenRTh(rho_d*th_m),
                                 getPgivenRTh(rho_d*th_d,qv=qv),
                                 check)
            self._compare_arrays(getPgivenRTh(rho_d*th_m), p_tot, check)

            p_vap = rho_d*qv * R_v * Tair # vapor pressure
            self._compare_arrays(p_tot, p_dry + p_vap, check)

            eps = R_d / R_v
            self._compare_arrays(
                rho_m,
                p_tot/(R_d*Tair) * (1. - p_vap/p_tot*(1-eps)), # from sum of partial densities
                check)

        if not inplace:
            return ds

    def calc_real(self,eta=hrrr_eta,inplace=False):
        """Calculate additional functions and constants like WRF
        real.exe. Hybrid coordinate functions `C1`, `C2`, `C3`, and `C4`
        -- at mass levels/cell centers ("half") and at staggered levels
        ("full") -- are all column functions that are known a priori and
        do not vary in time. This will initialize the base state like
        real.exe as well.
        """
        if inplace:
            ds = self.ds
        else:
            ds = self.ds.copy()

        real = RealInit(ds['HGT'], eta_levels=eta, ptop=ds['P_TOP'])
        self.real = real

        # hybrid coordinate functions
        ds['C1H'] = real.C1h
        ds['C2H'] = real.C2h
        ds['C3H'] = real.C3h
        ds['C4H'] = real.C4h
        ds['C1F'] = real.C1f
        ds['C2F'] = real.C2f
        ds['C3F'] = real.C3f
        ds['C4F'] = real.C4f

        # inverse difference in full eta levels
        ds['RDNW'] = real.rdnw

        if not inplace:
            return ds

    def calc_perts(self,check='assert',inplace=False):
        """Calculate all perturbational (and remaining base state)
        quantities.
        """
        if inplace:
            ds = self.ds
        else:
            ds = self.ds.copy()

        ds['PB'] = self.real.pb
        ds['P'] = self.p_tot - ds['PB'] # perturbation

        ds['ALB'] = self.real.alb
        ds['AL'] = 1.0/self.rho_d - ds['ALB'] # perturbation

        # Set perturbation geopotential such that when destaggered we
        # recover the original geopotential heights. Note: ph[k=0] = 0
        ds['PHB'] = self.real.phb
        ds['PH'] = 0.0 * self.real.phb
        for k in range(1,self.ds.dims['bottom_top_stag']):
            ph_lo = ds['PH'].isel(bottom_top_stag=k-1)
            phb_lo = ds['PHB'].isel(bottom_top_stag=k-1)
            phb_hi = ds['PHB'].isel(bottom_top_stag=k)
            gh_avg = self.gh.isel(bottom_top=k-1)
            # (ph_lo+phb_lo + ph_hi+phb_hi) / (2*g) = gh_avg
            ph_hi = 2*CONST_GRAV*gh_avg - ph_lo - phb_hi - phb_lo
            ds['PH'].loc[dict(bottom_top_stag=k)] = ph_hi

        ds['MUB'] = self.real.mub
        ds['MU'] = (self.p_dry.isel(bottom_top=0)
                    - ds['C4F'].isel(bottom_top_stag=0)
                    - ds['P_TOP']) / ds['C3F'].isel(bottom_top_stag=0) - ds['MUB']

        if check:
            zf = (ds['PH'] + ds['PHB']) / CONST_GRAV
            zh = 0.5*(get_hi_faces(zf) + get_lo_faces(zf))
            self._compare_arrays(zh, self.gh, check)

        if not inplace:
            return ds

    def interpxy(self,name,xi,yi,dtype=float):
        """Linearly interpolate to points xi, yi"""
        da = self.ds[name].astype(dtype)
        xdim = [dim for dim in da.dims if dim.startswith('west_east')][0]
        ydim = [dim for dim in da.dims if dim.startswith('south_north')][0]
        try:
            zdim = [dim for dim in da.dims if dim.startswith('bottom_top')][0]
        except IndexError:
            zdim = None
        if zdim:
            dims = [xdim,ydim,zdim]
        else:
            dims = [xdim,ydim]

        if self.verbose:
            print(f'Interpolating from {da.name} with dims {dims}')
        vals = da.transpose(*dims).values
        interpfun = RegularGridInterpolator((da.x,da.y),vals)
        interppts = np.stack([xi.ravel(), yi.ravel()], axis=-1)
        interpvals = interpfun(interppts)

        shape = list(xi.shape)
        if zdim:
             shape.append(da.sizes[zdim])
        interpvals = interpvals.reshape(shape)

        interpda = xr.DataArray(interpvals, dims=dims)
        return interpda.transpose(*dims[::-1]) # reverse dims to look like WRF

    def set_output_grid(self,grid):
        """Calculate the output surface grid points in the HRRR
        projection
        """
        self.grid = grid

        xg,   yg   = np.meshgrid(grid.x_destag, grid.y_destag, indexing='ij')
        xg_u, yg_u = np.meshgrid(grid.x       , grid.y_destag, indexing='ij')
        xg_v, yg_v = np.meshgrid(grid.x_destag, grid.y       , indexing='ij')

        pts = hrrr_projection.transform_points(grid.proj, xg, yg)
        self.xg  = pts[:,:,0]
        self.yg  = pts[:,:,1]

        pts_u = hrrr_projection.transform_points(grid.proj, xg_u, yg_u)
        self.xg_u  = pts_u[:,:,0]
        self.yg_u  = pts_u[:,:,1]

        pts_v = hrrr_projection.transform_points(grid.proj, xg_v, yg_v)
        self.xg_v  = pts_v[:,:,0]
        self.yg_v  = pts_v[:,:,1]

        # HRRR's U and V are relative to HRRR's grid; the output grid's axes are turned
        # from HRRR's by an angle that varies with longitude unless the two projections
        # are the same (24*sin(38.5 deg) = 15 deg at 121.5W for an output grid centered
        # there). cos and sin of that angle at the U and V points:
        self.cosa_u, self.sina_u = self._axis_angle(grid, xg_u, yg_u)
        self.cosa_v, self.sina_v = self._axis_angle(grid, xg_v, yg_v)

    @staticmethod
    def _axis_angle(grid, x, y, eps=1.0):
        """cos and sin of the angle from HRRR's x axis to the output grid's x axis at
        output points (x, y), from a short segment along the output x axis mapped to
        HRRR's coordinates (both projections are conformal)"""
        p0 = hrrr_projection.transform_points(grid.proj, x - eps, y)
        p1 = hrrr_projection.transform_points(grid.proj, x + eps, y)
        ddx = p1[..., 0] - p0[..., 0]
        ddy = p1[..., 1] - p0[..., 1]
        ds = np.hypot(ddx, ddy)
        return ddx / ds, ddy / ds

    def output_winds(self, idxs=(slice(None), slice(None)), dtype=float):
        """U at the output U points and V at the output V points (the subset idxs of
        each, as (west_east, south_north) indices), both relative to the output grid's
        axes. Each is rotated from HRRR's grid-relative components interpolated to its
        own points."""
        def rotated(xi, yi, cosa, sina, comp):
            u = self.interpxy('U', xi, yi, dtype=dtype)
            v = self.interpxy('V', xi, yi, dtype=dtype)
            c = xr.DataArray(cosa.T.astype(dtype), dims=('south_north', 'west_east'))
            s = xr.DataArray(sina.T.astype(dtype), dims=('south_north', 'west_east'))
            out = (c*u + s*v) if comp == 'U' else (c*v - s*u)
            return out.transpose(*u.dims)

        U = rotated(self.xg_u[idxs], self.yg_u[idxs],
                    self.cosa_u[idxs], self.sina_u[idxs], 'U')
        V = rotated(self.xg_v[idxs], self.yg_v[idxs],
                    self.cosa_v[idxs], self.sina_v[idxs], 'V')
        return U, V


    def to_wrfinput(self,dtype=float):
        """Create a new Dataset with HRRR fields interpolated to the
        input grid points

        The file has the variables and global attributes ERF's WRFInput reader
        requires, except the land-use and soil categories IVGTYP and ISLTYP, which HRRR
        does not give: add those (and the other static land fields) from a geo_em file
        with terrain_remap.add_geogrid_land_fields.
        """
        # NestedGrids.calc_lat_lon returns one array per level (since 2d2b8f9); level 0 here
        lat  , lon   = [a[0] for a in self.grid.calc_lat_lon()]
        lat_u, lon_u = [a[0] for a in self.grid.calc_lat_lon('U')]
        lat_v, lon_v = [a[0] for a in self.grid.calc_lat_lon('V')]

        msf   = self.grid.calc_msf(lat)
        msf_u = self.grid.calc_msf(lat_u)
        msf_v = self.grid.calc_msf(lat_v)

        # create dataset with coordinates
        inp = xr.Dataset({
            'XLAT' :   (('south_north','west_east'), lat.astype(dtype)),
            'XLONG':   (('south_north','west_east'), lon.astype(dtype)),
            'XLAT_U' : (('south_north','west_east_stag'), lat_u.astype(dtype)),
            'XLONG_U': (('south_north','west_east_stag'), lon_u.astype(dtype)),
            'XLAT_V' : (('south_north_stag','west_east'), lat_v.astype(dtype)),
            'XLONG_V': (('south_north_stag','west_east'), lon_v.astype(dtype)),
        })
        inp['Times'] = bytes(self.datetime.strftime('%Y-%m-%d_%H:%M:%S'),'utf-8')

        # staggered velocity fields, relative to the output grid
        Ugrid, Vgrid = self.output_winds(dtype=dtype)
        inp['U'] = Ugrid.rename(west_east='west_east_stag')
        inp['V'] = Vgrid.rename(south_north='south_north_stag')

        # interpolate fields that aren't staggered in x,y
        unstag_interp_vars = [
            'W',
            'ALB',
            'AL',
            'T',
            'THM',
            'PH',
            'PHB',
            'PB',
            'P',
            'SST',
            'PSFC',
            'LANDMASK',
            'MUB',
            'QVAPOR',
            'QCLOUD',
            'QRAIN',
        ]
        # ice species (QICE/QSNOW/QGRAUP), carried only when the snapshot provides them
        unstag_interp_vars += [v for v in ('QICE', 'QSNOW', 'QGRAUP') if v in self.ds]
        for varn in unstag_interp_vars:
            inp[varn] = self.interpxy(varn, self.xg, self.yg, dtype=dtype)

        # these are already on the output grid
        # note: MAPFAC_U == MAPFAC_UX == MAPFAC_UY, etc
        inp['MAPFAC_UY'] = (('south_north', 'west_east_stag'), msf_u.astype(dtype))
        inp['MAPFAC_VY'] = (('south_north_stag', 'west_east'), msf_v.astype(dtype))
        inp['MAPFAC_MY'] = (('south_north', 'west_east'), msf.astype(dtype))
        inp['MAPFAC_U'] = inp['MAPFAC_UY']
        inp['MAPFAC_V'] = inp['MAPFAC_VY']
        inp['MAPFAC_M'] = inp['MAPFAC_MY']

        # HRRR's surface temperature is the skin temperature, over land and water alike
        inp['TSK'] = inp['SST']

        # these only vary with height, no horizontal interp needed
        inp['C1H'] = self.ds['C1H'].astype(dtype)
        inp['C2H'] = self.ds['C2H'].astype(dtype)
        inp['C1F'] = self.ds['C1F'].astype(dtype)
        inp['C2F'] = self.ds['C2F'].astype(dtype)
        inp['RDNW'] = self.ds['RDNW'].astype(dtype)

        # add time dimension
        inp = inp.expand_dims('Time',axis=0)

        # make lat,lon data vars into coordinates, remove the rest
        inp = inp.drop_vars(inp.coords)
        inp = inp.assign_coords({'XLAT'   : inp['XLAT'],
                                 'XLONG'  : inp['XLONG'],
                                 'XLAT_U' : inp['XLAT_U'],
                                 'XLONG_U': inp['XLONG_U'],
                                 'XLAT_V' : inp['XLAT_V'],
                                 'XLONG_V': inp['XLONG_V']})

        inp.attrs.update(self._wrfinput_attrs())
        return inp

    def _wrfinput_attrs(self):
        """The global attributes of a wrfinput file that describe the grid"""
        grid = self.grid
        attrs = {
            'WEST-EAST_GRID_DIMENSION': grid.nx[0] + 1,
            'SOUTH-NORTH_GRID_DIMENSION': grid.ny[0] + 1,
            'BOTTOM-TOP_GRID_DIMENSION': self.ds.sizes['bottom_top_stag'],
            'DX': float(grid.dx[0]),
            'DY': float(grid.dy[0]),
            'SIMULATION_START_DATE': self.datetime.strftime('%Y-%m-%d_%H:%M:%S'),
            'USE_THETA_M': 1,
            'GRID_ID': 1,
            'PARENT_ID': 0,
            'I_PARENT_START': 1,
            'J_PARENT_START': 1,
            'PARENT_GRID_RATIO': 1,
        }
        if hasattr(grid, 'truelat1'):  # LambertConformalGrid
            truelat2 = grid.truelat1 if grid.truelat2 is None else grid.truelat2
            attrs.update({
                'MAP_PROJ': 1,
                'TRUELAT1': float(grid.truelat1),
                'TRUELAT2': float(truelat2),
                'STAND_LON': float(grid.proj.proj4_params['lon_0']),
                'CEN_LAT': float(grid.ref_lat),
                'CEN_LON': float(grid.ref_lon),
                'MOAD_CEN_LAT': float(grid.ref_lat),
            })
        return attrs

    def to_wrfbdy(self,bdy_width,dtype=float):
        """Create a new Dataset with HRRR fields interpolated to the
        input grid points on the specified boundary

        This is a stripped down version of to_wrfinput but with mass-
        weighting for the field variables. It holds the boundary values at
        this snapshot's time only; combine_wrfbdy joins the snapshots into a
        wrfbdy file with the tendencies ERF needs.
        """
        ib = {
            'lo': slice(0,bdy_width),
            'hi': slice(-bdy_width,None),
        }
        bndry = {
            # dims: west_east*, south_north*
            'BXS': (ib['lo'], slice(None)),
            'BXE': (ib['hi'], slice(None)),
            'BYS': (slice(None), ib['lo']),
            'BYE': (slice(None), ib['hi']),
        }
        width_dim = {
            'BXS': 'west_east',
            'BXE': 'west_east',
            'BYS': 'south_north',
            'BYE': 'south_north',
        }

        # NestedGrids.calc_lat_lon returns one array per level (since 2d2b8f9); level 0 here
        lat_u = self.grid.calc_lat_lon('U')[0][0]
        lat_v = self.grid.calc_lat_lon('V')[0][0]

        # create data subsets for each boundary
        bdy = {}
        for bname,idxs in bndry.items():
            ds = xr.Dataset()

            # staggered velocity fields, relative to the output grid
            Ugrid, Vgrid = self.output_winds(idxs, dtype=dtype)
            ds['U'] = Ugrid.rename(west_east='west_east_stag')
            ds['V'] = Vgrid.rename(south_north='south_north_stag')

            # interpolate fields (a subset of wrfinput) that aren't staggered
            # in x,y
            unstag_interp_vars = [
                'W',
                'PH',
                'T',
                'MU',
                'MUB', # needed to couple the other quantities
                'QVAPOR',
                'QCLOUD',
                'QRAIN',
            ]
            unstag_interp_vars += [v for v in ('QICE', 'QSNOW', 'QGRAUP') if v in self.ds]
            for varn in unstag_interp_vars:
                ds[varn] = self.interpxy(varn, self.xg[idxs], self.yg[idxs], dtype=dtype)
            # T_B* is the perturbation MOIST potential temperature (THM), as WRF writes it
            # with use_theta_m=1 and as ERF reads it (ERF_ReadFromWRFBdy.cpp, "Convert
            # perturbational moist pot. temp."), not the dry perturbation.
            ds['T'] = self.interpxy('THM', self.xg[idxs], self.yg[idxs], dtype=dtype)

            # setup map scale factors
            sn_ew_idxs = idxs[::-1]
            msf_u = self.grid.calc_msf(lat_u[sn_ew_idxs])
            msf_v = self.grid.calc_msf(lat_v[sn_ew_idxs])
            ds['MAPFAC_U'] = (('south_north', 'west_east_stag'), msf_u.astype(dtype))
            ds['MAPFAC_V'] = (('south_north_stag', 'west_east'), msf_v.astype(dtype))

            # these column functions are needed to couple all quantities (except MU)
            ds['C1H'] = self.ds['C1H'].astype(dtype)
            ds['C2H'] = self.ds['C2H'].astype(dtype)
            ds['C1F'] = self.ds['C1F'].astype(dtype)
            ds['C2F'] = self.ds['C2F'].astype(dtype)

            # calculate coupled fields
            vars_to_couple = [varn for varn in ds.data_vars
                              if not varn.startswith('MU') and
                                 not varn.startswith('MAPFAC') and
                                 not varn.startswith('C1') and
                                 not varn.startswith('C2')]
            for varn in vars_to_couple:
                # this dimension may or may not be staggered
                bw_dim = [dim for dim in ds[varn].dims
                          if dim.startswith(width_dim[bname])][0]
                if self.verbose:
                    print(f'Coupling {varn} on {bname} (bdy_width dim: {bw_dim})')
                for w in range(bdy_width):
                    coupled = get_mass_weighted(varn, ds, **{bw_dim:w})
                    ds[varn].loc[dict({bw_dim:w})] = coupled

            bdy[bname] = ds

        # create combined dataset
        ds = xr.Dataset({
            'Times': ('Time',
                      [bytes(self.datetime.strftime('%Y-%m-%d_%H:%M:%S'),'utf-8')])
        })
        output_vars = ['U','V','W','PH','T','MU','QVAPOR','QCLOUD','QRAIN']
        output_vars += [v for v in ('QICE', 'QSNOW', 'QGRAUP') if v in self.ds]
        for varn in output_vars:
            for bname,idxs in bndry.items():
                # get all the buffer region planes
                if varn=='MU':
                    lat_dim = we_dim if width_dim[bname]==sn_dim else sn_dim
                    mu = bdy[bname]['MU'].isel({'west_east': idxs[0],
                                                'south_north': idxs[1]})
                    mu = mu.rename({width_dim[bname]:'bdy_width'})
                    mu = mu.transpose('bdy_width',lat_dim)
                    if bname in ('BXE', 'BYE'):
                        # bdy_width index 0 is the OUTERMOST cell on every side (WRF
                        # convention; ERF reads x_hi/y_hi at bigEnd - i, ERF_ReadFromWRFBdy.cpp).
                        # slice(-bdy_width, None) gives the hi sides innermost-first, so reverse.
                        mu = mu.isel(bdy_width=slice(None, None, -1))
                    ds[f'MU_{bname}'] = mu.expand_dims('Time',axis=0)
                else:
                    # these dimensions may or may not be staggered
                    we_dim = [dim for dim in bdy[bname][varn].dims
                              if dim.startswith('west_east')][0]
                    sn_dim = [dim for dim in bdy[bname][varn].dims
                              if dim.startswith('south_north')][0]
                    bt_dim = [dim for dim in bdy[bname][varn].dims
                              if dim.startswith('bottom_top')][0]
                    bw_dim = [dim for dim in bdy[bname][varn].dims
                              if dim.startswith(width_dim[bname])][0]
                    lat_dim = we_dim if bw_dim==sn_dim else sn_dim
                    fld = bdy[bname][varn].isel({we_dim: idxs[0],
                                                 sn_dim: idxs[1]})
                    fld = fld.rename({bw_dim:'bdy_width'})
                    fld = fld.transpose('bdy_width',bt_dim,lat_dim)
                    if bname in ('BXE', 'BYE'):
                        # hi sides outermost-first, see MU above
                        fld = fld.isel(bdy_width=slice(None, None, -1))
                    ds[f'{varn}_{bname}'] = fld.expand_dims('Time',axis=0)
        # T_B* is moist potential temperature (see above); without this attribute ERF
        # takes it as dry
        ds.attrs['USE_THETA_M'] = 1
        return ds


WRFBDY_THIS_TIME = 'md___thisbdytimee_x_t_d_o_m_a_i_n_m_e_t_a_data_'
WRFBDY_NEXT_TIME = 'md___nextbdytimee_x_t_d_o_m_a_i_n_m_e_t_a_data_'


def combine_wrfbdy(snapshots):
    """Join the single-time datasets from to_wrfbdy into a wrfbdy file

    As WRF's real.exe does, record n holds the boundary values X_B* at time n
    and the tendencies X_BT* = (X_B*[n+1] - X_B*[n]) / interval, so N
    snapshots, equally spaced in time, give N - 1 records that span the N
    times. ERF reads each later boundary time from the record before it and
    its tendencies, so it needs the tendencies at every record.

    ERF also requires the column pressure perturbation PC_B*, which it does
    not use; it is written as zero.
    """
    if len(snapshots) < 2:
        raise ValueError('combine_wrfbdy needs at least two snapshots to form tendencies')
    ds = xr.concat(snapshots, 'Time')
    ds = ds.drop_vars(list(ds.coords))
    for side in ('BXS', 'BXE', 'BYS', 'BYE'):
        if f'PC_{side}' not in ds:
            ds[f'PC_{side}'] = 0.0 * ds[f'MU_{side}']
    times = [t.decode() if isinstance(t, bytes) else str(t) for t in ds['Times'].values]
    epoch = np.array([np.datetime64(t.replace('_', 'T'), 's') for t in times])
    steps = np.diff(epoch).astype(float)
    if np.any(steps <= 0) or np.any(steps != steps[0]):
        raise ValueError(f'wrfbdy snapshots must be equally spaced in time, got {times}')
    interval = steps[0]

    bdy_vars = [v for v in ds.data_vars
                if v.rsplit('_', 1)[-1] in ('BXS', 'BXE', 'BYS', 'BYE')]
    out = ds.isel(Time=slice(0, -1))
    for varn in bdy_vars:
        prefix, side = varn.rsplit('_', 1)
        tend = (ds[varn].isel(Time=slice(1, None)).values
                - ds[varn].isel(Time=slice(0, -1)).values) / interval
        out[f'{prefix}_BT{side[1:]}'] = (ds[varn].dims, tend.astype(ds[varn].dtype))
    out[WRFBDY_THIS_TIME] = ('Time', ds['Times'].values[:-1])
    out[WRFBDY_NEXT_TIME] = ('Time', ds['Times'].values[1:])
    out.attrs = dict(snapshots[0].attrs)
    return out


def get_mass_weighted(varname,ds,**dims):
    """Calculate the coupled or "mass weighted" field quantities

    `dims` should be a single key=value pair used to select a boundary
    plane. Planes on the high end should be selected with negative
    indices.

    Notes:
    - The mass-weighted U and V are located at their respective
      staggered locations
    - The cell-centered column mass MU+MUB is staggered by averaging
      interior values to faces and extrapolating values to boundary
      faces

    See https://forum.mmm.ucar.edu/threads/definitions-of-_btxe-and-_bxe-in-wrfbdy-output.187/#post-23322
    E.g., the boundary values (the BXE, BYE, BXS, BYS arrays) for
    the moist fields would be
        qv(i,k,j)*C1(k) * ( mub(i,j) + mu(i,j) ) + C2(k).
    """
    assert len(dims.keys()) == 1, 'Can only specify one boundary coordinate at a time'

    da = ds[varname].isel(**dims)

    # get unstag_dim, idx, bdy_width
    for dim,idx in dims.items():
        if dim.endswith('_stag'):
            unstag_dim = dim[:-5]
        else:
            unstag_dim = dim
    low_end = (idx >= 0)
    bdy_width = idx if low_end else -idx-1

    mut = (ds['MUB']+ds['MU']).isel({unstag_dim:idx})
    if varname == 'U':
        # stagger in west-east direction
        if dim == 'west_east_stag' and bdy_width > 0:
            idx1 = bdy_width - 1
            if not low_end:
                idx1 = -idx1 - 1
            mut1 = (ds['MUB']+ds['MU']).isel({unstag_dim:idx1})
            mut = 0.5 * (mut + mut1)
        elif dim == 'south_north':
            mut = xr.concat([mut,mut.isel(west_east=-1)],'west_east')
            mut = mut.rename(west_east='west_east_stag')
            mut.loc[dict(west_east_stag=slice(1,-1))] = \
                    0.5 * (mut.isel(west_east_stag=slice(1,-1)) +
                           mut.isel(west_east_stag=slice(0,-2)))
    elif varname == 'V':
        # stagger in south-north direction
        if dim == 'south_north_stag' and bdy_width > 0:
            idx1 = bdy_width - 1
            if not low_end:
                idx1 = -idx1 - 1
            mut1 = (ds['MUB']+ds['MU']).isel({unstag_dim:idx1})
            mut = 0.5 * (mut + mut1)
        elif dim == 'west_east':
            mut = xr.concat([mut,mut.isel(south_north=-1)],'south_north')
            mut = mut.rename(south_north='south_north_stag')
            mut.loc[dict(south_north_stag=slice(1,-1))] = \
                    0.5 * (mut.isel(south_north_stag=slice(1,-1)) +
                           mut.isel(south_north_stag=slice(0,-2)))

    if 'bottom_top' in da.dims:
        C1 = ds['C1H']
        C2 = ds['C2H']
    elif 'bottom_top_stag' in da.dims:
        C1 = ds['C1F']
        C2 = ds['C2F']
    else:
        print('wtf')

    # da    = f(z, x_or_y)
    # mut   = f(x_or_y)
    # C1,C2 = f(z)
    coupled = da * (C1*mut + C2)
    if varname == 'PH':
        # ERF un-couples PH_B* by the column mass alone, dpht = PH_B/mu + PHB
        # (ERF_ReadFromWRFBdy.cpp), not by (C1F mu + C2F). Couple it the same way, or the
        # boundary density ERF reconstructs from PH is biased low aloft (a few percent).
        coupled = da * mut

    # couple momenta to inverse map factors
    if varname == 'U':
        coupled /= ds['MAPFAC_U'].isel(**dims)
    elif varname == 'V':
        coupled /= ds['MAPFAC_V'].isel(**dims)

    return coupled
