"""The xarray backends erftools opens files with, named by class (erf-model/erftools#121).

``xr.open_dataset(path)`` with no engine, or with an engine name xarray does not build in (``'cfgrib'``), imports every
installed ``xarray.backends`` plugin to choose one. In some environments two of those plugins, cfgrib and metpy's GINI
reader, crash the interpreter at exit when both are loaded, after the program's own work is done, so a test run that
reports OK still exits 139. Passing the backend class makes xarray use it directly and load no other plugin, in every
xarray version erftools supports. netCDF4 is an erftools dependency; cfgrib, for GRIB, is optional and imported only when
a GRIB file is read.
"""
import xarray as xr

#: netCDF files (classic, 64-bit offset and netCDF-4/HDF5): ARM data, wrfinput, geo_em, erftools' own data files
NETCDF4 = xr.backends.NetCDF4BackendEntrypoint


def cfgrib_engine():
    """The cfgrib backend class, for GRIB files (HRRR); imported here, so cfgrib stays optional."""
    from cfgrib.xarray_plugin import CfGribBackend
    return CfGribBackend
