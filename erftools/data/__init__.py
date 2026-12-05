"""Data files shipped with erftools, and a loader for the text tables among them.

typical_atmosphere/{pressure,temp,theta}_vs_z_actual.txt
    a typical atmosphere: pressure [mbar], temperature [K] and potential temperature [K]
    against height [m] (two columns: the quantity, then z)
US_state_borders_coordinates.txt
    the US state borders as longitude, latitude, 0 (one point per line)
"""
from importlib import resources

import numpy as np


def data_file(name):
    """The data file name (a path relative to erftools/data), as an importlib Traversable."""
    return resources.files(__name__).joinpath(name)


def load_txt(name, **kwargs):
    """numpy.loadtxt of the data file name, wherever erftools is installed or run from."""
    with data_file(name).open("r") as f:
        return np.loadtxt(f, **kwargs)
