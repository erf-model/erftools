from .datalog import DataLog
from .surface import SurfaceHistory
from .profiles import AveragedProfiles

from .helpers import stagger_profile, destagger_profile

# Plotfile and Column read through yt, which erftools does not install. They are loaded on first use, so that the rest of this package
# (DataLog, the profiles, the station plots in .plotting) imports without yt.
_NEEDS_YT = {'Plotfile': '.pltfiles', 'Column': '.column'}


def _have_yt():
    import importlib.util
    try:
        return importlib.util.find_spec('yt') is not None
    except (ImportError, ValueError):          # yt blocked, or half-imported
        return False


# `from erftools.postprocessing import *` gives what it gave before: Plotfile and Column too, when yt is installed.
__all__ = ['DataLog', 'SurfaceHistory', 'AveragedProfiles', 'stagger_profile', 'destagger_profile'] + (list(_NEEDS_YT) if _have_yt() else [])


def __getattr__(name):
    if name in _NEEDS_YT:
        import importlib
        try:
            module = importlib.import_module(_NEEDS_YT[name], __name__)
        except ImportError as exc:
            raise ImportError(f'erftools.postprocessing.{name} reads plotfiles through yt: pip install yt') from exc
        return getattr(module, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    # Without yt, looking up Plotfile or Column raises ImportError, which would break inspect.getmembers() and help(), so they
    # are listed only when yt is installed.
    return sorted(list(globals()) + (list(_NEEDS_YT) if _have_yt() else []))
