"""Moist thermodynamics helpers."""
import numpy as np


def p_sat(temp):
    """Saturation vapor pressure [hPa] at temperature temp [K]: over water above 0 C and over
    ice at or below it (Magnus forms)."""
    tC = temp - 273.15
    mask_positive = tC > 0.0
    mask_negative = ~mask_positive
    ps = np.zeros_like(temp)
    ps[mask_positive] = 6.112 * np.exp(17.62 * tC[mask_positive] / (tC[mask_positive] + 243.12))
    ps[mask_negative] = 6.112 * np.exp(22.46 * tC[mask_negative] / (tC[mask_negative] + 272.62))
    return ps


def state_on_pressure_level(temp, rh, p):
    """(qv, theta, rhod) from temperature temp [K] and relative humidity rh [%] on a pressure
    level p [hPa]: the water vapor mixing ratio, the potential temperature [K] and the dry air
    density [kg/m^3], by the expressions the GFS readers use (R_d = 287, c_p = 1004.5)."""
    pv = np.clip(rh, 0.0, None) / 100.0 * p_sat(temp)
    qv = 0.622 * pv / (p - pv)
    theta = temp * (1000.0 / p) ** (287.0 / 1004.5)
    rhod = p * 100.0 / (287.0 * temp * (1.0 + 1.6 * qv))
    return qv, theta, rhod
