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
