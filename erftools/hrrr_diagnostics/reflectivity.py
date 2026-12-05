"""Radar reflectivity from rain, snow and graupel mixing ratios."""
import numpy as np


def reflectivity_dbz(rho_air, tmk, qra, qsn, qgr, in0r=1, in0s=1, in0g=1, iliqskin=1):
    """Equivalent radar reflectivity [dBZ], with the intercept parameters and bright-band
    factor of WRF's post-processing (the ``dbz`` diagnostic of RIP and wrf-python).

    Parameters
    ----------
    rho_air : air density [kg m-3]
    tmk : temperature [K]
    qra, qsn, qgr : rain, snow and graupel mixing ratios [kg kg-1]
    in0r, in0s, in0g : 1 for variable intercepts of rain, snow and graupel, 0 for constant ones
    iliqskin : 1 to treat snow and graupel above freezing as liquid-skinned (bright band)

    All arrays have the same shape. Values below 0.01 mm6 m-3 are floored there (-20 dBZ).
    """
    rho_air = np.asarray(rho_air, dtype=float)
    tmk = np.asarray(tmk, dtype=float)
    qra = np.asarray(qra, dtype=float)
    qsn = np.asarray(qsn, dtype=float)
    qgr = np.asarray(qgr, dtype=float)

    pi = np.pi
    rhowat = 1000.0
    rho_r, rho_s, rho_g = 1000.0, 100.0, 400.0
    celkel = 273.15
    alpha = 0.224
    gamma_seven = 720.0
    rn0_r, rn0_s, rn0_g = 8.0e6, 2.0e7, 4.0e6
    r1 = 1.0e-15
    ron2 = 1.0e10
    gon = 5.0e7
    ron_min = 8.0e6
    ron_qr0 = 1.0e-4
    ron_delqr0 = 0.25 * ron_qr0
    ron_const1r = 0.5 * (ron2 - ron_min)
    ron_const2r = 0.5 * (ron2 + ron_min)

    factor_r = gamma_seven * 1.0e18 * (1.0 / (pi * rho_r)) ** 1.75
    factor_s = (gamma_seven * 1.0e18 * (1.0 / (pi * rho_s)) ** 1.75
                * (rho_s / rhowat) ** 2 * alpha)
    factor_g = (gamma_seven * 1.0e18 * (1.0 / (pi * rho_g)) ** 1.75
                * (rho_g / rhowat) ** 2 * alpha)

    # Bright band: snow and graupel above freezing reflect as water
    factorb_s = np.full_like(tmk, factor_s)
    factorb_g = np.full_like(tmk, factor_g)
    if iliqskin == 1:
        warm = tmk > celkel
        factorb_s[warm] = factor_s / alpha
        factorb_g[warm] = factor_g / alpha

    # Snow intercept
    sonv = np.full_like(tmk, rn0_s)
    if in0s == 1:
        temp_c = np.minimum(-0.001, tmk - celkel)
        sonv = np.minimum(2.0e8, 2.0e6 * np.exp(-0.12 * temp_c))

    # Graupel intercept
    gonv = np.full_like(tmk, rn0_g)
    if in0g == 1:
        mask = qgr > r1
        gonv[mask] = 2.38 * (pi * rho_g / (rho_air[mask] * qgr[mask])) ** 0.92
        gonv[mask] = np.clip(gonv[mask], 1.0e4, gon)

    # Rain intercept
    ronv = np.full_like(tmk, rn0_r)
    if in0r == 1:
        ronv[:] = ron2
        mask = qra > r1
        ronv_calc = ron_const1r * np.tanh((ron_qr0 - qra) / ron_delqr0) + ron_const2r
        ronv[mask] = ronv_calc[mask]

    z_e = (factor_r * (rho_air * qra) ** 1.75 / ronv ** 0.75
           + factorb_s * (rho_air * qsn) ** 1.75 / sonv ** 0.75
           + factorb_g * (rho_air * qgr) ** 1.75 / gonv ** 0.75)
    z_e = np.maximum(z_e, 0.01)
    return 10.0 * np.log10(z_e)


def column_max_dbz(rho_air, tmk, qra, qsn, qgr, axis=-1):
    """The maximum over each column (axis) of reflectivity_dbz: a composite reflectivity."""
    return np.max(reflectivity_dbz(rho_air, tmk, qra, qsn, qgr), axis=axis)
