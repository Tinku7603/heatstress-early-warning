"""
psychrometrics.py
=================

Exact, physics-based moist-air relationships used by every downstream heat
index. No fitted "magic" coefficients except where explicitly named and cited.

All temperatures are in degrees Celsius unless the name ends in `_k` (Kelvin).
All pressures / vapour pressures are in hectopascals (hPa == millibar).

References
----------
Buck, A. L. (1981). New equations for computing vapor pressure and enhancement
    factor. J. Appl. Meteorol., 20, 1527-1532.
Buck (1996), Buck Research CR-1A manual, Appendix 1 (updated coefficients).
WMO (2018). Guide to Instruments and Methods of Observation (WMO-No. 8), Ch. 4
    -- psychrometer equation and the psychrometric coefficient.
Stull, R. (2011). Wet-bulb temperature from relative humidity and air
    temperature. J. Appl. Meteorol. Climatol., 50, 2267-2269.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "ZERO_CELSIUS",
    "saturation_vapour_pressure",
    "vapour_pressure",
    "relative_humidity_from_dewpoint",
    "dewpoint_from_rh",
    "specific_humidity",
    "air_density",
    "latent_heat_vaporisation",
    "psychrometric_constant",
    "wet_bulb_temperature",
    "wet_bulb_stull",
]

ZERO_CELSIUS = 273.15  # K


# ---------------------------------------------------------------------------
# Saturation vapour pressure
# ---------------------------------------------------------------------------
def saturation_vapour_pressure(t_air, pressure_hpa=1013.25, over_ice=False):
    """Saturation vapour pressure of water in moist air [hPa].

    Uses the Buck (1996) formulation, which is accurate to better than 0.05 %
    over -40..+50 degC -- comfortably better than the Magnus/Tetens form that
    most heat-index code uses, and it includes the *enhancement factor* that
    corrects for the fact that we are in moist air rather than pure vapour.

    Parameters
    ----------
    t_air : float or array_like
        Air (dry-bulb) temperature [degC].
    pressure_hpa : float or array_like, default 1013.25
        Ambient (station) pressure [hPa]. Only affects the enhancement factor.
    over_ice : bool, default False
        Use the saturation curve over ice instead of over liquid water.

    Returns
    -------
    ndarray or float
        Saturation vapour pressure [hPa].
    """
    t = np.asarray(t_air, dtype=float)
    p = np.asarray(pressure_hpa, dtype=float)

    if over_ice:
        # Buck (1996), eq. over ice
        e_pure = 6.1115 * np.exp((23.036 - t / 333.7) * (t / (279.82 + t)))
        enhancement = 1.00022 + 3.83e-6 * p + 6.4e-10 * p * t * t
    else:
        # Buck (1996), eq. over liquid water
        e_pure = 6.1121 * np.exp((18.678 - t / 234.5) * (t / (257.14 + t)))
        enhancement = 1.00072 + 3.20e-6 * p + 5.9e-10 * p * t * t

    return e_pure * enhancement


def vapour_pressure(t_air, rh, pressure_hpa=1013.25):
    """Actual (partial) water-vapour pressure [hPa] from T and RH [%]."""
    rh_arr = np.asarray(rh, dtype=float)
    return saturation_vapour_pressure(t_air, pressure_hpa) * rh_arr / 100.0


def relative_humidity_from_dewpoint(t_air, t_dew, pressure_hpa=1013.25):
    """Relative humidity [%] from air and dew-point temperature [degC]."""
    e = saturation_vapour_pressure(t_dew, pressure_hpa)
    es = saturation_vapour_pressure(t_air, pressure_hpa)
    return 100.0 * e / es


def dewpoint_from_rh(t_air, rh, pressure_hpa=1013.25):
    """Dew-point temperature [degC] from air temperature and RH [%].

    Inverts the Magnus form of the Buck curve. Accurate to ~0.05 degC over the
    range that matters for heat stress work.
    """
    e = vapour_pressure(t_air, rh, pressure_hpa)
    e = np.maximum(np.asarray(e, dtype=float), 1e-6)  # guard log(0)
    # Invert e = 6.1121 * exp(17.502 * Td / (240.97 + Td))  (Buck 1981 simple form)
    ln_ratio = np.log(e / 6.1121)
    return 240.97 * ln_ratio / (17.502 - ln_ratio)


# ---------------------------------------------------------------------------
# Bulk air properties
# ---------------------------------------------------------------------------
def specific_humidity(t_air, rh, pressure_hpa=1013.25):
    """Specific humidity [kg water / kg moist air]."""
    e = vapour_pressure(t_air, rh, pressure_hpa)
    p = np.asarray(pressure_hpa, dtype=float)
    return 0.62198 * e / (p - 0.37802 * e)


def air_density(t_air, rh, pressure_hpa=1013.25):
    """Density of moist air [kg m^-3] (ideal gas, virtual temperature)."""
    e = vapour_pressure(t_air, rh, pressure_hpa)
    p = np.asarray(pressure_hpa, dtype=float)
    t_k = np.asarray(t_air, dtype=float) + ZERO_CELSIUS
    # p in hPa -> Pa: *100 ; R_d = 287.058 J/kg/K
    return (p * 100.0) / (287.058 * t_k) * (1.0 - 0.378 * e / p)


def latent_heat_vaporisation(t_air):
    """Latent heat of vaporisation of water [J kg^-1] (linear fit, +-0.1 %)."""
    t = np.asarray(t_air, dtype=float)
    return 2.501e6 - 2361.0 * t


def psychrometric_constant(pressure_hpa=1013.25, t_air=25.0):
    """Psychrometric constant gamma [hPa K^-1].

    gamma = c_p * P / (eps * lambda). At 1013.25 hPa and 25 degC this gives
    ~0.665 hPa/K, matching the WMO psychrometer coefficient.
    """
    cp = 1005.0  # J kg^-1 K^-1, moist air (close enough; error < 0.3 %)
    eps = 0.62198
    lam = latent_heat_vaporisation(t_air)
    p = np.asarray(pressure_hpa, dtype=float)
    return cp * p / (eps * lam)


# ---------------------------------------------------------------------------
# Wet-bulb temperature
# ---------------------------------------------------------------------------
def wet_bulb_temperature(t_air, rh, pressure_hpa=1013.25, tol=1e-6, max_iter=60):
    """Thermodynamic (aspirated / psychrometric) wet-bulb temperature [degC].

    Solves the psychrometer equation

        e_a = e_s(Tw) - A * P * (T_a - Tw)

    to machine-ish precision by bisection, where A is the WMO psychrometric
    coefficient for a *ventilated* (Assmann-type) psychrometer,
    A = 6.53e-4 * (1 + 0.000944 * Tw)  [K^-1].

    This is the "true" wet bulb used inside WBGT -- not Stull's regression fit.
    Bisection is used rather than Newton because it cannot diverge, which
    matters when this runs unattended over a whole forecast grid.

    Parameters
    ----------
    t_air : float or array_like
        Dry-bulb air temperature [degC].
    rh : float or array_like
        Relative humidity [%], 0-100.
    pressure_hpa : float or array_like, default 1013.25
        Station pressure [hPa].

    Returns
    -------
    ndarray
        Wet-bulb temperature [degC]. Always <= t_air.
    """
    t = np.atleast_1d(np.asarray(t_air, dtype=float))
    r = np.atleast_1d(np.asarray(rh, dtype=float))
    p = np.broadcast_to(np.asarray(pressure_hpa, dtype=float), t.shape).astype(float)
    t, r = np.broadcast_arrays(t, r)
    t = t.astype(float).copy()
    r = np.clip(r.astype(float), 0.0, 100.0)

    e_a = saturation_vapour_pressure(t, p) * r / 100.0

    def residual(tw):
        a = 6.53e-4 * (1.0 + 0.000944 * tw)
        return saturation_vapour_pressure(tw, p) - a * p * (t - tw) - e_a

    lo = np.full_like(t, -80.0)
    hi = t.copy()  # wet bulb can never exceed dry bulb
    # residual(lo) < 0, residual(hi) >= 0 -> standard bisection bracket
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f = residual(mid)
        too_low = f < 0.0
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
        if np.all(hi - lo < tol):
            break

    out = 0.5 * (lo + hi)
    return out if np.ndim(t_air) else float(out[0])


def wet_bulb_stull(t_air, rh):
    """Stull (2011) empirical wet bulb [degC] -- fast path, no pressure term.

    Valid for 101.325 kPa, RH 5-99 %, T -20..+50 degC, and accurate to about
    +-0.65 degC (RMSE ~0.3 degC). Use it for quick screening or as a sanity
    check on `wet_bulb_temperature`; use the exact solver for anything that
    feeds a public alert.
    """
    t = np.asarray(t_air, dtype=float)
    r = np.clip(np.asarray(rh, dtype=float), 1e-6, 100.0)
    return (
        t * np.arctan(0.151977 * np.sqrt(r + 8.313659))
        + np.arctan(t + r)
        - np.arctan(r - 1.676331)
        + 0.00391838 * r ** 1.5 * np.arctan(0.023101 * r)
        - 4.686035
    )
