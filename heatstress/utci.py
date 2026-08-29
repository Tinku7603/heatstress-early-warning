"""
utci.py
=======

Universal Thermal Climate Index.

READ THIS BEFORE USING
----------------------
UTCI is not a formula you can write down from memory. The operational version
is a **6th-order polynomial with 210 coefficients**, fitted to the output of
the Fiala multi-node human thermophysiological model coupled to an adaptive
clothing model. Any short "UTCI approximation" you find on a blog is not UTCI.

So this module deliberately does **not** hard-code the polynomial. It resolves
UTCI through, in order of preference:

1. ``pythermalcomfort`` (pip install pythermalcomfort) -- the maintained
   reference implementation, validated against the official Fortran code.
2. A local coefficient table, if you drop one in (see `load_coefficients`).
   The official ``UTCI_a002.f90`` source is published at http://www.utci.org
   and the coefficients can be parsed out of it once and cached as .npy/.csv.
3. Otherwise it raises, loudly, rather than returning a plausible-looking
   wrong number. An early-warning system that silently fabricates a thermal
   index is worse than one that has no index at all.

Validity envelope (do not extrapolate, and clamp your inputs):
    Ta        : -50 .. +50 degC
    Tmrt - Ta : -30 .. +70 K
    wind @10m : 0.5 .. 17 m/s
    vapour pr.: 0 .. 50 hPa

References
----------
Brode, P. et al. (2012). Deriving the operational procedure for the Universal
    Thermal Climate Index (UTCI). Int. J. Biometeorol., 56, 481-494.
Fiala, D. et al. (2012). UTCI-Fiala multi-node model of human heat transfer
    and temperature regulation. Int. J. Biometeorol., 56, 429-441.
Jendritzky, G. et al. (2012). UTCI -- Why another thermal index?
"""

from __future__ import annotations

import os
import warnings

import numpy as np

from .psychrometrics import vapour_pressure

__all__ = [
    "utci",
    "utci_available",
    "utci_backend",
    "load_coefficients",
    "utci_category",
    "UTCI_BANDS",
    "UTCIUnavailableError",
]

_COEFF_ENV_VAR = "UTCI_COEFF_FILE"
_coefficients = None  # lazily loaded ndarray of shape (210, 5): i, j, k, l, c


class UTCIUnavailableError(RuntimeError):
    """Raised when no trustworthy UTCI backend is available."""


# ---------------------------------------------------------------------------
# Backend resolution
# ---------------------------------------------------------------------------
def _try_pythermalcomfort():
    try:
        from pythermalcomfort.models import utci as _ptc_utci  # noqa: F401

        return _ptc_utci
    except Exception:
        return None


def load_coefficients(path=None):
    """Load the 210-term UTCI polynomial coefficient table.

    Expected format: a text/CSV file with five columns and no header ::

        i, j, k, l, coefficient

    where the term contributed is ``c * Ta**i * D_Tmrt**j * va**k * Pa**l``
    and ``D_Tmrt = Tmrt - Ta``, ``Pa`` is vapour pressure in **kPa**.

    Extract these once from the official ``UTCI_a002.f90`` distributed on
    utci.org, then point ``UTCI_COEFF_FILE`` at the result.
    """
    global _coefficients
    path = path or os.environ.get(_COEFF_ENV_VAR)
    if not path or not os.path.exists(path):
        return None
    table = np.loadtxt(path, delimiter=",")
    if table.ndim != 2 or table.shape[1] != 5:
        raise ValueError(
            f"UTCI coefficient file {path!r} must have 5 columns (i,j,k,l,c); "
            f"got shape {table.shape}."
        )
    _coefficients = table
    return table


def utci_backend():
    """Return the name of the backend that `utci` would use right now."""
    if _try_pythermalcomfort() is not None:
        return "pythermalcomfort"
    if _coefficients is not None or load_coefficients() is not None:
        return "coefficient-table"
    return None


def utci_available():
    """True if UTCI can actually be computed in this environment."""
    return utci_backend() is not None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _evaluate_polynomial(ta, d_tmrt, va, pa_kpa):
    table = _coefficients
    total = np.zeros_like(np.asarray(ta, dtype=float))
    for i, j, k, l, c in table:
        total = total + c * ta ** i * d_tmrt ** j * va ** k * pa_kpa ** l
    return total


def utci(t_air, rh, wind_10m, tmrt, pressure_hpa=1013.25, clamp=True,
         strict=True):
    """Universal Thermal Climate Index, as an equivalent temperature [degC].

    Parameters
    ----------
    t_air : array_like
        Air temperature [degC].
    rh : array_like
        Relative humidity [%].
    wind_10m : array_like
        Wind speed at **10 m** [m s^-1]. UTCI is defined on 10 m wind; do not
        pass the 1.1 m value you use for WBGT.
    tmrt : array_like
        Mean radiant temperature [degC], from `radiation.mean_radiant_temperature`.
    clamp : bool, default True
        Clip inputs into the UTCI validity envelope instead of extrapolating.
    strict : bool, default True
        Raise if no backend is available. Set False to get NaNs instead.

    Returns
    -------
    ndarray
        UTCI [degC].
    """
    ta = np.asarray(t_air, dtype=float)
    tr = np.asarray(tmrt, dtype=float)
    va = np.asarray(wind_10m, dtype=float)
    pa_kpa = vapour_pressure(ta, rh, pressure_hpa) / 10.0  # hPa -> kPa

    if clamp:
        ta = np.clip(ta, -50.0, 50.0)
        va = np.clip(va, 0.5, 17.0)
        pa_kpa = np.clip(pa_kpa, 0.0, 5.0)
        tr = np.clip(tr, ta - 30.0, ta + 70.0)

    backend = utci_backend()

    if backend == "pythermalcomfort":
        func = _try_pythermalcomfort()
        result = func(tdb=ta, tr=tr, v=va, rh=np.asarray(rh, dtype=float))
        # pythermalcomfort returns a dataclass/float depending on version
        value = getattr(result, "utci", result)
        return np.asarray(value, dtype=float)

    if backend == "coefficient-table":
        return _evaluate_polynomial(ta, tr - ta, va, pa_kpa)

    message = (
        "UTCI is unavailable: no backend found.\n"
        "  Fix A (recommended):  pip install pythermalcomfort\n"
        f"  Fix B:                export {_COEFF_ENV_VAR}=/path/to/utci_coeffs.csv\n"
        "                        (extract the 210 coefficients from the official\n"
        "                         UTCI_a002.f90 at http://www.utci.org)\n"
        "This module refuses to guess -- WBGT and Heat Index are computed "
        "exactly and can carry the pipeline until UTCI is wired up."
    )
    if strict:
        raise UTCIUnavailableError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=2)
    return np.full(np.shape(ta), np.nan, dtype=float)


# ---------------------------------------------------------------------------
# Official UTCI thermal stress categories (Brode et al. 2012, Table 2)
# ---------------------------------------------------------------------------
UTCI_BANDS = [
    (-np.inf, -40.0, "Extreme cold stress", "#0000a0"),
    (-40.0, -27.0, "Very strong cold stress", "#2c31ae"),
    (-27.0, -13.0, "Strong cold stress", "#3d6fc4"),
    (-13.0, 0.0, "Moderate cold stress", "#7ba7d7"),
    (0.0, 9.0, "Slight cold stress", "#bcd6ea"),
    (9.0, 26.0, "No thermal stress", "#66bd63"),
    (26.0, 32.0, "Moderate heat stress", "#ffffbf"),
    (32.0, 38.0, "Strong heat stress", "#fdae61"),
    (38.0, 46.0, "Very strong heat stress", "#f46d43"),
    (46.0, np.inf, "Extreme heat stress", "#a50026"),
]


def utci_category(value):
    """(label, colour) for a UTCI value in degC."""
    x = float(np.asarray(value, dtype=float).ravel()[0])
    for lo, hi, label, colour in UTCI_BANDS:
        if lo <= x < hi:
            return label, colour
    return UTCI_BANDS[-1][2], UTCI_BANDS[-1][3]
