"""
indices.py
==========

The classic, low-input heat indices. They need only temperature and humidity
(plus wind for apparent temperature), so they are what you fall back on when a
ward has no radiation data -- and they are what the public already recognises,
which matters for advisory wording.

Every function here returns degrees Celsius.

References
----------
Rothfusz, L. P. (1990). The heat index equation. NWS Technical Attachment
    SR 90-23. (The regression behind the US National Weather Service HI.)
Steadman, R. G. (1979). The assessment of sultriness, Parts I & II.
    J. Appl. Meteorol., 18, 861-873 and 874-885.
Masterton, J. M. & Richardson, F. A. (1979). Humidex: a method of quantifying
    human discomfort due to excessive heat and humidity. Environment Canada.
Australian Bureau of Meteorology -- Apparent Temperature (Steadman 1994 form).
Thom, E. C. (1959). The discomfort index. Weatherwise, 12, 57-61.
"""

from __future__ import annotations

import numpy as np

from .psychrometrics import (
    ZERO_CELSIUS,
    dewpoint_from_rh,
    vapour_pressure,
    wet_bulb_temperature,
)

__all__ = [
    "heat_index",
    "humidex",
    "apparent_temperature",
    "discomfort_index",
    "heat_index_category",
    "humidex_category",
]


# ---------------------------------------------------------------------------
# NWS Heat Index (Rothfusz)
# ---------------------------------------------------------------------------
def heat_index(t_air, rh, output_unit="C"):
    """US National Weather Service Heat Index [degC by default].

    Implements the full NWS operational procedure, not just the bare Rothfusz
    polynomial:

    1. Try the simple Steadman-average form first.
    2. If that suggests HI >= 80 degF, use the Rothfusz regression.
    3. Apply the low-humidity and high-humidity correction terms.

    Skipping steps 1 and 3 is the single most common bug in heat-index code --
    the raw polynomial is badly wrong below ~27 degC and drifts at RH extremes.

    Parameters
    ----------
    t_air : array_like
        Air temperature [degC].
    rh : array_like
        Relative humidity [%].
    output_unit : {"C", "F"}

    Notes
    -----
    The Heat Index assumes shade and a light breeze (~1.7 m/s). In direct sun
    it under-reads by up to ~8 degC. Say this on the dashboard; do not use HI
    for outdoor-worker advisories -- use WBGT or UTCI there.
    """
    t_c = np.asarray(t_air, dtype=float)
    r = np.clip(np.asarray(rh, dtype=float), 0.0, 100.0)
    t_f = t_c * 9.0 / 5.0 + 32.0

    # Step 1: simple form (Steadman average)
    simple = 0.5 * (t_f + 61.0 + (t_f - 68.0) * 1.2 + r * 0.094)
    simple_avg = 0.5 * (simple + t_f)

    # Step 2: Rothfusz regression
    rothfusz = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * r
        - 0.22475541 * t_f * r
        - 0.00683783 * t_f ** 2
        - 0.05481717 * r ** 2
        + 0.00122874 * t_f ** 2 * r
        + 0.00085282 * t_f * r ** 2
        - 0.00000199 * t_f ** 2 * r ** 2
    )

    # Step 3: NWS adjustments
    dry_adjust = ((13.0 - r) / 4.0) * np.sqrt(
        np.clip((17.0 - np.abs(t_f - 95.0)) / 17.0, 0.0, None)
    )
    humid_adjust = ((r - 85.0) / 10.0) * ((87.0 - t_f) / 5.0)

    rothfusz = np.where((r < 13.0) & (t_f >= 80.0) & (t_f <= 112.0),
                        rothfusz - dry_adjust, rothfusz)
    rothfusz = np.where((r > 85.0) & (t_f >= 80.0) & (t_f <= 87.0),
                        rothfusz + humid_adjust, rothfusz)

    hi_f = np.where(simple_avg >= 80.0, rothfusz, simple_avg)

    if output_unit.upper() == "F":
        return hi_f
    return (hi_f - 32.0) * 5.0 / 9.0


# ---------------------------------------------------------------------------
# Humidex (Environment Canada)
# ---------------------------------------------------------------------------
def humidex(t_air, rh, pressure_hpa=1013.25):
    """Humidex [degC-equivalent]. Note: unitless-ish, do not report as degC.

    humidex = Ta + 0.5555 * (e - 10), with e the vapour pressure in hPa
    evaluated at the dew point (Masterton & Richardson 1979).
    """
    ta = np.asarray(t_air, dtype=float)
    # Humidex needs the actual vapour pressure. Routing Ta,RH -> Td -> e chains
    # two approximations together and cost ~1 degC against reference
    # implementations; e = RH/100 * es(Ta) is the same quantity in one step.
    e = vapour_pressure(ta, rh, pressure_hpa)
    return ta + 0.5555 * (e - 10.0)


# ---------------------------------------------------------------------------
# Apparent temperature (BoM / Steadman)
# ---------------------------------------------------------------------------
def apparent_temperature(t_air, rh, wind_10m, global_horizontal=None,
                         pressure_hpa=1013.25):
    """Steadman apparent temperature ("feels like") [degC].

    Non-radiation form (BoM operational):
        AT = Ta + 0.33*e - 0.70*v - 4.00
    Radiation-included form adds +0.70*Q/(v+10) - 0.25 with Q the net radiation
    absorbed per unit body area.

    Unlike the Heat Index this one has a real wind term, so it correctly shows
    that a hot dry wind can *increase* stress once Ta exceeds skin temperature.
    """
    ta = np.asarray(t_air, dtype=float)
    e = vapour_pressure(ta, rh, pressure_hpa)
    v = np.maximum(np.asarray(wind_10m, dtype=float), 0.0)

    at = ta + 0.33 * e - 0.70 * v - 4.00
    if global_horizontal is not None:
        q = np.maximum(np.asarray(global_horizontal, dtype=float), 0.0)
        at = at + 0.70 * q / (v + 10.0) - 0.25
    return at


def discomfort_index(t_air, rh, pressure_hpa=1013.25):
    """Thom's Discomfort Index (a.k.a. THI) [degC].

    DI = 0.5 * (Ta + Tw). Crude, but it is the index several Indian state
    disaster-management documents still quote, so it is worth carrying for
    cross-referencing against existing local thresholds.
    """
    ta = np.asarray(t_air, dtype=float)
    tw = wet_bulb_temperature(ta, rh, pressure_hpa)
    return 0.5 * (ta + np.asarray(tw, dtype=float))


# ---------------------------------------------------------------------------
# Categorisation
# ---------------------------------------------------------------------------
HEAT_INDEX_BANDS = [
    (-np.inf, 27.0, "Safe", "#2c7bb6"),
    (27.0, 32.0, "Caution", "#abd9e9"),
    (32.0, 41.0, "Extreme Caution", "#ffffbf"),
    (41.0, 54.0, "Danger", "#fdae61"),
    (54.0, np.inf, "Extreme Danger", "#d7191c"),
]

HUMIDEX_BANDS = [
    (-np.inf, 30.0, "Comfortable", "#2c7bb6"),
    (30.0, 40.0, "Some discomfort", "#abd9e9"),
    (40.0, 45.0, "Great discomfort", "#ffffbf"),
    (45.0, 54.0, "Dangerous", "#fdae61"),
    (54.0, np.inf, "Heat stroke imminent", "#d7191c"),
]


def _categorise(value, bands):
    x = float(np.asarray(value, dtype=float).ravel()[0])
    for lo, hi, label, colour in bands:
        if lo <= x < hi:
            return label, colour
    return bands[-1][2], bands[-1][3]


def heat_index_category(value):
    """(label, colour) for an NWS Heat Index value in degC."""
    return _categorise(value, HEAT_INDEX_BANDS)


def humidex_category(value):
    """(label, colour) for a Humidex value."""
    return _categorise(value, HUMIDEX_BANDS)
