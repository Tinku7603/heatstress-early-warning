r"""
wbgt.py
=======

Wet Bulb Globe Temperature -- the ISO 7243 / ACGIH occupational heat-stress
standard, and the metric Indian heat action plans are most likely to accept
because it already has legal work-rest tables attached to it.

The hard part of WBGT is the *natural* wet-bulb temperature Tnw: a wet wick in
open air, unventilated, absorbing solar radiation. It is not the psychrometric
wet bulb. Here it is obtained by solving the wick's steady-state energy balance

    h_c (Ta - Tnw)  +  eps_w sigma (Tmrt^4 - Tnw^4)  =  h_e (e_s(Tnw) - e_a)
    \_____________/    \______________________________/   \_________________/
      convection              net radiation                  evaporation

with h_e tied to h_c through the Lewis relation. This is the same physics as
Liljegren et al. (2008); writing it out explicitly (rather than pulling in a
regression fit) means every assumption is visible and defensible to a judge.

References
----------
ISO 7243 (2017). Assessment of heat stress using the WBGT index.
Liljegren, J. C. et al. (2008). Modeling the wet bulb globe temperature using
    standard meteorological measurements. J. Occup. Environ. Hyg., 5, 645-655.
Australian Bureau of Meteorology -- simplified/"shade" WBGT approximation.
d'Ambrosio Alfano, F. R. et al. (2014). On the measurement of the mean radiant
    temperature and its influence on the thermal comfort indices.
"""

from __future__ import annotations

import numpy as np

from .psychrometrics import (
    ZERO_CELSIUS,
    psychrometric_constant,
    saturation_vapour_pressure,
    vapour_pressure,
    wet_bulb_temperature,
)
from .radiation import STANDARD_GLOBE, STEFAN_BOLTZMANN, GlobeSpec, globe_temperature

__all__ = [
    "log_profile_scale",
    "natural_wet_bulb",
    "wbgt_outdoor",
    "wbgt_indoor",
    "wbgt_simplified",
    "wbgt_full",
    "wbgt_risk_category",
    "work_rest_ratio",
]

WICK_DIAMETER_M = 0.007  # ISO 7243 natural wet-bulb wick
WICK_EMISSIVITY = 0.95
LEWIS_EXPONENT_FACTOR = 1.0  # Le^(2/3); 1.0 reproduces the standard psychrometer


# ---------------------------------------------------------------------------
# Wind height correction
# ---------------------------------------------------------------------------
def log_profile_scale(wind_10m, target_height=1.1, roughness_length=None,
                      land_use="urban"):
    """Scale 10 m wind to sensor/body height with a logarithmic profile.

    Forecast models give 10 m wind. WBGT and UTCI both want wind at roughly
    1.1 m (the height of a standing adult's centre of mass). Ignoring this
    correction inflates the cooling term badly -- in a dense ward it can shift
    WBGT by more than 1 degC, which is a whole alert category.

    Parameters
    ----------
    wind_10m : array_like
        Wind speed at 10 m [m s^-1].
    target_height : float, default 1.1
        Height to scale to [m].
    roughness_length : float, optional
        Surface roughness z0 [m]. If None, taken from ``land_use``.
    land_use : {"open", "suburban", "urban", "dense_urban"}
        Convenient presets. Feed this from your ward-level built-up fraction.

    Caveat
    ------
    The logarithmic profile assumes an equilibrium surface layer. Inside a real
    urban canyon, below roof height, it is only an approximation -- a proper
    treatment needs a displacement height and a canyon model. The presets below
    are therefore deliberately conservative (smaller z0 than a strict
    morphometric estimate) so that the wind term is not over-suppressed, which
    would inflate WBGT. Validate against any local anemometer you can find.
    """
    presets = {"open": 0.03, "suburban": 0.10, "urban": 0.30, "dense_urban": 0.60}
    z0 = roughness_length if roughness_length is not None else presets[land_use]
    z = max(target_height, z0 * 1.5 + 1e-6)
    scale = np.log(z / z0) / np.log(10.0 / z0)
    return np.maximum(np.asarray(wind_10m, dtype=float) * scale, 0.0)


# ---------------------------------------------------------------------------
# Air properties needed for the wick heat-transfer coefficient
# ---------------------------------------------------------------------------
def _thermal_conductivity_air(t_air):
    """Thermal conductivity of air [W m^-1 K^-1]."""
    t_k = np.asarray(t_air, dtype=float) + ZERO_CELSIUS
    return 0.02624 * (t_k / 300.0) ** 0.8646


def _kinematic_viscosity_air(t_air, pressure_hpa=1013.25):
    """Kinematic viscosity of air [m^2 s^-1]."""
    t_k = np.asarray(t_air, dtype=float) + ZERO_CELSIUS
    p = np.asarray(pressure_hpa, dtype=float)
    return 1.5e-5 * (t_k / 293.15) ** 1.75 * (1013.25 / p)


def _wick_convective_coefficient(t_air, wind_speed, pressure_hpa=1013.25,
                                 diameter=WICK_DIAMETER_M, min_wind=0.13):
    """Convective heat-transfer coefficient of the wet wick [W m^-2 K^-1].

    Cylinder in cross-flow, Nu = 0.281 Re^0.6 Pr^0.44 (Liljegren et al. 2008).
    """
    v = np.maximum(np.asarray(wind_speed, dtype=float), min_wind)
    k = _thermal_conductivity_air(t_air)
    nu = _kinematic_viscosity_air(t_air, pressure_hpa)
    pr = 0.71
    re = v * diameter / nu
    nusselt = 0.281 * re ** 0.6 * pr ** 0.44
    return nusselt * k / diameter


# ---------------------------------------------------------------------------
# Natural wet bulb
# ---------------------------------------------------------------------------
def natural_wet_bulb(
    t_air,
    rh,
    wind_speed,
    tmrt,
    pressure_hpa=1013.25,
    lewis_factor=LEWIS_EXPONENT_FACTOR,
    min_wind=0.13,
    tol=1e-5,
    max_iter=80,
):
    """Natural (unventilated, sun-exposed) wet-bulb temperature [degC].

    Solved from the wick energy balance by bisection. The function is strictly
    decreasing in Tnw, so the bracket
    ``[Tw_psychrometric - 10, max(Ta, Tmrt) + 5]`` always contains the root.

    Parameters
    ----------
    wind_speed : array_like
        Wind at wick height (~1.1 m) [m s^-1]. See `log_profile_scale`.
    tmrt : array_like
        Mean radiant temperature [degC]. Pass ``t_air`` for a shaded wick,
        which reduces this to (close to) the psychrometric wet bulb.
    """
    ta = np.atleast_1d(np.asarray(t_air, dtype=float))
    r = np.atleast_1d(np.clip(np.asarray(rh, dtype=float), 0.0, 100.0))
    v = np.atleast_1d(np.asarray(wind_speed, dtype=float))
    tr = np.atleast_1d(np.asarray(tmrt, dtype=float))
    p = np.atleast_1d(np.asarray(pressure_hpa, dtype=float))
    ta, r, v, tr, p = [x.astype(float) for x in np.broadcast_arrays(ta, r, v, tr, p)]

    e_a = vapour_pressure(ta, r, p)
    h_c = _wick_convective_coefficient(ta, v, p, min_wind=min_wind)
    gamma = psychrometric_constant(p, ta)          # hPa/K
    h_e = h_c / (gamma * lewis_factor)             # W m^-2 hPa^-1

    tmrt_k4 = (tr + ZERO_CELSIUS) ** 4

    def residual(tnw):
        convective = h_c * (ta - tnw)
        radiative = WICK_EMISSIVITY * STEFAN_BOLTZMANN * (
            tmrt_k4 - (tnw + ZERO_CELSIUS) ** 4
        )
        evaporative = h_e * (saturation_vapour_pressure(tnw, p) - e_a)
        return convective + radiative - evaporative

    tw_psy = wet_bulb_temperature(ta, r, p)
    lo = np.atleast_1d(np.asarray(tw_psy, dtype=float)) - 10.0
    hi = np.maximum(ta, tr) + 5.0

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        positive = residual(mid) > 0.0  # still gaining heat -> Tnw is higher
        lo = np.where(positive, mid, lo)
        hi = np.where(positive, hi, mid)
        if np.all(hi - lo < tol):
            break

    out = 0.5 * (lo + hi)
    scalar = not (np.ndim(t_air) or np.ndim(rh) or np.ndim(wind_speed) or np.ndim(tmrt))
    return float(out[0]) if scalar else out


# ---------------------------------------------------------------------------
# WBGT variants
# ---------------------------------------------------------------------------
def wbgt_outdoor(t_natural_wet, t_globe, t_air):
    """ISO 7243 outdoor (with solar load) WBGT: 0.7*Tnw + 0.2*Tg + 0.1*Ta."""
    return (
        0.7 * np.asarray(t_natural_wet, dtype=float)
        + 0.2 * np.asarray(t_globe, dtype=float)
        + 0.1 * np.asarray(t_air, dtype=float)
    )


def wbgt_indoor(t_natural_wet, t_globe):
    """ISO 7243 indoor / no-solar-load WBGT: 0.7*Tnw + 0.3*Tg."""
    return 0.7 * np.asarray(t_natural_wet, dtype=float) + 0.3 * np.asarray(
        t_globe, dtype=float
    )


def wbgt_simplified(t_air, rh, pressure_hpa=1013.25):
    """Simplified 'shade' WBGT (Australian BoM): 0.567*Ta + 0.393*e + 3.94.

    Needs only T and RH. Two limitations you must state on the dashboard:
    it has **no radiation term at all**, so full sun and deep shade give the
    identical answer; and its vapour-pressure weight is large, so it runs hot
    in muggy weather. Use it only as a fallback for wards with no radiation
    data, and never mix sWBGT and full WBGT inside the same alert threshold.
    """
    ta = np.asarray(t_air, dtype=float)
    e = vapour_pressure(ta, rh, pressure_hpa)
    return 0.567 * ta + 0.393 * e + 3.94


def wbgt_full(
    t_air,
    rh,
    wind_10m,
    global_horizontal,
    cos_zenith,
    pressure_hpa=1013.25,
    tmrt=None,
    surface_temp=None,
    land_use="suburban",
    globe: GlobeSpec = STANDARD_GLOBE,
    longwave_down=None,
    cloud_fraction=0.0,
    sky_view_factor=1.0,
    beam_shade_fraction=0.0,
    return_components=True,
):
    """End-to-end WBGT from standard forecast variables.

    This is the function the pipeline should call. It chains:
    10 m wind -> 1.1 m wind -> Tmrt -> Tg -> Tnw -> WBGT.

    Parameters
    ----------
    t_air, rh : array_like
        Air temperature [degC], relative humidity [%].
    wind_10m : array_like
        Wind speed at 10 m [m s^-1].
    global_horizontal : array_like
        Global horizontal shortwave irradiance [W m^-2].
    cos_zenith : array_like
        Cosine of solar zenith angle (see `radiation.solar_position`).
    surface_temp : array_like, optional
        Ground surface temperature [degC] -- plug satellite LST in here for the
        ward-level urban-heat-island correction.
    sky_view_factor : float or array_like, default 1.0
        Ward-level sky view factor; 1.0 = open ground, ~0.35 = dense canyon.
    beam_shade_fraction : float or array_like, default 0.0
        Fraction of direct beam blocked by trees/awnings (~0.9 under a canopy).
    return_components : bool, default True
        Return the intermediate quantities too. Keep this on: being able to
        show Tmrt, Tg and Tnw separately is what makes the dashboard credible
        rather than a black box.

    Returns
    -------
    dict
        ``wbgt``, ``wbgt_shade``, ``tmrt`` (the human-body value -- this is
        the one to pass to UTCI), ``tmrt_globe``, ``t_globe``,
        ``t_natural_wet``, ``t_wet_bulb``, ``wind_1p1m``,
        ``vapour_pressure_hpa``.
    """
    from .radiation import mean_radiant_temperature  # local import: avoids cycle

    ta = np.asarray(t_air, dtype=float)
    v11 = log_profile_scale(wind_10m, target_height=1.1, land_use=land_use)

    radiation_kwargs = dict(
        rh=rh,
        longwave_down=longwave_down,
        surface_temp=surface_temp,
        cloud_fraction=cloud_fraction,
        pressure_hpa=pressure_hpa,
        sky_view_factor=sky_view_factor,
        beam_shade_fraction=beam_shade_fraction,
    )

    # Three different objects sit in the same radiation field and absorb
    # different amounts of it, so each needs its own radiant load:
    #
    #   person      albedo 0.30, standing  -> reported Tmrt, feeds UTCI
    #   black globe albedo 0.05, sphere    -> drives Tg
    #   wet wick    albedo 0.40, sphere    -> drives Tnw
    #
    # Feeding the *person's* Tmrt into the globe (which is matte black and
    # absorbs far more shortwave) made WBGT read ~1.3 degC low in sunshine
    # against thermofeel's Liljegren implementation. The shade cases agreed to
    # 0.01 degC even then, which is what localised the error to this step.
    if tmrt is None:
        tmrt = mean_radiant_temperature(
            ta, global_horizontal, cos_zenith, **radiation_kwargs)
        tmrt_globe = mean_radiant_temperature(
            ta, global_horizontal, cos_zenith,
            body_albedo=0.05, posture="sphere", **radiation_kwargs)
        tmrt_wick = mean_radiant_temperature(
            ta, global_horizontal, cos_zenith,
            body_albedo=0.40, posture="sphere", **radiation_kwargs)
    else:
        # Caller supplied Tmrt explicitly -- respect it and use it throughout
        # rather than silently substituting our own radiation model.
        tmrt_globe = tmrt_wick = tmrt
    tmrt = np.asarray(tmrt, dtype=float)

    tg = globe_temperature(ta, v11, tmrt_globe, globe=globe)
    tnw = natural_wet_bulb(ta, rh, v11, tmrt_wick, pressure_hpa)
    tw = wet_bulb_temperature(ta, rh, pressure_hpa)

    value = wbgt_outdoor(tnw, tg, ta)

    if not return_components:
        return value

    return {
        "wbgt": np.asarray(value, dtype=float),
        "wbgt_shade": np.asarray(wbgt_indoor(tnw, tg), dtype=float),
        "wbgt_simplified": np.asarray(wbgt_simplified(ta, rh, pressure_hpa), dtype=float),
        "tmrt": tmrt,
        "tmrt_globe": np.asarray(tmrt_globe, dtype=float),
        "t_globe": np.asarray(tg, dtype=float),
        "t_natural_wet": np.asarray(tnw, dtype=float),
        "t_wet_bulb": np.asarray(tw, dtype=float),
        "wind_1p1m": np.asarray(v11, dtype=float),
        "vapour_pressure_hpa": np.asarray(
            vapour_pressure(ta, rh, pressure_hpa), dtype=float
        ),
    }


# ---------------------------------------------------------------------------
# Interpretation
# ---------------------------------------------------------------------------
#: ACGIH / ISO 7243 style bands for an acclimatised worker at moderate load.
WBGT_BANDS = [
    (-np.inf, 25.0, "Safe", "#2c7bb6"),
    (25.0, 28.0, "Caution", "#abd9e9"),
    (28.0, 30.0, "Extreme Caution", "#ffffbf"),
    (30.0, 32.0, "Danger", "#fdae61"),
    (32.0, np.inf, "Extreme Danger", "#d7191c"),
]


def wbgt_risk_category(wbgt_value):
    """Map a WBGT value to (label, hex_colour) for the dashboard legend."""
    x = float(np.asarray(wbgt_value, dtype=float).ravel()[0])
    for lo, hi, label, colour in WBGT_BANDS:
        if lo <= x < hi:
            return label, colour
    return WBGT_BANDS[-1][2], WBGT_BANDS[-1][3]


def work_rest_ratio(wbgt_value, metabolic_rate_w=300.0, acclimatised=True):
    """Suggested work fraction per hour, ACGIH-style [0-1].

    Directly actionable: this is what turns an index into the "shift outdoor
    work hours" trigger the problem statement asks for. Thresholds are the
    ACGIH TLV screening criteria, interpolated linearly between the published
    100 / 75 / 50 / 25 % work-rest rows.
    """
    x = np.asarray(wbgt_value, dtype=float)
    if metabolic_rate_w <= 180:      # light
        limits = (30.0, 31.0, 32.0, 33.0)
    elif metabolic_rate_w <= 300:    # moderate
        limits = (28.0, 29.0, 30.0, 31.0)
    elif metabolic_rate_w <= 415:    # heavy
        limits = (26.0, 27.5, 29.0, 30.0)
    else:                            # very heavy
        limits = (25.0, 26.5, 28.0, 29.0)

    if not acclimatised:
        limits = tuple(v - 2.5 for v in limits)

    work = np.interp(x, limits, [1.0, 0.75, 0.5, 0.25], left=1.0, right=0.0)
    return np.clip(work, 0.0, 1.0)
