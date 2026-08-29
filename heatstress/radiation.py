"""
radiation.py
============

Solar geometry, mean radiant temperature (Tmrt) and black-globe temperature
(Tg). These are the pieces that turn "40 degC" into "40 degC while standing in
the sun in Nagpur at 14:00", which is the entire point of the project.

References
----------
ISO 7726 (1998). Ergonomics of the thermal environment -- Instruments for
    measuring physical quantities. Annex B: Tmrt from globe temperature.
ISO 7243 (2017). Ergonomics of the thermal environment -- Assessment of heat
    stress using the WBGT index.
Thorsson, S. et al. (2007). Different methods for estimating mean radiant
    temperature in an outdoor urban setting. Int. J. Climatol., 27, 1983-1993.
Lindberg, F. et al. (2008). SOLWEIG 1.0 -- Modelling spatial variations of 3D
    radiant fluxes. Int. J. Biometeorol., 52, 697-713.
Erbs, D. G. et al. (1982). Estimation of the diffuse radiation fraction.
    Solar Energy, 28, 293-302.
Reda, I. & Andreas, A. (2004). Solar position algorithm for solar radiation
    applications. NREL/TP-560-34302  (simplified NOAA form used here).
"""

from __future__ import annotations

import numpy as np

from .psychrometrics import ZERO_CELSIUS, vapour_pressure

__all__ = [
    "STEFAN_BOLTZMANN",
    "solar_position",
    "erbs_diffuse_fraction",
    "downwelling_longwave",
    "mean_radiant_temperature",
    "globe_temperature",
    "GlobeSpec",
    "STANDARD_GLOBE",
    "SMALL_GLOBE",
]

STEFAN_BOLTZMANN = 5.670374419e-8  # W m^-2 K^-4


# ---------------------------------------------------------------------------
# Globe geometry presets
# ---------------------------------------------------------------------------
class GlobeSpec:
    """Physical description of a black-globe thermometer."""

    def __init__(self, diameter_m: float, emissivity: float = 0.95, albedo: float = 0.05):
        self.diameter_m = diameter_m
        self.emissivity = emissivity
        self.albedo = albedo

    def __repr__(self):  # pragma: no cover - cosmetic
        return f"GlobeSpec(D={self.diameter_m} m, eps={self.emissivity})"


#: ISO 7243 reference globe: 150 mm matte-black copper sphere.
STANDARD_GLOBE = GlobeSpec(diameter_m=0.150, emissivity=0.95, albedo=0.05)
#: 50.8 mm globe used by most portable WBGT meters (Liljegren's instrument).
SMALL_GLOBE = GlobeSpec(diameter_m=0.0508, emissivity=0.95, albedo=0.05)


# ---------------------------------------------------------------------------
# Solar position (NOAA simplified SPA -- accurate to ~0.02 deg, plenty here)
# ---------------------------------------------------------------------------
def solar_position(when, latitude, longitude):
    """Solar zenith and elevation angle [degrees].

    Parameters
    ----------
    when : datetime.datetime or array of numpy.datetime64
        Timestamp(s) in **UTC**.
    latitude, longitude : float
        Degrees north / degrees east.

    Returns
    -------
    dict with keys ``zenith_deg``, ``elevation_deg``, ``azimuth_deg``,
    ``cos_zenith`` (clipped at 0 -- no negative sun).
    """
    t = np.atleast_1d(np.asarray(when, dtype="datetime64[s]"))
    epoch = np.datetime64("2000-01-01T12:00:00", "s")
    # Julian centuries since J2000.0
    days = (t - epoch) / np.timedelta64(1, "D")
    days = days.astype(float)

    # Fractional hour of day (UTC)
    day_start = t.astype("datetime64[D]").astype("datetime64[s]")
    hour_utc = (t - day_start) / np.timedelta64(1, "h")
    hour_utc = hour_utc.astype(float)

    # Mean longitude and anomaly of the sun
    g = np.radians((357.529 + 0.98560028 * days) % 360.0)
    q = (280.459 + 0.98564736 * days) % 360.0
    # Ecliptic longitude (equation of centre)
    lam = np.radians((q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360.0)
    # Obliquity of the ecliptic
    eps = np.radians(23.439 - 3.6e-7 * days)

    declination = np.arcsin(np.sin(eps) * np.sin(lam))
    right_ascension = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))

    # Greenwich mean sidereal time -> hour angle
    gmst = (18.697374558 + 24.06570982441908 * days) % 24.0
    lmst = np.radians((gmst * 15.0 + longitude) % 360.0)
    hour_angle = lmst - right_ascension
    hour_angle = (hour_angle + np.pi) % (2 * np.pi) - np.pi

    lat = np.radians(latitude)
    cos_z = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(hour_angle)
    cos_z = np.clip(cos_z, -1.0, 1.0)
    zenith = np.degrees(np.arccos(cos_z))

    azimuth = np.degrees(
        np.arctan2(
            -np.sin(hour_angle),
            np.tan(declination) * np.cos(lat) - np.sin(lat) * np.cos(hour_angle),
        )
    ) % 360.0

    return {
        "zenith_deg": zenith,
        "elevation_deg": 90.0 - zenith,
        "azimuth_deg": azimuth,
        "cos_zenith": np.clip(cos_z, 0.0, 1.0),
        "hour_utc": hour_utc,
        "declination_deg": np.degrees(declination),
    }


def erbs_diffuse_fraction(global_horizontal, cos_zenith, solar_constant=1367.0):
    """Diffuse fraction of global horizontal irradiance (Erbs et al. 1982).

    Splitting global radiation into a direct beam and a diffuse part matters:
    the beam hits only the projected area of a person, while diffuse radiation
    arrives from the whole sky hemisphere.
    """
    ghi = np.maximum(np.asarray(global_horizontal, dtype=float), 0.0)
    cz = np.clip(np.asarray(cos_zenith, dtype=float), 1e-3, 1.0)
    extraterrestrial = solar_constant * cz
    kt = np.clip(ghi / np.maximum(extraterrestrial, 1e-6), 0.0, 1.0)

    kd = np.where(
        kt <= 0.22,
        1.0 - 0.09 * kt,
        np.where(
            kt <= 0.80,
            0.9511
            - 0.1604 * kt
            + 4.388 * kt ** 2
            - 16.638 * kt ** 3
            + 12.336 * kt ** 4,
            0.165,
        ),
    )
    return np.clip(kd, 0.0, 1.0)


def downwelling_longwave(t_air, rh, cloud_fraction=0.0, pressure_hpa=1013.25):
    """Downwelling atmospheric longwave radiation [W m^-2].

    Prata (1996) clear-sky emissivity with a simple cloud correction. Use this
    only when your reanalysis/forecast product does not already provide
    ``thermal_radiation`` -- if it does, pass that in directly, it is better.
    """
    t_k = np.asarray(t_air, dtype=float) + ZERO_CELSIUS
    e_hpa = vapour_pressure(t_air, rh, pressure_hpa)
    # Prata's precipitable water proxy
    xi = 46.5 * e_hpa / t_k
    eps_clear = 1.0 - (1.0 + xi) * np.exp(-np.sqrt(1.2 + 3.0 * xi))
    c = np.clip(np.asarray(cloud_fraction, dtype=float), 0.0, 1.0)
    eps_all_sky = eps_clear * (1.0 - 0.84 * c) + 0.84 * c
    return eps_all_sky * STEFAN_BOLTZMANN * t_k ** 4


# ---------------------------------------------------------------------------
# Mean radiant temperature
# ---------------------------------------------------------------------------
def mean_radiant_temperature(
    t_air,
    global_horizontal,
    cos_zenith,
    rh=50.0,
    longwave_down=None,
    surface_temp=None,
    ground_albedo=0.20,
    body_albedo=0.30,
    emissivity_body=0.97,
    cloud_fraction=0.0,
    pressure_hpa=1013.25,
    diffuse_fraction=None,
    posture="standing",
    sky_view_factor=1.0,
    beam_shade_fraction=0.0,
    wall_temp=None,
):
    """Mean radiant temperature Tmrt [degC] for a person outdoors.

    Implements the six-directional radiation budget in the reduced,
    two-hemisphere form used by SOLWEIG / Thorsson et al. (2007):

        S_str = a_sw * (0.5*D + 0.5*R_ground + f_p * I_beam_normal)
              + a_lw * (0.5*L_down + 0.5*L_up)
        Tmrt  = (S_str / (a_lw * sigma))^0.25

    where ``f_p`` is the projected-area factor of the human body, i.e. the
    fraction of the beam a standing person actually intercepts.

    Parameters
    ----------
    t_air : array_like
        Air temperature [degC].
    global_horizontal : array_like
        Global horizontal shortwave irradiance [W m^-2] (Open-Meteo
        ``shortwave_radiation``, ERA5 ``ssrd`` converted to W m^-2).
    cos_zenith : array_like
        Cosine of the solar zenith angle, 0 at/below the horizon.
    longwave_down : array_like, optional
        Downwelling longwave [W m^-2]. Estimated from T, RH and cloud if None.
    surface_temp : array_like, optional
        Ground surface (skin) temperature [degC]. This is the natural hook for
        satellite LST -- pass MODIS/Landsat LST here to get the urban heat
        island into Tmrt. Defaults to t_air + 5 degC in sun, t_air at night.
    body_albedo : float, default 0.30
        Shortwave albedo of clothed human body (0.3 is the UTCI convention).
    posture : {"standing", "sitting", "sphere"}
        Controls the projected-area factor. Use "sphere" together with
        ``body_albedo=0.05`` when you want the radiant load seen by a black
        globe thermometer rather than by a person -- they are not the same
        number, and mixing them up makes WBGT read low in sunshine.
    sky_view_factor : float or array_like, default 1.0
        Fraction of the sky hemisphere visible from the point (1.0 = open
        field, ~0.3 = narrow street canyon). The blocked fraction is replaced
        by longwave emission from building walls. This is the second place --
        after surface temperature -- where ward-level urban form enters the
        physics, and it is worth deriving from building-footprint data.
    beam_shade_fraction : float or array_like, default 0.0
        Fraction of the direct solar beam blocked by trees/buildings.
        Setting this to ~0.9 is how you model "under tree cover".
    wall_temp : array_like, optional
        Building wall surface temperature [degC]. Defaults to air temperature
        plus a modest sunlit increment.

    Returns
    -------
    ndarray
        Mean radiant temperature [degC].
    """
    ta = np.asarray(t_air, dtype=float)
    ghi = np.maximum(np.asarray(global_horizontal, dtype=float), 0.0)
    cz = np.clip(np.asarray(cos_zenith, dtype=float), 0.0, 1.0)

    # --- split global into beam + diffuse -------------------------------
    if diffuse_fraction is None:
        kd = erbs_diffuse_fraction(ghi, np.maximum(cz, 1e-3))
    else:
        kd = np.clip(np.asarray(diffuse_fraction, dtype=float), 0.0, 1.0)
    svf = np.clip(np.asarray(sky_view_factor, dtype=float), 0.05, 1.0)
    shade = np.clip(np.asarray(beam_shade_fraction, dtype=float), 0.0, 1.0)

    diffuse = ghi * kd * svf                    # canyon walls block part of the sky
    beam_horizontal = (ghi - ghi * kd) * (1.0 - shade)
    # Normal-incidence beam. Guard the low-sun singularity.
    beam_normal = np.where(cz > 0.02, beam_horizontal / np.maximum(cz, 0.02), 0.0)
    beam_normal = np.minimum(beam_normal, 1100.0)  # physical ceiling

    # --- projected area factor of the body ------------------------------
    elevation = np.degrees(np.arcsin(np.clip(cz, 0.0, 1.0)))
    if posture == "sphere":
        # A sphere intercepts the beam over its silhouette regardless of solar
        # elevation, so f_p is the constant 0.25. Use this for the black globe
        # and the wet wick -- they are instruments, not people.
        f_p = np.full_like(cz, 0.25)
    elif posture == "sitting":
        f_p = 0.0355 * np.sin(np.radians(elevation)) + 2.33 * np.cos(
            np.radians(elevation)
        ) * (0.0213 - 0.0091 * np.cos(np.radians(elevation)) ** 2)
    else:  # standing -- Fanger's projected area factor, azimuth-averaged
        f_p = 0.308 * np.cos(np.radians(elevation * (0.998 - elevation ** 2 / 50000.0)))
    f_p = np.clip(f_p, 0.0, 0.35)

    # --- longwave terms --------------------------------------------------
    if longwave_down is None:
        l_down = downwelling_longwave(ta, rh, cloud_fraction, pressure_hpa)
    else:
        l_down = np.asarray(longwave_down, dtype=float)

    if surface_temp is None:
        # Crude but reasonable: sunlit surfaces run hotter than air.
        t_surf = ta + 5.0 * cz
    else:
        t_surf = np.asarray(surface_temp, dtype=float)
    eps_ground = 0.95
    l_up = eps_ground * STEFAN_BOLTZMANN * (t_surf + ZERO_CELSIUS) ** 4 + (
        1.0 - eps_ground
    ) * l_down

    # Longwave from the blocked part of the hemisphere comes off building walls
    if wall_temp is None:
        t_wall = ta + 3.0 * cz
    else:
        t_wall = np.asarray(wall_temp, dtype=float)
    l_walls = 0.90 * STEFAN_BOLTZMANN * (t_wall + ZERO_CELSIUS) ** 4
    l_down = svf * l_down + (1.0 - svf) * l_walls

    reflected_sw = ground_albedo * ghi * svf

    a_sw = 1.0 - body_albedo
    a_lw = emissivity_body

    s_str = a_sw * (0.5 * diffuse + 0.5 * reflected_sw + f_p * beam_normal) + a_lw * (
        0.5 * l_down + 0.5 * l_up
    )

    tmrt_k = (s_str / (a_lw * STEFAN_BOLTZMANN)) ** 0.25
    return tmrt_k - ZERO_CELSIUS


# ---------------------------------------------------------------------------
# Black globe temperature
# ---------------------------------------------------------------------------
def globe_temperature(
    t_air,
    wind_speed,
    tmrt,
    globe: GlobeSpec = STANDARD_GLOBE,
    min_wind=0.13,
    tol=1e-6,
    max_iter=80,
):
    """Black-globe temperature Tg [degC] by inverting ISO 7726 Annex B.

    ISO 7726 gives Tmrt as a function of Tg (forward direction):

        Tmrt = [ (Tg+273)^4 + (1.1e8 * v^0.6) / (eps * D^0.4) * (Tg - Ta) ]^0.25 - 273

    We need the opposite direction (we have modelled Tmrt from the radiation
    budget and want the globe reading that WBGT is defined on), so the
    equation is solved numerically. It is monotonic in Tg, so bisection over
    [min(Ta,Tmrt)-5, max(Ta,Tmrt)+60] is safe and cannot diverge.

    Parameters
    ----------
    wind_speed : array_like
        Wind speed **at globe height (~1.1 m)** [m s^-1]. Convert from 10 m
        with `wind.log_profile_scale` before calling.
    min_wind : float, default 0.13
        Floor on wind speed. Below this, forced convection theory breaks down
        and natural convection dominates; ISO/Liljegren both apply a floor.
    """
    ta = np.atleast_1d(np.asarray(t_air, dtype=float))
    tr = np.atleast_1d(np.asarray(tmrt, dtype=float))
    v = np.atleast_1d(np.maximum(np.asarray(wind_speed, dtype=float), min_wind))
    ta, tr, v = np.broadcast_arrays(ta, tr, v)
    ta, tr, v = ta.astype(float), tr.astype(float), v.astype(float)

    coeff = 1.1e8 * v ** 0.6 / (globe.emissivity * globe.diameter_m ** 0.4)

    def forward_tmrt(tg):
        """ISO 7726 Tmrt given a candidate Tg."""
        inner = (tg + ZERO_CELSIUS) ** 4 + coeff * (tg - ta)
        inner = np.maximum(inner, 1.0)
        return inner ** 0.25 - ZERO_CELSIUS

    lo = np.minimum(ta, tr) - 5.0
    hi = np.maximum(ta, tr) + 60.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        too_low = forward_tmrt(mid) < tr
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
        if np.all(hi - lo < tol):
            break

    out = 0.5 * (lo + hi)
    return out if np.ndim(t_air) or np.ndim(tmrt) else float(out[0])
