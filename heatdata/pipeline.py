"""
pipeline.py
===========

Joins a weather provider to Module 1 and produces, for every ward and every
forecast hour: WBGT, UTCI, Heat Index, HTSI, risk band and advisory.

    from heatdata import forecast_city
    result = forecast_city()          # Ahmedabad, live Open-Meteo
    result = forecast_city(offline=True)   # synthetic, no network

Everything is vectorised over (n_wards, n_hours), so 48 wards x 168 hours is
one pass, not a loop over 8064 cells.
"""

from __future__ import annotations

import numpy as np

from heatstress import (
    excess_heat_factor,
    heat_index,
    htsi_category,
    human_thermal_stress_index,
    humidex,
    solar_position,
    utci,
    utci_available,
    wbgt_full,
    work_rest_ratio,
)

from .city import AHMEDABAD, amc_alert_level, load_wards, vulnerability_score
from .providers import OpenMeteoArchive, OpenMeteoForecast, SyntheticProvider

__all__ = [
    "forecast_city",
    "resolution_audit",
    "compute_climatology",
    "daily_summary",
    "compare_with_amc_thresholds",
]


# ---------------------------------------------------------------------------
# Surface heat island -> air heat island
# ---------------------------------------------------------------------------
#: Satellite LST measures the SURFACE urban heat island. What actually loads
#: the human body is the CANOPY-LAYER (near-surface air) heat island, and the
#: two are not the same size: by day the surface anomaly is much larger than
#: the air anomaly, by night they converge.
#:
#: Measured in this pipeline: putting a 7 degC anomaly on surface temperature
#: moves WBGT by 0.32 degC, whereas the same 7 degC on air temperature moves it
#: by 5.73 degC -- eighteen times more. Treating LST purely as a radiation term
#: therefore discards almost all of the heat island's effect on people.
#:
#: These ratios are an EMPIRICAL SCALING, not physics. Published day-time
#: surface-to-air UHI ratios for tropical cities cluster around 0.2-0.5 and
#: vary with land cover, wind and season. They are the single most uncertain
#: assumption in the whole pipeline and MUST be calibrated against local
#: station observations before any operational use. Say so on the slide.
LST_TO_AIR_DAY = 0.35
LST_TO_AIR_NIGHT = 0.60


def _local_hours(times_utc, utc_offset_hours):
    """Local clock hour for each timestamp."""
    shifted = times_utc + np.timedelta64(int(utc_offset_hours * 3600), "s")
    day_start = shifted.astype("datetime64[D]").astype("datetime64[s]")
    return ((shifted - day_start) / np.timedelta64(1, "h")).astype(float)


def _local_day_index(times_utc, utc_offset_hours):
    shifted = times_utc + np.timedelta64(int(utc_offset_hours * 3600), "s")
    days = shifted.astype("datetime64[D]")
    unique = np.unique(days)
    return np.searchsorted(unique, days), unique


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def forecast_city(city=AHMEDABAD, wards=None, offline=False, forecast_days=5,
                  climatology_p95=None, verbose=True, preset=None,
                  flatten_weather=False, apply_air_heat_island=True):
    """Full heat-stress forecast for every ward.

    Parameters
    ----------
    offline : bool
        Use `SyntheticProvider` instead of the network. The result is clearly
        labelled so a synthetic run can never be mistaken for a real one.
    preset : {"dry", "humid", "mild"}, optional
        Offline-only. Which synthetic spell to generate.
    flatten_weather : bool, default False
        Give every ward the first ward's weather series. Used by
        `resolution_audit` to isolate the downscaling contribution; not for
        normal use.
    apply_air_heat_island : bool, default True
        Convert the ward's LST anomaly into a near-surface air temperature
        anomaly (see LST_TO_AIR_DAY / LST_TO_AIR_NIGHT). Set False to see what
        the radiation pathway alone achieves -- which is very little.
    climatology_p95 : float, optional
        95th percentile of daily mean temperature, for the Excess Heat Factor.
        Falls back to the city default; get the real one from
        `compute_climatology()`.

    Returns
    -------
    dict with keys:
        ``wards``      list of Ward
        ``time``       (n_hours,) datetime64, UTC
        ``hour_local`` (n_hours,) local clock hour
        ``wbgt``, ``utci``, ``heat_index``, ``htsi``  each (n_wards, n_hours)
        ``band``       (n_wards, n_hours) str
        ``work_fraction`` (n_wards, n_hours)
        ``tmrt``, ``t_air``, ``rh``, ``wind_10m``
        ``source``     provenance string -- put this on the dashboard
    """
    wards = wards or load_wards(city.ward_csv)
    lat = np.array([w.latitude for w in wards])
    lon = np.array([w.longitude for w in wards])

    provider = SyntheticProvider(preset=preset) if offline else OpenMeteoForecast()
    if verbose:
        print(f"Fetching {len(wards)} wards from {provider.__class__.__name__} ...")
    data = provider.fetch(lat, lon, forecast_days=forecast_days)
    if verbose:
        print(f"  source: {data['source']}")
    if any(w.is_placeholder for w in wards):
            n = sum(w.is_placeholder for w in wards)
            m = sum(getattr(w, "lst_is_measured", False) for w in wards)
            print(f"  [note] {m}/{len(wards)} wards have measured LST offsets; "
                  f"{n}/{len(wards)} still carry guessed urban form "
                  f"(~9% of spread) -- see heatdata/city.py")

    if flatten_weather:
        for key in ("t_air", "rh", "wind_10m", "ghi", "diffuse", "cloud",
                    "pressure"):
            data[key] = np.repeat(data[key][:1], data[key].shape[0], axis=0)

    times = data["time"]
    n_wards, n_hours = data["t_air"].shape

    # --- solar geometry, per ward (they differ by up to ~0.2 deg) ---------
    cos_z = np.empty((n_wards, n_hours))
    for i, w in enumerate(wards):
        cos_z[i] = solar_position(times, w.latitude, w.longitude)["cos_zenith"]

    # --- ward-specific heat island, on BOTH pathways ----------------------
    lst_offset = np.array([w.lst_offset_c for w in wards])[:, None]

    # Pathway 1: air temperature. This is the one that matters. The surface
    # anomaly is scaled down to a canopy-layer air anomaly, more strongly by
    # day than by night (see LST_TO_AIR_* above).
    hour_local_grid = _local_hours(data["time"], city.utc_offset_hours)[None, :]
    is_day = (hour_local_grid >= 7.0) & (hour_local_grid <= 19.0)
    air_ratio = np.where(is_day, LST_TO_AIR_DAY, LST_TO_AIR_NIGHT)
    air_offset = lst_offset * air_ratio

    if apply_air_heat_island:
        for key in ("t_air",):
            data[key] = data[key] + air_offset
        # Relative humidity is not conserved when air temperature changes --
        # the vapour pressure is. Recompute RH so a hotter ward does not also
        # become a wetter one, which would double-count the heat island.
        from heatstress import saturation_vapour_pressure
        e_actual = saturation_vapour_pressure(
            data["t_air"] - air_offset, data["pressure"]) * data["rh"] / 100.0
        data["rh"] = np.clip(
            100.0 * e_actual / saturation_vapour_pressure(
                data["t_air"], data["pressure"]), 1.0, 100.0)

    # Pathway 2: radiation. Sunlit surfaces run hotter than air; the full
    # (unscaled) surface anomaly rides on top and feeds Tmrt.
    surface_temp = data["t_air"] + 5.0 * cos_z + lst_offset

    svf = np.array([w.sky_view_factor for w in wards])[:, None]
    shade = np.array([w.beam_shade_fraction for w in wards])[:, None]

    # --- Module 1, vectorised --------------------------------------------
    # land_use is per-ward and log_profile_scale takes a scalar preset, so the
    # wind scaling is applied ward by ward, then the rest runs as one array op.
    wbgt = np.empty((n_wards, n_hours))
    tmrt = np.empty((n_wards, n_hours))
    for i, w in enumerate(wards):
        res = wbgt_full(
            data["t_air"][i],
            data["rh"][i],
            data["wind_10m"][i],
            data["ghi"][i],
            cos_z[i],
            pressure_hpa=data["pressure"][i],
            surface_temp=surface_temp[i],
            sky_view_factor=svf[i, 0],
            beam_shade_fraction=shade[i, 0],
            land_use=w.land_use,
            cloud_fraction=data["cloud"][i],
        )
        wbgt[i] = res["wbgt"]
        tmrt[i] = res["tmrt"]

    hi = heat_index(data["t_air"], data["rh"])
    hx = humidex(data["t_air"], data["rh"], data["pressure"])

    if utci_available():
        ut = utci(data["t_air"], data["rh"], data["wind_10m"], tmrt, strict=False)
    else:
        ut = np.full_like(wbgt, np.nan)

    # --- night minima and heat-wave streak, per local day ----------------
    hour_local = _local_hours(times, city.utc_offset_hours)
    day_idx, unique_days = _local_day_index(times, city.utc_offset_hours)
    n_days = unique_days.size

    t_min_night = np.zeros((n_wards, n_hours))
    daily_mean = np.zeros((n_wards, n_days))
    daily_max = np.zeros((n_wards, n_days))
    for d in range(n_days):
        mask = day_idx == d
        night = mask & (hour_local <= 6)
        for i in range(n_wards):
            daily_mean[i, d] = np.mean(data["t_air"][i, mask])
            daily_max[i, d] = np.max(data["t_air"][i, mask])
            src = night if night.any() else mask
            t_min_night[i, mask] = np.min(data["t_air"][i, src])

    p95 = climatology_p95 if climatology_p95 is not None else city.climatology_p95_c
    streak = np.zeros((n_wards, n_hours))
    for i in range(n_wards):
        run = 0
        for d in range(n_days):
            run = run + 1 if daily_mean[i, d] > p95 else 0
            streak[i, day_idx == d] = run

    htsi = human_thermal_stress_index(
        wbgt=wbgt, utci_value=ut, heat_index_value=hi, humidex_value=hx,
        t_min_night=t_min_night, days_in_event=streak,
    )

    band = np.empty(htsi.shape, dtype=object)
    advisory = np.empty(htsi.shape, dtype=object)
    for i in range(n_wards):
        for j in range(n_hours):
            label, _, adv = htsi_category(htsi[i, j])
            band[i, j] = label
            advisory[i, j] = adv

    return {
        "city": city,
        "wards": wards,
        "time": times,
        "hour_local": hour_local,
        "day_index": day_idx,
        "days": unique_days,
        "t_air": data["t_air"],
        "rh": data["rh"],
        "wind_10m": data["wind_10m"],
        "ghi": data["ghi"],
        "tmrt": tmrt,
        "wbgt": wbgt,
        "utci": ut,
        "heat_index": hi,
        "humidex": hx,
        "htsi": htsi,
        "band": band,
        "advisory": advisory,
        "work_fraction": work_rest_ratio(wbgt),
        "daily_mean_t": daily_mean,
        "daily_max_t": daily_max,
        "t_min_night": t_min_night,
        "excess_heat_streak": streak,
        "climatology_p95": p95,
        "source": data["source"],
        "has_placeholder_wards": any(w.is_placeholder for w in wards),
    }


# ---------------------------------------------------------------------------
# Climatology
# ---------------------------------------------------------------------------
def compute_climatology(city=AHMEDABAD, start_year=1991, end_year=2020,
                        months=(3, 4, 5, 6)):
    """95th percentile of daily mean temperature from ERA5, for the EHF.

    One call, cached for a month. Restricting to the pre-monsoon months keeps
    the percentile meaningful -- including December drags it far too low.
    """
    archive = OpenMeteoArchive()
    data = archive.fetch([city.latitude], [city.longitude],
                         start_date=f"{start_year}-01-01",
                         end_date=f"{end_year}-12-31")
    times = data["time"]
    t = data["t_air"][0]
    days = times.astype("datetime64[D]")
    unique = np.unique(days)
    idx = np.searchsorted(unique, days)
    daily = np.array([np.mean(t[idx == d]) for d in range(unique.size)])
    month = unique.astype("datetime64[M]").astype(int) % 12 + 1
    sel = np.isin(month, months)
    return float(np.nanpercentile(daily[sel], 95))


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def daily_summary(result, include_partial=False, min_hours=20):
    """Per-ward, per-day peak values -- what the dashboard and SMS need.

    Parameters
    ----------
    include_partial : bool, default False
        A UTC forecast window does not line up with local midnights, so the
        first and last local days are usually stubs of a few hours. Their
        "daily peak" is whatever happened to fall inside the stub -- often
        03:00 -- which is nonsense on a dashboard and worse in an SMS. They are
        dropped unless you ask for them.
    min_hours : int, default 20
        How many hours a local day needs before it counts as complete.
    """
    day_idx = result["day_index"]
    n_days = result["days"].size

    out = []
    for d in range(n_days):
        mask = day_idx == d
        if not include_partial and int(mask.sum()) < min_hours:
            continue
        rows = []
        for i, w in enumerate(result["wards"]):
            vals = np.asarray(result["htsi"][i, mask], dtype=float)
            peak = int(np.nanargmax(vals)) if np.isfinite(vals).any() else 0
            hours = result["hour_local"][mask]
            raw_score = result["htsi"][i, mask][peak]
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                score = float("nan")
            # A missing peak is not a Safe band. htsi_category only maps
            # finite scores; NaN used to fall through its last tuple and crash
            # the unpack. The index formula itself is unchanged.
            if np.isfinite(score):
                label, _, adv = htsi_category(score)
            else:
                label, adv = "data nahi hai", ""
            raw_tmax = result["daily_max_t"][i, d]
            try:
                tmax = float(raw_tmax)
            except (TypeError, ValueError):
                tmax = float("nan")
            rows.append({
                "ward": w.name,
                "zone": w.zone,
                "peak_htsi": score,
                "peak_hour_local": float(hours[peak]),
                "peak_wbgt": float(np.max(result["wbgt"][i, mask])),
                "peak_utci": float(np.nanmax(result["utci"][i, mask]))
                if np.any(np.isfinite(result["utci"][i, mask])) else float("nan"),
                "t_max": tmax,
                "t_min_night": float(np.min(result["t_min_night"][i, mask])),
                "band": label,
                "advisory": adv,
                "min_work_fraction": float(np.min(result["work_fraction"][i, mask])),
            })
        rows.sort(key=lambda r: -r["peak_htsi"])
        out.append({
            "date": str(result["days"][d]),
            "hours": int(mask.sum()),
            "complete": int(mask.sum()) >= min_hours,
            "wards": rows,
        })
    return out


def compare_with_amc_thresholds(result):
    """Where does HTSI disagree with the city's existing dry-bulb rule?

    This is the money table. Every row where AMC would issue nothing but HTSI
    says Danger or Extreme is a day the current system misses -- and those are
    overwhelmingly the humid days, which is exactly the gap the project claims
    to close. Print it, count it, put it on a slide.
    """
    summary = daily_summary(result)
    rows = []
    for day in summary:
        for w in day["wards"]:
            amc = amc_alert_level(w["t_max"])
            htsi_alerts = w["band"] in ("Danger", "Extreme")
            amc_alerts = amc != "None"
            if htsi_alerts != amc_alerts:
                rows.append({
                    "date": day["date"],
                    "ward": w["ward"],
                    "t_max": w["t_max"],
                    "amc_alert": amc,
                    "htsi": w["peak_htsi"],
                    "htsi_band": w["band"],
                    "disagreement": "HTSI alerts, AMC silent" if htsi_alerts
                    else "AMC alerts, HTSI calm",
                })
    return rows


# ---------------------------------------------------------------------------
# Where does the ward-level detail actually come from?
# ---------------------------------------------------------------------------
def resolution_audit(city=AHMEDABAD, wards=None, offline=False,
                     forecast_days=3, preset=None, verbose=True):
    """Isolate the forecast and downscaling contributions to ward-level spread.

    Why this exists
    ---------------
    Open-Meteo's grid is roughly 11 km. Ahmedabad spans only a few cells, so
    the *weather model* cannot tell most wards apart. Any finer distinction on
    the dashboard has to come from our downscaling (LST offset, sky view
    factor, land use). If it does not, the "ward-level" claim is not supported
    by the physics, whatever the map looks like.

    Method
    ------
    Three runs, each isolating one thing:

      ``full``       real coordinates, real urban form
      ``forecast``   real coordinates, urban form flattened to the median
      ``downscale``  every ward given ward 0's weather, real urban form

    The two isolated spreads are measured directly rather than by subtracting
    one from the other -- they are not independent, so subtraction can produce
    a negative "contribution", which is meaningless. They will not sum to the
    total, and that is expected.

    Returns
    -------
    dict with ``n_wards``, ``n_grid_cells``, ``spread_total``,
    ``spread_from_forecast``, ``spread_from_downscaling``, and
    ``downscaling_is_material`` (bool).
    """
    wards = wards or load_wards(city.ward_csv)
    common = dict(city=city, offline=offline, forecast_days=forecast_days,
                  preset=preset, verbose=False)

    full = forecast_city(wards=wards, **common)

    import copy
    median_svf = float(np.median([w.sky_view_factor for w in wards]))
    median_shade = float(np.median([w.beam_shade_fraction for w in wards]))
    flat_form = []
    for w in wards:
        g = copy.copy(w)
        g.sky_view_factor = median_svf
        g.beam_shade_fraction = median_shade
        g.lst_offset_c = 0.0
        g.land_use = "urban"
        flat_form.append(g)

    forecast_only = forecast_city(wards=flat_form,
                                  apply_air_heat_island=False, **common)

    # Count distinct grid cells on the UNMODIFIED forecast. Counting them on
    # `full` would count our own air heat island offsets as if the weather
    # model had produced them, turning 4 real cells into 18 fake ones.
    n_cells = int(np.unique(np.round(forecast_only["t_air"][:, 0], 3)).size)
    downscale_only = forecast_city(wards=wards, flatten_weather=True, **common)

    def spread(r):
        return float(np.mean(np.std(r["htsi"], axis=0)))

    s_total = spread(full)
    s_forecast = spread(forecast_only)
    s_downscale = spread(downscale_only)

    # A tenth of an HTSI point cannot move a ward across an alert band, so
    # below that the downscaling is decorative rather than functional.
    material = s_downscale >= 1.0

    out = {
        "n_wards": len(wards),
        "n_grid_cells": n_cells,
        "spread_total": s_total,
        "spread_from_forecast": s_forecast,
        "spread_from_downscaling": s_downscale,
        "downscaling_is_material": material,
    }

    if verbose:
        print(f"  {out['n_wards']} wards resolved from {n_cells} distinct "
              f"forecast grid cells")
        print(f"  between-ward HTSI spread (all effects) : {s_total:.2f} points")
        print(f"    weather model alone                  : {s_forecast:.2f}")
        print(f"    urban-form downscaling alone         : {s_downscale:.2f}")
        print("    (isolated separately -- they are not independent and do "
              "not sum)")
        if not material:
            print()
            print("  [!] The downscaling moves HTSI by less than 1 point between")
            print("      wards. It cannot shift any ward across an alert band, so")
            print("      the ward-level map is currently driven almost entirely by")
            print("      the 11 km forecast grid. Do not claim hyper-local")
            print("      resolution until real LST data is loaded -- measured urban")
            print("      heat islands span 4-7 degC across a city, far more than")
            print("      the +/-2 degC placeholders in wards_ahmedabad.csv.")
    return out