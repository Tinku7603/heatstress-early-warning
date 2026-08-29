"""
validation.py
=============

Module 5: does this system actually work on a real heat wave?

Everything up to here has been built and unit-tested, but the pipeline has
never seen a genuine Ahmedabad heat episode. This module replays past
pre-monsoon seasons from ERA5 and asks two questions that can be answered
honestly with the data on hand:

  1. **Lead time.** On days when AMC's dry-bulb rule eventually fired, how many
     days earlier did HTSI first reach Danger? The problem statement asks for
     3-5 days of advance warning; this measures whether that is achieved.

  2. **The humid gap, on real data.** Across a whole season, how many days had
     HTSI at Danger or above while air temperature stayed below AMC's 41 degC
     trigger? Until now that gap has only been demonstrated on synthetic data.

What this module deliberately does NOT do
-----------------------------------------
It does not correlate against mortality. Daily death counts for Ahmedabad 2010
are published in the epidemiological literature but are not bundled here, and
inventing a series to correlate against would produce a convincing-looking
figure that means nothing. If you obtain a real daily mortality series, load it
with `attach_mortality()` and `correlate_with_mortality()` will do the work --
with the correlation reported honestly, including when it is weak.

A caution about the input
-------------------------
ERA5 is a reanalysis on a ~11 km grid, not a station record. For a single city
in an extreme event it can differ from what the IMD thermometer at Ahmedabad
actually read, usually by smoothing the extremes. Treat the absolute
temperatures as indicative and the *relative* comparisons -- HTSI versus
dry-bulb, one day versus another -- as the real result.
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
)

from .city import AHMEDABAD, amc_alert_level
from .providers import OpenMeteoArchive

__all__ = [
    "replay_season",
    "lead_time_analysis",
    "seasonal_gap_analysis",
    "attach_mortality",
    "correlate_with_mortality",
    "AMC_YELLOW_C",
]

#: AMC's lowest heat-alert trigger, in daily maximum air temperature.
AMC_YELLOW_C = 41.0


def replay_season(year, city=AHMEDABAD, start_month=3, end_month=6,
                  climatology_p95=None, verbose=True):
    """Recompute HTSI for one pre-monsoon season from ERA5.

    Returns a dict of daily series: date, t_max, t_min_night, peak WBGT, peak
    HTSI, band, and what AMC's rule would have said.

    A single point at the city centre is used rather than all wards. Ward
    downscaling is a spatial correction; the questions here are temporal, and
    mixing the two would make it unclear whether a result came from the event
    or from our own offsets.
    """
    start = f"{year}-{start_month:02d}-01"
    end_day = 30 if end_month in (4, 6, 9, 11) else 31
    end = f"{year}-{end_month:02d}-{end_day}"

    if verbose:
        print(f"  fetching ERA5 for {city.name}, {start} to {end} ...")

    archive = OpenMeteoArchive()
    data = archive.fetch([city.latitude], [city.longitude],
                         start_date=start, end_date=end)

    times = data["time"]
    pos = solar_position(times, city.latitude, city.longitude)
    cz = pos["cos_zenith"]

    res = wbgt_full(
        data["t_air"][0], data["rh"][0], data["wind_10m"][0],
        data["ghi"][0], cz,
        pressure_hpa=data["pressure"][0],
        cloud_fraction=data["cloud"][0],
        land_use="urban",
    )

    hi = heat_index(data["t_air"][0], data["rh"][0])
    hx = humidex(data["t_air"][0], data["rh"][0], data["pressure"][0])
    ut = (utci(data["t_air"][0], data["rh"][0], data["wind_10m"][0],
               res["tmrt"], strict=False)
          if utci_available() else np.full_like(hi, np.nan))

    # --- group into local days -------------------------------------------
    shifted = times + np.timedelta64(int(city.utc_offset_hours * 3600), "s")
    day_keys = shifted.astype("datetime64[D]")
    unique_days = np.unique(day_keys)
    day_idx = np.searchsorted(unique_days, day_keys)
    hour_local = ((shifted - day_keys.astype("datetime64[s]"))
                  / np.timedelta64(1, "h")).astype(float)

    n_days = unique_days.size
    t_max = np.zeros(n_days)
    t_mean = np.zeros(n_days)
    t_night = np.zeros(n_days)
    for d in range(n_days):
        m = day_idx == d
        t_max[d] = np.max(data["t_air"][0][m])
        t_mean[d] = np.mean(data["t_air"][0][m])
        night = m & (hour_local <= 6)
        t_night[d] = np.min(data["t_air"][0][night if night.any() else m])

    p95 = climatology_p95 if climatology_p95 is not None else city.climatology_p95_c
    streak_daily = np.zeros(n_days)
    run = 0
    for d in range(n_days):
        run = run + 1 if t_mean[d] > p95 else 0
        streak_daily[d] = run

    # HTSI hourly, then reduced to the daily peak
    streak_hourly = streak_daily[day_idx]
    night_hourly = t_night[day_idx]
    htsi_hourly = human_thermal_stress_index(
        wbgt=res["wbgt"], utci_value=ut, heat_index_value=hi, humidex_value=hx,
        t_min_night=night_hourly, days_in_event=streak_hourly,
    )

    peak_htsi = np.zeros(n_days)
    peak_wbgt = np.zeros(n_days)
    peak_hour = np.zeros(n_days)
    for d in range(n_days):
        m = day_idx == d
        j = int(np.argmax(htsi_hourly[m]))
        peak_htsi[d] = htsi_hourly[m][j]
        peak_wbgt[d] = np.max(res["wbgt"][m])
        peak_hour[d] = hour_local[m][j]

    bands = [htsi_category(v)[0] for v in peak_htsi]
    amc = [amc_alert_level(v) for v in t_max]
    ehf = excess_heat_factor(t_mean, climatology_p95=p95)

    if verbose:
        print(f"  {n_days} days, source: {data['source']}")

    return {
        "year": year,
        "city": city.name,
        "dates": unique_days,
        "t_max": t_max,
        "t_mean": t_mean,
        "t_min_night": t_night,
        "peak_wbgt": peak_wbgt,
        "peak_htsi": peak_htsi,
        "peak_hour_local": peak_hour,
        "band": bands,
        "amc_alert": amc,
        "excess_heat_factor": ehf,
        "streak": streak_daily,
        "climatology_p95": p95,
        "source": data["source"],
        "mortality": None,
    }


# ---------------------------------------------------------------------------
def lead_time_analysis(season, htsi_threshold=60.0, amc_threshold=AMC_YELLOW_C,
                       max_lookback=10):
    """How many days before AMC's rule does HTSI first warn?

    For each contiguous AMC alert episode, walk backwards to find the first day
    on which HTSI was already at or above `htsi_threshold` (Danger) in an
    unbroken run leading into the episode.

    A negative lead time would mean HTSI warned *later* than the dry-bulb rule.
    That is reported rather than hidden -- if it happens often, the index is
    mis-tuned, not the city.
    """
    amc_hot = np.array([a != "None" for a in season["amc_alert"]])
    htsi_hot = season["peak_htsi"] >= htsi_threshold

    episodes, in_ep = [], False
    for i, hot in enumerate(amc_hot):
        if hot and not in_ep:
            start, in_ep = i, True
        elif not hot and in_ep:
            episodes.append((start, i - 1))
            in_ep = False
    if in_ep:
        episodes.append((start, len(amc_hot) - 1))

    rows = []
    for start, end in episodes:
        lead = 0
        j = start - 1
        while j >= 0 and lead < max_lookback and htsi_hot[j]:
            lead += 1
            j -= 1
        # If HTSI was not already warning on the AMC start day itself, the
        # index is behind, not ahead.
        if not htsi_hot[start]:
            lead = -1
        rows.append({
            "amc_start": str(season["dates"][start]),
            "amc_end": str(season["dates"][end]),
            "duration_days": end - start + 1,
            "peak_t_max": float(np.max(season["t_max"][start:end + 1])),
            "peak_htsi": float(np.max(season["peak_htsi"][start:end + 1])),
            "lead_days": lead,
        })

    leads = [r["lead_days"] for r in rows if r["lead_days"] >= 0]
    return {
        "threshold_htsi": htsi_threshold,
        "threshold_amc_c": amc_threshold,
        "episodes": rows,
        "n_episodes": len(rows),
        "mean_lead_days": float(np.mean(leads)) if leads else None,
        "max_lead_days": int(np.max(leads)) if leads else None,
        "n_episodes_htsi_late": sum(1 for r in rows if r["lead_days"] < 0),
    }


def seasonal_gap_analysis(season, htsi_threshold=60.0,
                          amc_threshold=AMC_YELLOW_C):
    """Days where the two approaches disagree, on real reanalysis data."""
    htsi_hot = season["peak_htsi"] >= htsi_threshold
    amc_hot = season["t_max"] >= amc_threshold

    missed = np.flatnonzero(htsi_hot & ~amc_hot)
    over = np.flatnonzero(~htsi_hot & amc_hot)

    def rows_for(idx):
        return [{
            "date": str(season["dates"][i]),
            "t_max": round(float(season["t_max"][i]), 1),
            "t_min_night": round(float(season["t_min_night"][i]), 1),
            "peak_wbgt": round(float(season["peak_wbgt"][i]), 1),
            "peak_htsi": round(float(season["peak_htsi"][i]), 1),
            "band": season["band"][i],
            "amc_alert": season["amc_alert"][i],
        } for i in idx]

    return {
        "n_days": len(season["dates"]),
        "htsi_hot_amc_silent": len(missed),
        "amc_hot_htsi_calm": len(over),
        "both_agree": int(np.sum(htsi_hot == amc_hot)),
        "missed_days": rows_for(missed),
        "over_days": rows_for(over),
    }


# ---------------------------------------------------------------------------
# Mortality -- only if you have a real series
# ---------------------------------------------------------------------------
def attach_mortality(season, dates, counts):
    """Attach an observed daily mortality series.

    Parameters
    ----------
    dates : sequence of 'YYYY-MM-DD' strings
    counts : sequence of numbers, same length

    Only supply figures from a published source or an official record. A
    correlation against invented numbers looks exactly like a correlation
    against real ones, which is what makes it dangerous.
    """
    lookup = {str(np.datetime64(d, "D")): float(c)
              for d, c in zip(dates, counts)}
    series = np.array([lookup.get(str(d), np.nan) for d in season["dates"]])
    if np.all(np.isnan(series)):
        raise ValueError(
            "No supplied date matched this season. Check that the dates cover "
            f"{season['dates'][0]} to {season['dates'][-1]}.")
    season["mortality"] = series
    return season


def correlate_with_mortality(season, lags=(0, 1, 2, 3)):
    """Correlate HTSI and plain T-max against observed mortality, by lag.

    Both are reported. If HTSI does not beat plain dry-bulb temperature at
    predicting deaths, that is the single most important thing to know about
    this project, and it should be said out loud rather than buried.
    """
    if season.get("mortality") is None:
        raise ValueError(
            "No mortality series attached. Use attach_mortality() with a real "
            "published daily series -- this function will not invent one.")

    deaths = season["mortality"]
    out = []
    for lag in lags:
        d = deaths[lag:] if lag else deaths
        n = d.size
        h = season["peak_htsi"][:n]
        t = season["t_max"][:n]
        ok = np.isfinite(d) & np.isfinite(h) & np.isfinite(t)
        if ok.sum() < 5:
            out.append({"lag_days": lag, "n": int(ok.sum()),
                        "htsi_r": None, "t_max_r": None})
            continue
        out.append({
            "lag_days": lag,
            "n": int(ok.sum()),
            "htsi_r": round(float(np.corrcoef(h[ok], d[ok])[0, 1]), 3),
            "t_max_r": round(float(np.corrcoef(t[ok], d[ok])[0, 1]), 3),
        })

    best = max((r for r in out if r["htsi_r"] is not None),
               key=lambda r: abs(r["htsi_r"]), default=None)
    verdict = None
    if best:
        verdict = ("HTSI outperforms dry-bulb temperature"
                   if abs(best["htsi_r"]) > abs(best["t_max_r"])
                   else "Dry-bulb temperature performs as well or better -- "
                        "say so, and investigate why")
    return {"by_lag": out, "best_lag": best, "verdict": verdict}