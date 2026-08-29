"""
service.py
==========

All the data shaping for the dashboard, with **no web framework imports**.

Splitting this out from `api.py` is not tidiness for its own sake: it means the
logic can be unit-tested without installing FastAPI, and it means the same
functions can later feed a CLI, a scheduled SMS job, or a different web
framework without being rewritten.

Every function here returns plain JSON-safe Python -- no NumPy scalars, no NaN.
`clean()` exists because JSON has no NaN literal, and a masked hour must reach
the browser as `null` rather than as a string that silently plots as zero.
"""

from __future__ import annotations

import time
import os
import numpy as np

from heatdata import (
    amc_alert_level,
    compare_with_amc_thresholds,
    daily_summary,
    forecast_city,
    resolution_audit,
)
from heatstress import ALERT_THRESHOLD
from heatdata.pipeline import LST_TO_AIR_DAY, LST_TO_AIR_NIGHT

BAND_ORDER = ["Safe", "Caution", "Warning", "Danger", "Extreme"]
TTL_SECONDS = 1800.0

_CACHE = {"result": None, "fetched_at": 0.0, "audit": None}

#: HEATSTRESS_OFFLINE=1 forces the synthetic provider -- venue-wifi insurance.
#: Unset by default, so normal behaviour is unchanged.
_FORCE_OFFLINE = os.environ.get("HEATSTRESS_OFFLINE", "").lower() in ("1", "true", "yes")

def clean(x):
    """NumPy array -> JSON-safe list, with NaN as None."""
    a = np.atleast_1d(np.asarray(x, dtype=float))
    return [None if not np.isfinite(v) else round(float(v), 2) for v in a]


def get_forecast(force=False, offline=False, preset=None):
    """Cached forecast. Recomputing per request would hammer Open-Meteo."""
    age = time.time() - _CACHE["fetched_at"]
    if force or _CACHE["result"] is None or age > TTL_SECONDS:
        _CACHE["result"] = forecast_city(offline=offline or _FORCE_OFFLINE,
                                         forecast_days=5,
                                         preset=preset, verbose=False)
        _CACHE["fetched_at"] = time.time()
    return _CACHE["result"]


def build_wards(result):
    return {"wards": [{
        "name": w.name,
        "zone": w.zone,
        "lat": w.latitude,
        "lon": w.longitude,
        "land_use": w.land_use,
        "sky_view_factor": w.sky_view_factor,
        "lst_offset_c": round(w.lst_offset_c, 2),
        "lst_is_measured": bool(w.lst_is_measured),
        "coordinates_are_placeholder": bool(w.is_placeholder),
    } for w in result["wards"]]}


def build_forecast(result):
    return {
        "city": result["city"].name,
        "source": result["source"],
        "generated_at": _CACHE["fetched_at"],
        "days": daily_summary(result),
        "bands": BAND_ORDER,
    }


def build_ward_detail(result, name):
    """One ward's hourly series. Raises KeyError if the name is unknown."""
    names = [w.name for w in result["wards"]]
    if name not in names:
        raise KeyError(name)
    i = names.index(name)
    w = result["wards"][i]
    return {
        "name": w.name,
        "zone": w.zone,
        "lat": w.latitude,
        "lon": w.longitude,
        "lst_offset_c": round(w.lst_offset_c, 2),
        "time": [str(t) for t in result["time"]],
        "hour_local": clean(result["hour_local"]),
        "t_air": clean(result["t_air"][i]),
        "rh": clean(result["rh"][i]),
        "wbgt": clean(result["wbgt"][i]),
        "utci": clean(result["utci"][i]),
        "heat_index": clean(result["heat_index"][i]),
        "htsi": clean(result["htsi"][i]),
        "band": [str(b) for b in result["band"][i]],
        "work_fraction": clean(result["work_fraction"][i]),
    }


def build_alerts(result, min_htsi=None, min_band=None):
    """Wards to alert on.

    Parameters
    ----------
    min_htsi : float, optional
        Numeric HTSI cut-off. Defaults to `ALERT_THRESHOLD` (70), which was
        chosen by replaying four seasons -- see the table in heatstress/htsi.py.
    min_band : str, optional
        Legacy band-name filter ("Danger", "Extreme", ...). Kept so existing
        callers keep working, but the numeric threshold is preferred: the bands
        are a scientific mapping onto published stress categories, while the
        alert cut-off is an operational choice, and conflating the two means
        you cannot tune one without distorting the other.
    """
    if min_band is not None:
        if min_band not in BAND_ORDER:
            raise ValueError(f"min_band must be one of {BAND_ORDER}")
        floor = BAND_ORDER.index(min_band)
        passes = lambda w: BAND_ORDER.index(w["band"]) >= floor  # noqa: E731
        label = min_band
    else:
        cutoff = ALERT_THRESHOLD if min_htsi is None else float(min_htsi)
        passes = lambda w: w["peak_htsi"] >= cutoff  # noqa: E731
        label = f"HTSI >= {cutoff:g}"

    alerts = []
    for day in daily_summary(result):
        for w in day["wards"]:
            if passes(w):
                alerts.append({
                    "date": day["date"],
                    "ward": w["ward"],
                    "zone": w["zone"],
                    "band": w["band"],
                    "peak_htsi": round(w["peak_htsi"], 1),
                    "peak_hour_local": w["peak_hour_local"],
                    "peak_wbgt": round(w["peak_wbgt"], 1),
                    "t_max": round(w["t_max"], 1),
                    "amc_would_say": amc_alert_level(w["t_max"]),
                    "advisory": w["advisory"],
                    "safe_work_fraction": round(w["min_work_fraction"], 2),
                })
    return {
        "criterion": label,
        "alert_threshold": ALERT_THRESHOLD if min_htsi is None else float(min_htsi),
        "count": len(alerts),
        "alerts": alerts,
    }


def build_gap(result):
    rows = compare_with_amc_thresholds(result)
    missed = [x for x in rows if x["disagreement"].startswith("HTSI")]
    return {
        "total_disagreements": len(rows),
        "htsi_alerts_amc_silent": len(missed),
        "amc_alerts_htsi_calm": len(rows) - len(missed),
        "rows": rows,
    }


def build_provenance(result, include_audit=False):
    """Everything a sceptical reviewer should be able to check.

    Deliberately verbose. A system built on placeholder geometry and an
    empirically scaled heat island must publish those caveats through the same
    interface it publishes its alerts.
    """
    wards = result["wards"]
    audit = None
    if include_audit:
        if _CACHE["audit"] is None:
            _CACHE["audit"] = resolution_audit(forecast_days=3, verbose=False)
        audit = _CACHE["audit"]

    return {
        "weather": {
            "source": result["source"],
            "grid_resolution_km": 11,
            "note": "Open-Meteo / ECMWF. The model cannot resolve individual "
                    "wards; ward detail comes from downscaling.",
        },
        "heat_island": {
            "source": "Landsat 8/9 Collection 2 surface temperature, 30 m, "
                      "pre-monsoon clear-sky composite",
            "cross_checked_against": "MODIS MOD11A1/MYD11A1, 1 km",
            "wards_with_measured_lst": sum(bool(w.lst_is_measured)
                                           for w in wards),
            "wards_total": len(wards),
            "surface_to_air_ratio_day": LST_TO_AIR_DAY,
            "surface_to_air_ratio_night": LST_TO_AIR_NIGHT,
            "caveat": "Satellite LST measures the SURFACE heat island; human "
                      "heat stress is driven by the near-surface AIR heat "
                      "island. The ratio between them is an empirical scaling, "
                      "not physics, and is the most uncertain assumption in "
                      "this system. It must be calibrated against local station "
                      "observations before operational use.",
        },
        "geometry": {
            "ward_coordinates_are_placeholders":
                any(bool(w.is_placeholder) for w in wards),
            "caveat": "Ward positions are approximate locality centres, not "
                      "surveyed ward centroids, and LST is sampled in a buffer "
                      "rather than a ward polygon. Replace with the AMC ward "
                      "shapefile before claiming administrative accuracy.",
        },
        "alerting": {
            "htsi_alert_threshold": ALERT_THRESHOLD,
            "chosen_by": "Replay of four Ahmedabad pre-monsoon seasons "
                         "(123 days) against the city's existing 41 degC rule.",
            "calibration_table": [
                {"threshold": 60, "lead_days": 7.0, "late_episodes": 0,
                 "days_flagged_pct": 33.3, "real_heat_missed": 0},
                {"threshold": 70, "lead_days": 4.5, "late_episodes": 3,
                 "days_flagged_pct": 21.1, "real_heat_missed": 6},
                {"threshold": 80, "lead_days": 1.0, "late_episodes": 7,
                 "days_flagged_pct": 6.5, "real_heat_missed": 30},
            ],
            "note": "Choosing this threshold is a policy trade-off between "
                    "missed danger and alarm fatigue, not a technical default. "
                    "At 60 the index is effectively always on; at 80 it misses "
                    "30 days the existing rule catches. 70 gives 4.5 days of "
                    "lead time, inside the 3-5 day window requested.",
        },
        "indices": {
            "wbgt": "ISO 7243, solved from the wick and globe energy balances. "
                    "Validated against thermofeel's Liljegren implementation: "
                    "bias -0.46 degC, max |diff| 0.75 degC over a 10-case grid.",
            "utci": "pythermalcomfort (operational 210-term polynomial).",
            "htsi": "Composite of WBGT/UTCI/HI/Humidex normalised onto each "
                    "index's own published stress bands, with night-relief and "
                    "event-duration terms. Weights are a documented judgement, "
                    "not a fit to mortality data.",
        },
        "not_yet_done": [
            "No mortality or hospitalisation data is used. The Mortality Risk "
            "Index in the problem statement is NOT implemented; HTSI is a "
            "hazard index, not a predicted death count.",
            "Vulnerability weighting is flat at 0.5 -- Census ward demographics "
            "are not loaded.",
            "No validation against a past Ahmedabad heat wave.",
        ],
        "resolution_audit": audit,
    }


def build_dispatch_preview(result, min_htsi=None, channel="sms"):
    """Render the messages that WOULD be sent. Sends nothing."""
    alerts = build_alerts(result, min_htsi=min_htsi)["alerts"]
    messages = []
    for a in alerts:
        messages.append({
            "to": f"<{a['zone']} zone officer>",
            "channel": channel,
            "text": (
                f"HEAT ALERT {a['band'].upper()} | {a['ward']} | {a['date']}\n"
                f"Thermal stress index {a['peak_htsi']:.0f}/100, peak "
                f"{a['peak_hour_local']:.0f}:00. WBGT {a['peak_wbgt']:.1f}C.\n"
                f"Safe outdoor work: {a['safe_work_fraction'] * 100:.0f}% of "
                f"each hour.\n"
                f"{a['advisory']}"
            ),
        })
    return {"dry_run": True, "count": len(messages), "messages": messages}