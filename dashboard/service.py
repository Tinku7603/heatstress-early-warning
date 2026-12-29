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

try:
    from dotenv import load_dotenv
    from pathlib import Path
    # Anchor to this file's location, not the current working directory --
    # this way it finds .env whether uvicorn is launched from the project
    # root, from dashboard/, or from anywhere else.
    _env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=_env_path)
except ImportError:
    pass  # python-dotenv not installed; env vars must be set another way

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

#: Shown apart from the model's heat-stress alert (HTSI >= ALERT_THRESHOLD).
OFFICIAL_TEMPERATURE_WARNING_LABEL = "Official temperature warning"
OFFICIAL_TEMPERATURE_WARNING_MESSAGE = (
    "Humare model ne heat stress alert nahi diya hai, lekin "
    "temperature AMC ki warning limit par hai. Savdhani rakhein, "
    "paani peete rahein aur dhoop se bachein."
)
#: Missing HTSI or t_max must not be rendered as a quiet "safe" ward.
DATA_MISSING_LABEL = "data nahi hai"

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


def _is_missing_number(value):
    """True for None, NaN, inf, and values that are not numbers."""
    if value is None:
        return True
    try:
        return not np.isfinite(float(value))
    except (TypeError, ValueError):
        return True


def official_temperature_status(peak_htsi, t_max):
    """Classify one ward-day. This is not the model heat-stress alert.

    An official warning fires only when the peak is below ``ALERT_THRESHOLD``
    and ``amc_alert_level`` would already warn. A missing peak or ``t_max``
    is reported as "data nahi hai" and is never treated as safe.
    """
    htsi_missing = _is_missing_number(peak_htsi)
    tmax_missing = _is_missing_number(t_max)
    if htsi_missing or tmax_missing:
        return {
            "state": "missing",
            "label": DATA_MISSING_LABEL,
            "official_temperature_warning": False,
            "message": None,
            "amc_alert": None,
            "peak_htsi": None if htsi_missing else round(float(peak_htsi), 1),
            "t_max": None if tmax_missing else round(float(t_max), 1),
        }
    amc = amc_alert_level(t_max)
    official = float(peak_htsi) < ALERT_THRESHOLD and amc != "None"
    return {
        "state": "official" if official else "none",
        "label": OFFICIAL_TEMPERATURE_WARNING_LABEL if official else None,
        "official_temperature_warning": official,
        "message": OFFICIAL_TEMPERATURE_WARNING_MESSAGE if official else None,
        "amc_alert": amc,
        "peak_htsi": round(float(peak_htsi), 1),
        "t_max": round(float(t_max), 1),
    }


def _annotate_official(ward):
    status = official_temperature_status(ward.get("peak_htsi"), ward.get("t_max"))
    ward["official_temperature_warning"] = status["official_temperature_warning"]
    ward["data_status"] = DATA_MISSING_LABEL if status["state"] == "missing" else None
    return status


def build_forecast(result):
    days = daily_summary(result)
    for day in days:
        for ward in day["wards"]:
            _annotate_official(ward)
    return {
        "city": result["city"].name,
        "source": result["source"],
        "generated_at": _CACHE["fetched_at"],
        "days": days,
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


def build_official_warnings(result):
    """Wards where AMC's temperature rule warns and the model does not.

    Kept out of ``build_alerts`` so the heat-stress list, the alert threshold,
    and the live SMS path stay unchanged. Missing HTSI or ``t_max`` is listed
    under ``missing`` with the label "data nahi hai".
    """
    warnings = []
    missing = []
    for day in daily_summary(result):
        for ward in day["wards"]:
            status = _annotate_official(ward)
            row = {
                "date": day["date"],
                "ward": ward["ward"],
                "zone": ward["zone"],
                "peak_htsi": status["peak_htsi"],
                "t_max": status["t_max"],
                "amc_alert": status["amc_alert"],
                "label": status["label"],
            }
            if status["state"] == "official":
                row["message"] = status["message"]
                warnings.append(row)
            elif status["state"] == "missing":
                missing.append(row)
    return {
        "label": OFFICIAL_TEMPERATURE_WARNING_LABEL,
        "message": OFFICIAL_TEMPERATURE_WARNING_MESSAGE,
        "count": len(warnings),
        "warnings": warnings,
        "missing_label": DATA_MISSING_LABEL,
        "missing": missing,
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
            "(492 days) against the city's existing 41 degC rule.",
            "calibration_table": [
                {"threshold": 60, "lead_days": 6.8, "late_episodes": 0,
                 "days_flagged_pct": 42.1, "real_heat_missed": 0},
                {"threshold": 65, "lead_days": 4.4, "late_episodes": 3,
                 "days_flagged_pct": 29.7, "real_heat_missed": 4},
                {"threshold": 70, "lead_days": 4.4, "late_episodes": 9,
                 "days_flagged_pct": 19.1, "real_heat_missed": 16},
                {"threshold": 80, "lead_days": 0.8, "late_episodes": 21,
                 "days_flagged_pct": 3.7, "real_heat_missed": 76},
            ],
            "note": "Choosing this threshold is a policy trade-off between "
                    "missed danger and alarm fatigue. At 70 the index misses "
                    "16 days the AMC rule flags; those are shown separately "
                    "as official temperature warnings.",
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


# ---------------------------------------------------------------------------
# Live SMS dispatch -- opt-in, demo-day only
# ---------------------------------------------------------------------------
#
# This sends a REAL text message via Twilio. It exists so the team can show a
# judge an actual phone buzzing on demo day, not to run an unattended public
# alert service -- this system's thresholds have not been validated against
# Ahmedabad health outcomes (see heatdata/validation.py's mortality module),
# so nothing here should be wired to fire on its own in production.
#
# Everything below is OFF unless every one of these is explicitly set:
#   LIVE_DISPATCH_ENABLED=1            -- the feature flag
#   TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER
#   DEMO_ALERT_PHONE                   -- the ONE number everything goes to
#
# There is deliberately no per-ward "zone officer" phone book here. Real
# government contact numbers should not be invented, and routing real alerts
# to real officials is a policy decision for AMC to make, not a hackathon
# demo default.
MAX_LIVE_MESSAGES = 3  # hard safety cap per call, regardless of alert count


def live_dispatch_status():
    """What would happen if dry_run=False were requested right now."""
    missing = [name for name in (
        "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
        "TWILIO_FROM_NUMBER", "DEMO_ALERT_PHONE",
    ) if not os.environ.get(name)]
    enabled = os.environ.get("LIVE_DISPATCH_ENABLED") == "1"
    try:
        import twilio  # noqa: F401
        has_twilio = True
    except ImportError:
        has_twilio = False
    return {
        "enabled_flag": enabled,
        "twilio_installed": has_twilio,
        "missing_env": missing,
        "ready": enabled and has_twilio and not missing,
    }


def send_live_dispatch(result, min_htsi=None, channel="sms"):
    """Actually send SMS via Twilio, to the single configured demo number.

    Raises RuntimeError with a clear reason if any precondition is not met --
    callers (the API layer) turn that into an HTTP error rather than silently
    doing nothing.
    """
    status = live_dispatch_status()
    if not status["enabled_flag"]:
        raise RuntimeError(
            "LIVE_DISPATCH_ENABLED is not set to '1'. Live dispatch is "
            "opt-in on purpose -- see the comment above send_live_dispatch.")
    if not status["twilio_installed"]:
        raise RuntimeError("twilio is not installed. pip install twilio")
    if status["missing_env"]:
        raise RuntimeError(
            "Missing required env vars: " + ", ".join(status["missing_env"]))

    from twilio.rest import Client
    import json as _json

    preview = build_dispatch_preview(result, min_htsi=min_htsi, channel=channel)
    to_number = os.environ["DEMO_ALERT_PHONE"]
    from_number = os.environ["TWILIO_FROM_NUMBER"]
    content_sid = os.environ.get("TWILIO_CONTENT_SID")  # see .env.example
    client = Client(os.environ["TWILIO_ACCOUNT_SID"],
                    os.environ["TWILIO_AUTH_TOKEN"])

    if channel == "whatsapp":
        # Twilio's WhatsApp Sandbox is free on a trial account and does NOT
        # have the "predefined SMS templates only" restriction that SMS
        # trial numbers do -- freeform text works once the demo phone has
        # joined the sandbox (send "join <code>" to it once from WhatsApp).
        # This also matches the problem statement's own "SMS/WhatsApp
        # alerts" requirement -- WhatsApp is not a workaround, it's an
        # equally valid channel.
        to_number = f"whatsapp:{to_number}"
        from_number = f"whatsapp:{from_number}"
        content_sid = None  # not needed/used for WhatsApp sandbox freeform

    sent = []
    capped = preview["messages"][:MAX_LIVE_MESSAGES]
    for m in capped:
        if content_sid:
            # Brand-new Twilio trial SMS accounts reject free-text bodies
            # ("Trial accounts can only use predefined SMS templates") and
            # require a pre-approved Content Template instead. See
            # .env.example for how to create one and get its SID.
            msg = client.messages.create(
                content_sid=content_sid,
                content_variables=_json.dumps({"1": m["text"]}),
                from_=from_number, to=to_number)
        else:
            msg = client.messages.create(body=m["text"], from_=from_number,
                                         to=to_number)
        sent.append({"ward_text": m["text"][:40] + "...", "sid": msg.sid,
                     "status": msg.status})

    return {
        "dry_run": False,
        "requested": preview["count"],
        "sent": len(sent),
        "capped_at": MAX_LIVE_MESSAGES,
        "to": to_number,
        "messages": sent,
    }