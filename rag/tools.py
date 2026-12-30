"""Tools the LLM will call. Every number comes from the project's own code."""
import difflib
import json
import math
from datetime import datetime, timedelta, timezone

from dashboard.service import get_forecast
from heatdata import amc_alert_level, daily_summary
from heatstress import ALERT_THRESHOLD

IST = timezone(timedelta(hours=5, minutes=30))


def _today():
    return datetime.now(IST).date()


def _date_for(day):
    offsets = {"today": 0, "tomorrow": 1, "day_after": 2}
    if day in offsets:
        return str(_today() + timedelta(days=offsets[day]))
    return day


def _num(x, digits=1):
    return round(float(x), digits) if math.isfinite(float(x)) else None


def _day_rows(day):
    result = get_forecast()
    date = _date_for(day)
    for d in daily_summary(result):
        if d["date"] == date:
            return result, date, d["wards"]
    return result, date, None


def _find_ward(name, rows):
    names = {r["ward"].lower(): r for r in rows}
    match = difflib.get_close_matches(name.strip().lower(), names, n=1, cutoff=0.7)
    return names[match[0]] if match else None


def _describe(r):
    htsi, t_max = _num(r["peak_htsi"]), _num(r["t_max"])
    work = _num(r["min_work_fraction"] * 100, 0)
    return {
        "ward": r["ward"],
        "peak_htsi": htsi,
        "band": r["band"],
        "heat_stress_alert": None if htsi is None else r["peak_htsi"] >= ALERT_THRESHOLD,
        "peak_hour": _num(r["peak_hour_local"], 0),
        "peak_wbgt_c": _num(r["peak_wbgt"]),
        "max_temperature_c": t_max,
        "amc_alert": None if t_max is None else amc_alert_level(r["t_max"]),
        "lowest_work_percent_per_hour": work,
    }


def _no_data(date):
    return {"error": f"No complete forecast for {date}. Do not guess."}


def get_ward_forecast(ward, day="today"):
    result, date, rows = _day_rows(day)
    if rows is None:
        return _no_data(date)
    row = _find_ward(ward, rows)
    if row is None:
        return {"error": f"Unknown ward '{ward}'.",
                "known_wards": sorted(r["ward"] for r in rows)}
    return {"date": date, "source": result["source"], **_describe(row)}


def compare_wards(ward_a, ward_b, day="today"):
    return {"a": get_ward_forecast(ward_a, day),
            "b": get_ward_forecast(ward_b, day)}


def highest_risk_wards(day="today", count=3):
    result, date, rows = _day_rows(day)
    if rows is None:
        return _no_data(date)
    valid = [r for r in rows if math.isfinite(r["peak_htsi"])]
    valid.sort(key=lambda r: -r["peak_htsi"])
    return {"date": date, "source": result["source"],
            "wards_without_data": len(rows) - len(valid),
            "wards": [_describe(r) for r in valid[:count]]}


if __name__ == "__main__":
    for output in (get_ward_forecast("Odhav", "tomorrow"),
                   compare_wards("paldi", "sabarmati", "tomorrow"),
                   get_ward_forecast("bokadev", "tomorrow"),
                   get_ward_forecast("Mumbai", "tomorrow"),
                   get_ward_forecast("Odhav", "2027-02-15")):
        print(json.dumps(output, indent=2, ensure_ascii=False))
