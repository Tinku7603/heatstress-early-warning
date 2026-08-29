"""
api.py
======

Module 4: the HTTP layer. A thin wrapper over `dashboard.service`, which holds
all the actual logic and has no web-framework dependency -- so the data shaping
is unit-tested (see tests/test_dashboard.py) even where FastAPI is not
installed.

    pip install fastapi uvicorn
    python -m uvicorn dashboard.api:app --reload
    open http://127.0.0.1:8000

Endpoints
---------
    GET  /                      the dashboard
    GET  /api/forecast          all wards, per day, worst first
    GET  /api/wards             ward metadata + measured LST offsets
    GET  /api/ward/{name}       one ward's hourly series
    GET  /api/alerts            wards at or above a band
    GET  /api/gap               where HTSI disagrees with AMC's dry-bulb rule
    GET  /api/provenance        sources, caveats, what is NOT implemented
    POST /api/dispatch          render the SMS/WhatsApp messages (dry run only)
"""

from __future__ import annotations

from typing import Optional

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The dashboard needs FastAPI.\n"
        "  pip install fastapi uvicorn\n"
        "(dashboard.service works without it and is where the logic lives)"
    ) from exc

from . import service
from .frontend import INDEX_HTML

app = FastAPI(title="Ahmedabad Heat Stress Early Warning", version="0.1.0")


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML


@app.get("/api/wards")
def get_wards():
    return service.build_wards(service.get_forecast())


@app.get("/api/forecast")
def get_forecast(refresh: bool = False):
    return service.build_forecast(service.get_forecast(force=refresh))


@app.get("/api/ward/{name}")
def get_ward(name: str):
    try:
        return service.build_ward_detail(service.get_forecast(), name)
    except KeyError:
        known = [w.name for w in service.get_forecast()["wards"]]
        raise HTTPException(404, f"Unknown ward {name!r}. Known: {known}")


@app.get("/api/alerts")
def get_alerts(
    min_htsi: Optional[float] = Query(
        None, ge=0, le=100,
        description="HTSI cut-off. Defaults to the calibrated 70."),
    min_band: Optional[str] = Query(
        None, pattern="^(Safe|Caution|Warning|Danger|Extreme)$",
        description="Legacy band filter; prefer min_htsi."),
):
    return service.build_alerts(service.get_forecast(), min_htsi=min_htsi,
                                min_band=min_band)


@app.get("/api/gap")
def get_gap():
    return service.build_gap(service.get_forecast())


@app.get("/api/provenance")
def get_provenance(include_audit: bool = False):
    return service.build_provenance(service.get_forecast(), include_audit)


@app.post("/api/dispatch")
def dispatch(min_htsi: Optional[float] = None, dry_run: bool = True,
             channel: str = "sms"):
    """Render the alert messages. Sends nothing.

    Live dispatch is deliberately not implemented. Wiring a real SMS or
    WhatsApp gateway to thresholds that have never been validated against local
    health outcomes could cause real harm in either direction: alarm fatigue
    from over-warning, or missed alerts from under-warning. Build the gateway
    after the thresholds are calibrated, and keep a human approval step in
    front of it.
    """
    if not dry_run:
        raise HTTPException(
            501,
            "Live dispatch is not implemented. This system's thresholds have "
            "not been validated against Ahmedabad health outcomes, so "
            "automated public alerting is not appropriate yet. Keep a human "
            "approver in the loop.")
    return service.build_dispatch_preview(service.get_forecast(), min_htsi,
                                          channel)