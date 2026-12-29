"""
Validation suite for Module 4 (dashboard).

Run:  python tests/test_dashboard.py

Tests the SERVICE layer, which has no FastAPI dependency. That is the point of
the split: the data contract the browser relies on is verified even where the
web framework is not installed, and it stays verified if the framework is ever
swapped out.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dashboard import service  # noqa: E402


def _result():
    return service.get_forecast(offline=True, preset="humid", force=True)


def test_clean_converts_nan_to_none():
    """JSON has no NaN literal. A masked hour must arrive as null.

    If NaN leaked through as the bare token `NaN`, JSON.parse would throw in
    the browser and the whole panel would silently fail to render.
    """
    out = service.clean(np.array([1.0, np.nan, 3.456, np.inf]))
    assert out == [1.0, None, 3.46, None]
    json.dumps(out)


def test_every_endpoint_payload_is_json_serialisable():
    """NumPy floats are not JSON-serialisable; this catches any that leak."""
    r = _result()
    payloads = {
        "wards": service.build_wards(r),
        "forecast": service.build_forecast(r),
        "alerts": service.build_alerts(r),
        "official": service.build_official_warnings(r),
        "gap": service.build_gap(r),
        "provenance": service.build_provenance(r),
        "dispatch": service.build_dispatch_preview(r),
        "ward_detail": service.build_ward_detail(r, r["wards"][0].name),
    }
    for name, payload in payloads.items():
        json.dumps(payload)  # raises TypeError on numpy scalars


def test_ward_detail_series_align():
    """Every hourly series must be the same length or the chart mis-plots."""
    r = _result()
    d = service.build_ward_detail(r, r["wards"][0].name)
    n = len(d["time"])
    for key in ("hour_local", "t_air", "rh", "wbgt", "utci", "heat_index",
                "htsi", "band", "work_fraction"):
        assert len(d[key]) == n, f"{key} has {len(d[key])} of {n} values"


def test_unknown_ward_raises_keyerror():
    r = _result()
    try:
        service.build_ward_detail(r, "Nowhere")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for an unknown ward")


def test_alerts_default_to_the_calibrated_threshold():
    """The default cut-off must be the measured 70, not a band name.

    Bands map onto published stress categories and are not ours to move; the
    alert cut-off is a separate operating point chosen from the season replay.
    Conflating them means you cannot tune one without distorting the other.
    """
    from heatstress import ALERT_THRESHOLD
    assert ALERT_THRESHOLD == 70.0
    out = service.build_alerts(_result())
    assert out["alert_threshold"] == 70.0
    for a in out["alerts"]:
        assert a["peak_htsi"] >= 70.0


def test_alerts_are_monotonic_in_the_threshold():
    """A stricter cut-off can never produce more alerts."""
    r = service.get_forecast(offline=True, preset="mild", force=True)
    counts = [service.build_alerts(r, min_htsi=t)["count"]
              for t in (30, 50, 70, 90)]
    assert counts == sorted(counts, reverse=True)
    # And the threshold must actually bite somewhere in that range.
    assert counts[0] > counts[-1]


def test_alerts_still_accept_the_legacy_band_filter():
    r = _result()
    order = service.BAND_ORDER
    for band in ("Caution", "Warning", "Danger", "Extreme"):
        out = service.build_alerts(r, min_band=band)
        floor = order.index(band)
        for a in out["alerts"]:
            assert order.index(a["band"]) >= floor


def test_alerts_reject_a_bad_band():
    try:
        service.build_alerts(_result(), min_band="Apocalyptic")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for an unknown band")


def test_provenance_publishes_its_caveats():
    """Caveats must ship through the same interface as the alerts.

    A dashboard that surfaces heat warnings while hiding that its geometry is
    placeholder and its heat island uses an empirical scaling is misleading,
    however good the physics underneath is.
    """
    p = service.build_provenance(_result())
    assert p["geometry"]["ward_coordinates_are_placeholders"] is True
    assert "empirical scaling" in p["heat_island"]["caveat"]
    assert p["heat_island"]["surface_to_air_ratio_day"] > 0
    joined = " ".join(p["not_yet_done"]).lower()
    assert "mortality" in joined, (
        "provenance must state that the Mortality Risk Index is not implemented")


def test_provenance_publishes_the_alert_calibration():
    """The threshold is a policy choice, so its evidence must be public.

    A dashboard that alerts at HTSI 70 without saying why 70 -- and what 60 and
    80 would have cost -- is asking to be trusted rather than checked.
    """
    p = service.build_provenance(_result())
    a = p["alerting"]
    assert a["htsi_alert_threshold"] == 70.0
    table = a["calibration_table"]
    assert len(table) >= 3
    thresholds = [row["threshold"] for row in table]
    assert 70 in thresholds
    # The trade-off must be visible: stricter -> less lead time, more misses.
    by_t = {row["threshold"]: row for row in table}
    assert by_t[60]["lead_days"] > by_t[80]["lead_days"]
    assert by_t[60]["real_heat_missed"] < by_t[80]["real_heat_missed"]
    assert "trade-off" in a["note"]


def test_dispatch_preview_sends_nothing_and_carries_action():
    """Messages must be actionable, not just a number."""
    out = service.build_dispatch_preview(_result())
    assert out["dry_run"] is True
    for m in out["messages"]:
        assert "HEAT ALERT" in m["text"]
        assert "Safe outdoor work" in m["text"]
        assert len(m["text"]) > 80


def test_gap_counts_add_up():
    g = service.build_gap(_result())
    assert (g["htsi_alerts_amc_silent"] + g["amc_alerts_htsi_calm"]
            == g["total_disagreements"])


def test_forecast_labels_synthetic_data():
    """A synthetic run must never be mistakable for a real forecast."""
    f = service.build_forecast(_result())
    assert "NOT REAL DATA" in f["source"]


class _Ward:
    def __init__(self, name, zone="West"):
        self.name = name
        self.zone = zone


class _City:
    name = "TestCity"


def _mini_result(peak_htsi, t_max, name="TestWard"):
    """One complete local day, so daily_summary keeps the row."""
    n = 24
    htsi = np.full((1, n), np.nan if peak_htsi is None else float(peak_htsi))
    tmax = np.nan if t_max is None else float(t_max)
    return {
        "city": _City(),
        "source": "test fixture",
        "wards": [_Ward(name)],
        "hour_local": np.arange(n, dtype=float),
        "day_index": np.zeros(n, dtype=int),
        "days": np.array(["2026-05-01"], dtype="datetime64[D]"),
        "htsi": htsi,
        "wbgt": np.full((1, n), 30.0),
        "utci": np.full((1, n), 35.0),
        "t_min_night": np.full((1, n), 28.0),
        "work_fraction": np.full((1, n), 0.5),
        "daily_max_t": np.array([[tmax]]),
    }


def test_official_warning_when_model_is_calm_and_amc_warns():
    """HTSI under 70, AMC temperature rule already warning."""
    result = _mini_result(65.0, 42.0)
    out = service.build_official_warnings(result)
    assert out["count"] == 1
    row = out["warnings"][0]
    assert row["label"] == "Official temperature warning"
    assert row["message"] == service.OFFICIAL_TEMPERATURE_WARNING_MESSAGE
    alerts = service.build_alerts(result)["alerts"]
    assert alerts == []
    assert "HEAT ALERT" not in row["message"]
    day = service.build_forecast(result)["days"][0]["wards"][0]
    assert day["official_temperature_warning"] is True
    assert day["data_status"] is None


def test_model_alert_is_not_an_official_temperature_warning():
    """HTSI at or above 70 stays on the model alert list only."""
    result = _mini_result(75.0, 42.0)
    out = service.build_official_warnings(result)
    assert out["count"] == 0
    assert out["warnings"] == []
    alerts = service.build_alerts(result)["alerts"]
    assert len(alerts) == 1
    assert alerts[0]["peak_htsi"] >= 70.0
    assert alerts[0]["ward"] == "TestWard"
    day = service.build_forecast(result)["days"][0]["wards"][0]
    assert day["official_temperature_warning"] is False
    assert day["data_status"] is None


def test_no_warning_when_both_rules_are_calm():
    """HTSI under 70 and AMC still 'None'."""
    result = _mini_result(65.0, 38.0)
    out = service.build_official_warnings(result)
    assert out["count"] == 0
    assert out["missing"] == []
    assert service.build_alerts(result)["alerts"] == []
    status = service.official_temperature_status(65.0, 38.0)
    assert status["state"] == "none"
    assert status["label"] != "Safe"
    assert status["official_temperature_warning"] is False


def test_missing_htsi_or_tmax_is_not_called_safe():
    """None or NaN must not crash, and must not look like a safe ward."""
    cases = (
        (None, 42.0),
        (float("nan"), 42.0),
        (65.0, None),
        (65.0, float("nan")),
        (None, None),
    )
    for peak, tmax in cases:
        status = service.official_temperature_status(peak, tmax)
        assert status["state"] == "missing"
        assert status["label"] == "data nahi hai"
        assert status["label"] != "Safe"
        assert status["official_temperature_warning"] is False
        assert status["message"] is None

    result = _mini_result(None, None)
    out = service.build_official_warnings(result)
    assert out["count"] == 0
    assert len(out["missing"]) == 1
    assert out["missing"][0]["label"] == "data nahi hai"
    assert out["missing"][0]["peak_htsi"] is None
    assert out["missing"][0]["t_max"] is None
    day = service.build_forecast(result)["days"][0]["wards"][0]
    assert day["data_status"] == "data nahi hai"
    assert day["official_temperature_warning"] is False
    assert service.build_alerts(result)["alerts"] == []


def test_days_are_sorted_worst_ward_first():
    f = service.build_forecast(_result())
    for day in f["days"]:
        scores = [w["peak_htsi"] for w in day["wards"]]
        assert scores == sorted(scores, reverse=True)


if __name__ == "__main__":
    failures = 0
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  FAIL  {name}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)