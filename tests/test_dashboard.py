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