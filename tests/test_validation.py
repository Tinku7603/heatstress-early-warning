"""
Validation suite for Module 5 (historical replay).

Run:  python tests/test_validation.py

These tests use CONSTRUCTED seasons with a known answer, not network fetches.
That is the point: a lead-time calculation must be verified against a case
where you already know the right answer, otherwise you are just admiring
whatever number it produces.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from heatdata.city import amc_alert_level  # noqa: E402
from heatdata.validation import (  # noqa: E402
    attach_mortality,
    correlate_with_mortality,
    lead_time_analysis,
    seasonal_gap_analysis,
)
from heatstress import htsi_category  # noqa: E402


def make_season(tmax, htsi, year=2010, start="2010-05-01"):
    """Build a season with a known answer."""
    n = len(tmax)
    tmax = np.asarray(tmax, dtype=float)
    htsi = np.asarray(htsi, dtype=float)
    dates = np.arange(np.datetime64(start), np.datetime64(start) + n)
    return {
        "year": year, "city": "Test", "dates": dates,
        "t_max": tmax, "t_mean": tmax - 5.0,
        "t_min_night": np.full(n, 28.0),
        "peak_wbgt": np.full(n, 33.0),
        "peak_htsi": htsi,
        "peak_hour_local": np.full(n, 15.0),
        "band": [htsi_category(v)[0] for v in htsi],
        "amc_alert": [amc_alert_level(v) for v in tmax],
        "excess_heat_factor": np.full(n, np.nan),
        "streak": np.zeros(n), "climatology_p95": 33.0,
        "source": "constructed", "mortality": None,
    }


# ---------------------------------------------------------------------------
def test_lead_time_counts_the_run_before_the_episode():
    """Four Danger days before AMC fires must read as a four-day lead."""
    tmax = np.full(30, 36.0)
    htsi = np.full(30, 45.0)
    htsi[10:14] = 65.0            # HTSI at Danger from day 10
    tmax[14:19] = 43.0            # AMC only fires on day 14
    htsi[14:19] = 85.0
    out = lead_time_analysis(make_season(tmax, htsi))
    assert out["n_episodes"] == 1
    assert out["episodes"][0]["lead_days"] == 4
    assert out["mean_lead_days"] == 4.0
    assert out["n_episodes_htsi_late"] == 0


def test_lead_time_reports_lateness_rather_than_hiding_it():
    """If HTSI is not warning when AMC fires, that must surface as LATE.

    Silently reporting a zero-day lead would make a mis-tuned index look
    merely unimpressive instead of wrong.
    """
    tmax = np.full(20, 36.0)
    htsi = np.full(20, 30.0)      # never reaches Danger
    tmax[10:14] = 44.0            # AMC fires anyway
    out = lead_time_analysis(make_season(tmax, htsi))
    assert out["n_episodes"] == 1
    assert out["episodes"][0]["lead_days"] == -1
    assert out["n_episodes_htsi_late"] == 1
    assert out["mean_lead_days"] is None


def test_lead_time_handles_a_season_with_no_amc_episode():
    out = lead_time_analysis(make_season(np.full(15, 34.0), np.full(15, 40.0)))
    assert out["n_episodes"] == 0
    assert out["mean_lead_days"] is None


def test_lead_time_is_capped_by_max_lookback():
    """A long calm-but-elevated run must not report an absurd lead."""
    tmax = np.full(40, 36.0)
    htsi = np.full(40, 70.0)      # Danger for the whole season
    tmax[35:38] = 43.0
    out = lead_time_analysis(make_season(tmax, htsi), max_lookback=5)
    assert out["episodes"][0]["lead_days"] == 5


def test_gap_finds_humid_days_the_dry_bulb_rule_misses():
    tmax = np.full(30, 36.0)
    htsi = np.full(30, 40.0)
    tmax[20:24] = 39.0            # below AMC's 41 degC trigger
    htsi[20:24] = 78.0            # but physiologically dangerous
    g = seasonal_gap_analysis(make_season(tmax, htsi))
    assert g["htsi_hot_amc_silent"] == 4
    assert g["amc_hot_htsi_calm"] == 0
    assert g["both_agree"] == 26
    for row in g["missed_days"]:
        assert row["t_max"] < 41.0
        assert row["amc_alert"] == "None"


def test_gap_also_reports_over_warning_by_the_old_rule():
    """The comparison must cut both ways or it is advocacy, not analysis."""
    tmax = np.full(20, 36.0)
    htsi = np.full(20, 30.0)
    tmax[5:9] = 42.0              # hot but dry -> AMC fires, HTSI calm
    g = seasonal_gap_analysis(make_season(tmax, htsi))
    assert g["amc_hot_htsi_calm"] == 4
    assert g["htsi_hot_amc_silent"] == 0


def test_gap_counts_partition_the_season():
    tmax = np.array([36.0, 42.0, 39.0, 44.0, 35.0])
    htsi = np.array([40.0, 30.0, 78.0, 85.0, 20.0])
    g = seasonal_gap_analysis(make_season(tmax, htsi))
    assert (g["htsi_hot_amc_silent"] + g["amc_hot_htsi_calm"]
            + g["both_agree"] == g["n_days"])


# ---------------------------------------------------------------------------
def test_mortality_correlation_refuses_to_invent_data():
    """The function must fail loudly rather than fabricate a series."""
    season = make_season(np.full(10, 40.0), np.full(10, 70.0))
    try:
        correlate_with_mortality(season)
    except ValueError as exc:
        assert "will not invent" in str(exc)
    else:
        raise AssertionError("expected ValueError when no mortality attached")


def test_attach_mortality_rejects_non_overlapping_dates():
    season = make_season(np.full(10, 40.0), np.full(10, 70.0))
    try:
        attach_mortality(season, ["1999-01-01", "1999-01-02"], [10, 12])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for dates outside the season")


def test_mortality_correlation_reports_both_predictors():
    """HTSI must be compared against plain T-max, not evaluated alone.

    If dry-bulb temperature predicts deaths just as well, the whole premise of
    the project is in question -- so the comparison is built in rather than
    left to the reader.
    """
    n = 20
    tmax = np.linspace(36, 45, n)
    htsi = np.linspace(40, 95, n)
    season = make_season(tmax, htsi)
    deaths = 20 + 2.0 * (htsi - 40)
    attach_mortality(season, [str(d) for d in season["dates"]], deaths)

    out = correlate_with_mortality(season, lags=(0, 1))
    assert out["by_lag"][0]["htsi_r"] is not None
    assert out["by_lag"][0]["t_max_r"] is not None
    assert out["verdict"] is not None
    # Here mortality was constructed from HTSI, so HTSI must win.
    assert abs(out["best_lag"]["htsi_r"]) >= abs(out["best_lag"]["t_max_r"])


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