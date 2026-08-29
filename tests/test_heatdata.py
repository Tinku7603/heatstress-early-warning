"""
Validation suite for Module 2 (heatdata).

Run:  python tests/test_heatdata.py

Every test here runs OFFLINE via SyntheticProvider. That is deliberate: a test
suite that needs the network is a test suite that fails on demo day.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from heatdata import (  # noqa: E402
    AHMEDABAD,
    SyntheticProvider,
    amc_alert_level,
    compare_with_amc_thresholds,
    daily_summary,
    forecast_city,
    load_wards,
    vulnerability_score,
)
from heatdata.providers import _parse_openmeteo  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def test_wards_load():
    wards = load_wards()
    assert len(wards) >= 10
    for w in wards:
        assert 22.8 < w.latitude < 23.3, f"{w.name} latitude off Ahmedabad"
        assert 72.3 < w.longitude < 72.8, f"{w.name} longitude off Ahmedabad"
        assert 0.0 < w.sky_view_factor <= 1.0
        assert w.land_use in ("open", "suburban", "urban", "dense_urban")


def test_placeholder_wards_are_flagged():
    """Unlabelled placeholder data is the fastest way to lose a judge's trust."""
    wards = load_wards()
    assert all(w.is_placeholder for w in wards), (
        "wards_ahmedabad.csv still ships placeholders -- they must stay flagged "
        "until replaced with real AMC shapefile centroids")


def test_vulnerability_is_flat_while_demographics_are_empty():
    """No fake variation: with no Census data loaded, every ward scores 0.5."""
    for w in load_wards():
        assert vulnerability_score(w) == 0.5


def test_amc_alert_levels():
    assert amc_alert_level(38.0) == "None"
    assert "Yellow" in amc_alert_level(42.0)
    assert "Orange" in amc_alert_level(44.0)
    assert "Red" in amc_alert_level(46.0)


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------
def test_synthetic_provider_contract():
    data = SyntheticProvider(preset="dry").fetch([23.0, 23.1], [72.5, 72.6],
                                                 forecast_days=3)
    n_sites, n_hours = 2, 72
    for key in ("t_air", "rh", "wind_10m", "ghi", "diffuse", "cloud", "pressure"):
        assert data[key].shape == (n_sites, n_hours), f"{key} has wrong shape"
        assert np.all(np.isfinite(data[key])), f"{key} contains non-finite values"
    assert data["time"].size == n_hours
    assert "NOT REAL DATA" in data["source"]


def test_synthetic_night_has_no_sun():
    data = SyntheticProvider().fetch([23.0], [72.5], forecast_days=2)
    hour_utc = ((data["time"] - data["time"].astype("datetime64[D]").astype(
        "datetime64[s]")) / np.timedelta64(1, "h")).astype(float)
    local = (hour_utc + 5.5) % 24
    night = (local < 5) | (local > 20)
    assert np.all(data["ghi"][0][night] < 1.0)


def test_presets_differ_in_the_right_direction():
    dry = SyntheticProvider(preset="dry").fetch([23.0], [72.5], forecast_days=3)
    humid = SyntheticProvider(preset="humid").fetch([23.0], [72.5], forecast_days=3)
    assert dry["t_air"].max() > humid["t_air"].max()   # dry spell is hotter
    assert humid["rh"].mean() > dry["rh"].mean() + 15  # but far muggier


def test_synthetic_invents_no_spatial_variation():
    """Sites at different coordinates must get identical weather.

    Regression test for a bug that appeared twice: first as a per-site
    temperature offset, then as per-site RH/wind noise. Both fabricated
    ward-to-ward differences that the resolution audit then happily reported as
    real. A synthetic 11 km forecast must be as spatially flat as a real one.
    """
    data = SyntheticProvider(preset="dry").fetch(
        [23.0, 23.1, 22.9], [72.5, 72.6, 72.4], forecast_days=2)
    for key in ("t_air", "rh", "wind_10m", "ghi", "cloud"):
        assert np.allclose(data[key][0], data[key][1]), (
            f"{key} differs between sites -- synthetic variation is being "
            f"fabricated")


def test_resolution_audit_attributes_spread_honestly():
    """Offline, every ward shares one grid cell, so all spread must be ours."""
    from heatdata import resolution_audit
    audit = resolution_audit(offline=True, preset="dry", forecast_days=2,
                             verbose=False)
    assert audit["n_grid_cells"] == 1
        # One grid cell means identical weather, and the isolation run flattens
    # urban form -- but ward centroids still differ, and Ahmedabad spans ~30 km,
    # so solar geometry alone leaves a small residual. Collapsing every ward
    # onto one coordinate drives this to 1e-14, confirming geometry is the
    # only remaining source. It must stay far below the downscaling signal.
    assert audit["spread_from_forecast"] < 0.5, (
        "forecast-only spread should be residual solar geometry, not signal")
    assert audit["spread_from_forecast"] < 0.1 * audit["spread_total"], (
        "ward differentiation must come from downscaling, not the grid")
    assert audit["spread_total"] > 0


def test_lst_csv_round_trip():
    """write_lst_csv -> load_lst_csv must preserve offsets and centre on zero."""
    import os
    import tempfile

    from heatdata.lst import load_lst_csv, write_lst_csv

    fake = {"landsat": {"A": 44.0, "B": 40.0, "C": 42.0}}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "lst_test.csv")
        _, city_mean, preferred = write_lst_csv(fake, path)
        assert preferred == "landsat"
        assert abs(city_mean - 42.0) < 1e-9

        loaded = load_lst_csv(path)
        assert set(loaded) == {"A", "B", "C"}
        assert abs(loaded["A"] - 2.0) < 1e-6
        assert abs(loaded["B"] + 2.0) < 1e-6
        # Offsets are anomalies, so they must sum to zero.
        assert abs(sum(loaded.values())) < 1e-6


def test_load_lst_csv_missing_file_is_harmless():
    """No LST file yet is the normal state, not an error."""
    from heatdata.lst import load_lst_csv
    assert load_lst_csv("/nonexistent/path/lst.csv") == {}


def test_downscaling_is_material():
    """The downscaling must be able to move a ward across an alert band.

    History worth keeping: this test used to assert the OPPOSITE. With the
    heat island entering only as upwelling longwave, a 7 degC surface anomaly
    moved WBGT by 0.32 degC and HTSI by half a point -- decorative. Adding the
    air-temperature pathway (LST_TO_AIR_*) is what made ward-level resolution
    real rather than cosmetic.
    """
    from heatdata import resolution_audit
    audit = resolution_audit(offline=True, preset="dry", forecast_days=2,
                             verbose=False)
    assert audit["downscaling_is_material"] is True
    assert audit["spread_from_downscaling"] > 1.0


def test_air_pathway_dominates_the_radiation_pathway():
    """Quantifies why the fix was needed, and guards against it regressing."""
    from heatdata import forecast_city
    with_air = forecast_city(offline=True, preset="dry", forecast_days=2,
                             verbose=False)
    radiation_only = forecast_city(offline=True, preset="dry", forecast_days=2,
                                   apply_air_heat_island=False, verbose=False)
    spread_air = float(np.mean(np.std(with_air["htsi"], axis=0)))
    spread_rad = float(np.mean(np.std(radiation_only["htsi"], axis=0)))
    assert spread_air > 3 * spread_rad, (
        f"air pathway {spread_air:.2f} vs radiation {spread_rad:.2f} -- the "
        f"air pathway should dominate by a wide margin")


def test_heat_island_conserves_vapour_pressure():
    """A hotter ward must not silently become a wetter one.

    Adding degrees to air temperature while holding RH fixed would raise the
    absolute moisture too, double-counting the heat island in every humidity
    driven index. RH is recomputed instead.
    """
    from heatdata import forecast_city
    r = forecast_city(offline=True, preset="humid", forecast_days=2,
                      verbose=False)
    from heatstress import saturation_vapour_pressure
    e = saturation_vapour_pressure(r["t_air"], 1008.0) * r["rh"] / 100.0
    # Vapour pressure should vary far less between wards than RH does.
    assert np.mean(np.std(e, axis=0)) < np.mean(np.std(r["rh"], axis=0))


def test_openmeteo_parser_handles_single_and_multi_site():
    """Open-Meteo returns an object for one site and a list for many."""
    block = {
        "latitude": 23.0, "longitude": 72.5,
        "hourly": {
            "time": ["2024-05-15T00:00", "2024-05-15T01:00"],
            "temperature_2m": [30.0, 29.0],
            "relative_humidity_2m": [60.0, 62.0],
            "wind_speed_10m": [2.0, 2.5],
            "shortwave_radiation": [0.0, 0.0],
            "diffuse_radiation": [0.0, 0.0],
            "cloud_cover": [10.0, 20.0],
            "surface_pressure": [1008.0, 1008.0],
        },
    }
    one = _parse_openmeteo(block, [23.0], [72.5])
    assert one["t_air"].shape == (1, 2)
    many = _parse_openmeteo([block, block], [23.0, 23.1], [72.5, 72.6])
    assert many["t_air"].shape == (2, 2)
    assert np.isclose(many["cloud"][0, 1], 0.20)  # percent -> fraction


def test_openmeteo_parser_gap_fills():
    """A single missing hour must not poison a ward's whole series."""
    block = {
        "latitude": 23.0, "longitude": 72.5,
        "hourly": {
            "time": ["2024-05-15T00:00", "2024-05-15T01:00", "2024-05-15T02:00"],
            "temperature_2m": [30.0, None, 32.0],
            "relative_humidity_2m": [60.0, 61.0, 62.0],
            "wind_speed_10m": [2.0, 2.0, 2.0],
            "shortwave_radiation": [0.0, 0.0, 0.0],
            "diffuse_radiation": [0.0, 0.0, 0.0],
            "cloud_cover": [0.0, 0.0, 0.0],
            "surface_pressure": [1008.0, 1008.0, 1008.0],
        },
    }
    out = _parse_openmeteo(block, [23.0], [72.5])
    assert np.all(np.isfinite(out["t_air"]))
    assert np.isclose(out["t_air"][0, 1], 31.0)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def test_pipeline_runs_offline():
    r = forecast_city(offline=True, forecast_days=3, verbose=False)
    n_wards = len(r["wards"])
    assert r["wbgt"].shape == (n_wards, 72)
    for key in ("wbgt", "htsi", "heat_index", "t_air"):
        assert np.all(np.isfinite(r[key])), f"{key} has non-finite values"
    assert np.all((r["htsi"] >= 0) & (r["htsi"] <= 100))
    assert "NOT REAL DATA" in r["source"]


def test_pipeline_never_silently_uses_placeholders():
    r = forecast_city(offline=True, forecast_days=2, verbose=False)
    assert r["has_placeholder_wards"] is True


def test_daily_summary_sorted_worst_first():
    r = forecast_city(offline=True, forecast_days=3, verbose=False)
    for day in daily_summary(r):
        scores = [w["peak_htsi"] for w in day["wards"]]
        assert scores == sorted(scores, reverse=True)
        assert 0 <= day["wards"][0]["peak_hour_local"] < 24


def test_peak_stress_lands_in_the_afternoon():
    """Sanity: WBGT must peak with the sun, not at 03:00."""
    r = forecast_city(offline=True, forecast_days=3, preset="dry", verbose=False)
    for day in daily_summary(r):
        for w in day["wards"]:
            assert 10 <= w["peak_hour_local"] <= 18, (
                f"{w['ward']} peaks at {w['peak_hour_local']}h")


def test_urban_heat_island_offset_has_an_effect():
    """A ward with a higher LST offset must not come out cooler."""
    r = forecast_city(offline=True, forecast_days=2, verbose=False)
    names = [w.name for w in r["wards"]]
    offsets = np.array([w.lst_offset_c for w in r["wards"]])
    hottest_cfg = names[int(np.argmax(offsets))]
    coolest_cfg = names[int(np.argmin(offsets))]
    hi = r["wbgt"][names.index(hottest_cfg)].mean()
    lo = r["wbgt"][names.index(coolest_cfg)].mean()
    assert hi > lo, f"{hottest_cfg} ({hi:.2f}) should exceed {coolest_cfg} ({lo:.2f})"


def test_humid_spell_beats_dry_spell_on_stress_despite_being_cooler():
    """The central claim of the whole project, as a regression test.

    A humid pre-monsoon spell that never reaches AMC's 41 degC trigger must
    still produce higher WBGT and higher HTSI than a hotter, drier spell that
    does trigger it. If this ever fails, the project's premise is broken.
    """
    dry = forecast_city(offline=True, forecast_days=4, preset="dry", verbose=False)
    humid = forecast_city(offline=True, forecast_days=4, preset="humid",
                          verbose=False)

    assert humid["t_air"].max() < dry["t_air"].max(), "humid spell must be cooler"
    assert humid["wbgt"].max() > dry["wbgt"].max(), "but must carry more heat load"
    assert humid["htsi"].mean() > dry["htsi"].mean()


def test_gap_analysis_finds_the_missed_days():
    humid = forecast_city(offline=True, forecast_days=4, preset="humid",
                          verbose=False)
    rows = compare_with_amc_thresholds(humid)
    missed = [r for r in rows if r["disagreement"].startswith("HTSI")]
    assert missed, "humid spell should expose ward-days the dry-bulb rule misses"
    for r in missed:
        assert r["t_max"] < 41.0 or r["amc_alert"] == "None"


def test_dry_spell_broadly_agrees_with_amc():
    """Honesty check: on hot dry days the existing rule is not wrong.

    If HTSI disagreed with AMC everywhere, that would signal a miscalibration,
    not an insight. The claim is specifically about humid days.
    """
    dry = forecast_city(offline=True, forecast_days=4, preset="dry", verbose=False)
    rows = compare_with_amc_thresholds(dry)
    n_ward_days = len(dry["wards"]) * dry["days"].size
    assert len(rows) < 0.25 * n_ward_days


def test_local_hours_are_half_past_for_ist():
    """IST is UTC+5:30, so local clock hours are never integers.

    Any code that filters or formats hours must cope with 0.5, 1.5, 2.5 ...
    An `h % 2` test is truthy for all of them and silently drops every row --
    which is exactly what happened to the hourly detail table.
    """
    r = forecast_city(offline=True, forecast_days=2, verbose=False)
    hours = np.unique(r["hour_local"])
    assert np.allclose(hours % 1.0, 0.5), "expected half-past local hours for IST"
    every_other = [h for h in hours if int(h) % 2 == 0]
    assert len(every_other) == 12


def test_night_minimum_feeds_the_htsi_night_term():
    r = forecast_city(offline=True, forecast_days=3, verbose=False)
    assert np.all(r["t_min_night"] <= r["t_air"].max())
    assert np.all(r["t_min_night"] > 15.0)


# ---------------------------------------------------------------------------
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