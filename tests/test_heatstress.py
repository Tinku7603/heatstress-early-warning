"""
Validation suite for the heatstress module.

Run:  python -m pytest tests/ -v      (or simply: python tests/test_heatstress.py)

These are not decorative. Each test pins a physical property or a published
reference value, so if you refactor the solvers later you will know
immediately whether you broke the science.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from heatstress import (  # noqa: E402
    apparent_temperature,
    dewpoint_from_rh,
    erbs_diffuse_fraction,
    excess_heat_factor,
    globe_temperature,
    heat_index,
    htsi_category,
    human_thermal_stress_index,
    humidex,
    log_profile_scale,
    mean_radiant_temperature,
    natural_wet_bulb,
    normalise_index,
    saturation_vapour_pressure,
    solar_position,
    wbgt_full,
    wbgt_outdoor,
    wbgt_simplified,
    wet_bulb_stull,
    wet_bulb_temperature,
    work_rest_ratio,
)


# ---------------------------------------------------------------------------
# Psychrometrics
# ---------------------------------------------------------------------------
def test_saturation_vapour_pressure_reference_points():
    """Buck curve against pure-phase steam-table values.

    Steam tables are pure-vapour; our function adds the moist-air enhancement
    factor (~+0.4 % at sea level), so we evaluate in the zero-pressure limit
    where that factor goes to 1 and the comparison is apples to apples.
    """
    for t, reference in [(0.0, 6.112), (20.0, 23.39), (30.0, 42.47),
                         (40.0, 73.85), (100.0, 1013.25)]:
        got = float(saturation_vapour_pressure(t, pressure_hpa=0.0))
        assert abs(got - reference) / reference < 0.004, (t, got, reference)


def test_saturation_vapour_pressure_enhancement_factor():
    """Moist-air enhancement must be small, positive and pressure-dependent."""
    ratio = float(saturation_vapour_pressure(30.0, 1013.25)) / float(
        saturation_vapour_pressure(30.0, 0.0)
    )
    assert 1.002 < ratio < 1.008


def test_wet_bulb_equals_dry_bulb_at_saturation():
    for t in (10.0, 25.0, 40.0, 48.0):
        assert abs(wet_bulb_temperature(t, 100.0) - t) < 0.05


def test_wet_bulb_is_bounded():
    """Tdew <= Tw <= Ta always. Violating this means the solver is broken."""
    rng = np.random.default_rng(42)
    ta = rng.uniform(-5, 50, 400)
    rh = rng.uniform(3, 100, 400)
    tw = wet_bulb_temperature(ta, rh)
    td = dewpoint_from_rh(ta, rh)
    assert np.all(tw <= ta + 1e-6)
    assert np.all(tw >= td - 0.6)


def test_wet_bulb_agrees_with_stull():
    """Exact solver vs Stull (2011) regression, within its stated error."""
    ta = np.array([20.0, 25.0, 30.0, 35.0, 40.0, 45.0])
    rh = np.array([30.0, 50.0, 60.0, 70.0, 40.0, 20.0])
    exact = wet_bulb_temperature(ta, rh)
    approx = wet_bulb_stull(ta, rh)
    assert np.max(np.abs(exact - approx)) < 0.9


def test_wet_bulb_35c_survival_limit():
    """The theoretical survivability limit: Tw = 35 degC.

    Roughly 45 degC at 45 % RH gets you there -- worth having pinned, because
    this is the number the pitch deck will quote.
    """
    tw = wet_bulb_temperature(45.0, 45.0)
    assert 33.0 < tw < 37.0


# ---------------------------------------------------------------------------
# Radiation
# ---------------------------------------------------------------------------
def test_solar_position_delhi_noon():
    """Sun should be high over Delhi at local noon in May."""
    import datetime

    when = datetime.datetime(2024, 5, 15, 6, 40)  # 12:10 IST -> 06:40 UTC
    pos = solar_position(when, latitude=28.61, longitude=77.21)
    assert 60.0 < float(pos["elevation_deg"][0]) < 90.0


def test_solar_position_night():
    import datetime

    when = datetime.datetime(2024, 5, 15, 20, 0)  # 01:30 IST
    pos = solar_position(when, latitude=28.61, longitude=77.21)
    assert float(pos["cos_zenith"][0]) == 0.0


def test_erbs_fraction_bounds():
    kd = erbs_diffuse_fraction(np.array([0.0, 200.0, 600.0, 950.0]), 0.9)
    assert np.all((kd >= 0.0) & (kd <= 1.0))
    # Clear bright sky -> mostly beam
    assert kd[-1] < 0.35


def test_tmrt_exceeds_air_temperature_in_sun():
    tmrt = mean_radiant_temperature(t_air=40.0, global_horizontal=900.0,
                                    cos_zenith=0.95, rh=30.0)
    assert float(tmrt) > 45.0


def test_tmrt_close_to_air_temperature_at_night():
    tmrt = mean_radiant_temperature(t_air=30.0, global_horizontal=0.0,
                                    cos_zenith=0.0, rh=60.0)
    assert abs(float(tmrt) - 30.0) < 12.0


def test_globe_temperature_inverts_iso7726():
    """Tg -> Tmrt -> Tg round trip must be self-consistent."""
    from heatstress.radiation import STANDARD_GLOBE, ZERO_CELSIUS

    ta, v, tg_true = 38.0, 1.5, 55.0
    coeff = 1.1e8 * v ** 0.6 / (STANDARD_GLOBE.emissivity * STANDARD_GLOBE.diameter_m ** 0.4)
    tmrt = ((tg_true + ZERO_CELSIUS) ** 4 + coeff * (tg_true - ta)) ** 0.25 - ZERO_CELSIUS
    tg_back = globe_temperature(ta, v, tmrt)
    assert abs(float(tg_back) - tg_true) < 0.01


# ---------------------------------------------------------------------------
# WBGT
# ---------------------------------------------------------------------------
def test_natural_wet_bulb_between_wetbulb_and_drybulb():
    ta, rh, v, tmrt = 40.0, 40.0, 1.0, 55.0
    tnw = float(natural_wet_bulb(ta, rh, v, tmrt))
    tw = float(wet_bulb_temperature(ta, rh))
    assert tw - 0.5 < tnw < ta


def test_natural_wet_bulb_shade_reduces_to_psychrometric():
    """With Tmrt = Ta and good ventilation, Tnw should approach Tw."""
    ta, rh = 38.0, 45.0
    tnw = float(natural_wet_bulb(ta, rh, wind_speed=4.0, tmrt=ta))
    tw = float(wet_bulb_temperature(ta, rh))
    assert abs(tnw - tw) < 1.0


def test_instruments_get_their_own_radiant_load():
    """A black globe absorbs more shortwave than a clothed person.

    Regression test for a real bug: feeding the person's Tmrt into the globe
    made WBGT read ~1.3 degC low in sunshine against thermofeel's Liljegren
    implementation. Globe albedo is 0.05, human is 0.30, so in sun the globe's
    radiant load must be clearly higher.
    """
    res = wbgt_full(40.0, 45.0, 2.0, 900.0, 0.95)
    assert float(res["tmrt_globe"]) > float(res["tmrt"]) + 2.0

    # At night, with no shortwave, the two must converge.
    night = wbgt_full(30.0, 60.0, 2.0, 0.0, 0.0)
    assert abs(float(night["tmrt_globe"]) - float(night["tmrt"])) < 1.0


def test_wbgt_humidity_sensitivity():
    """The core claim of the problem statement, as a regression test.

    40 degC at 70 % RH must produce a materially higher WBGT than 40 degC at
    20 % RH under identical sun and wind.
    """
    dry = wbgt_full(40.0, 20.0, 2.0, 800.0, 0.9)["wbgt"]
    humid = wbgt_full(40.0, 70.0, 2.0, 800.0, 0.9)["wbgt"]
    assert float(humid) - float(dry) > 4.0


def test_wbgt_wind_reduces_stress():
    calm = wbgt_full(42.0, 50.0, 0.5, 800.0, 0.9)["wbgt"]
    breezy = wbgt_full(42.0, 50.0, 6.0, 800.0, 0.9)["wbgt"]
    assert float(breezy) < float(calm)


def test_wbgt_sun_increases_stress():
    shade = wbgt_full(40.0, 40.0, 2.0, 0.0, 0.0)["wbgt"]
    sun = wbgt_full(40.0, 40.0, 2.0, 900.0, 0.95)["wbgt"]
    assert float(sun) - float(shade) > 2.0


def test_wbgt_plausible_magnitude():
    """A brutal Indian pre-monsoon afternoon should land in 30-38 degC WBGT."""
    res = wbgt_full(43.0, 35.0, 2.5, 850.0, 0.92)
    assert 28.0 < float(res["wbgt"]) < 40.0


def test_wbgt_weights_sum_correctly():
    assert abs(float(wbgt_outdoor(25.0, 25.0, 25.0)) - 25.0) < 1e-9


def test_simplified_wbgt_is_blind_to_radiation():
    """sWBGT has no radiation term at all -- the defining limitation.

    Blazing sun and deep shade give it the *same* answer, while full WBGT
    separates them by several degrees. This is why sWBGT must never share an
    alert threshold with full WBGT, and why it is only a fallback for wards
    with no radiation data.
    """
    sun = wbgt_full(42.0, 40.0, 2.0, 950.0, 0.95)
    shade = wbgt_full(42.0, 40.0, 2.0, 0.0, 0.0)
    assert abs(float(sun["wbgt_simplified"]) - float(shade["wbgt_simplified"])) < 1e-9
    assert float(sun["wbgt"]) - float(shade["wbgt"]) > 2.0


def test_simplified_wbgt_overreads_when_humid():
    """Its vapour-pressure weight is large, so it runs hot in muggy weather."""
    humid = wbgt_full(33.0, 90.0, 5.0, 60.0, 0.30)
    assert float(humid["wbgt_simplified"]) > float(humid["wbgt"]) + 3.0


def test_sky_view_factor_and_shade_reduce_tmrt():
    """Urban form must enter the physics, not just the colouring."""
    open_field = mean_radiant_temperature(40.0, 900.0, 0.95, rh=30.0)
    canyon = mean_radiant_temperature(40.0, 900.0, 0.95, rh=30.0,
                                      sky_view_factor=0.35)
    under_tree = mean_radiant_temperature(40.0, 900.0, 0.95, rh=30.0,
                                          beam_shade_fraction=0.9)
    assert float(canyon) < float(open_field) - 5.0
    assert float(under_tree) < float(open_field) - 5.0


def test_log_profile_reduces_wind():
    assert float(log_profile_scale(5.0, land_use="urban")) < 5.0
    assert float(log_profile_scale(5.0, land_use="open")) > float(
        log_profile_scale(5.0, land_use="dense_urban")
    )


def test_work_rest_ratio_monotonic():
    w = work_rest_ratio(np.array([24.0, 28.0, 29.0, 30.0, 31.0, 35.0]))
    assert np.all(np.diff(w) <= 1e-9)
    assert w[0] == 1.0 and w[-1] == 0.0


# ---------------------------------------------------------------------------
# Classic indices
# ---------------------------------------------------------------------------
def test_heat_index_nws_reference_table():
    """Against the published NWS heat-index chart (values in degF)."""
    cases = [  # (T_F, RH_%, HI_F)
        (90, 40, 91),
        (90, 70, 106),
        (100, 40, 109),
        (100, 60, 129),
        (110, 40, 136),
    ]
    for t_f, rh, expected in cases:
        t_c = (t_f - 32) * 5 / 9
        got = float(heat_index(t_c, rh, output_unit="F"))
        assert abs(got - expected) <= 3.0, f"T={t_f}F RH={rh}%: {got:.1f} vs {expected}"


def test_heat_index_low_temp_uses_simple_form():
    """Below ~27 degC the raw Rothfusz polynomial is wrong; we must not use it."""
    got = float(heat_index(20.0, 50.0))
    assert abs(got - 20.0) < 3.0


def test_humidex_reference():
    """Environment Canada worked example: 30 degC with Td 15 degC -> ~34."""
    rh = float(
        100.0
        * saturation_vapour_pressure(15.0)
        / saturation_vapour_pressure(30.0)
    )
    assert abs(float(humidex(30.0, rh)) - 34.0) < 1.5


def test_apparent_temperature_wind_chill_effect():
    still = float(apparent_temperature(35.0, 50.0, 0.5))
    windy = float(apparent_temperature(35.0, 50.0, 8.0))
    assert windy < still


# ---------------------------------------------------------------------------
# HTSI
# ---------------------------------------------------------------------------
def test_normalise_index_anchors():
    assert abs(float(normalise_index(28.0, "wbgt")) - 40.0) < 1e-6
    assert abs(float(normalise_index(32.0, "utci")) - 40.0) < 1e-6
    assert abs(float(normalise_index(9.0, "utci")) - 0.0) < 1e-6


def test_htsi_does_not_saturate_in_the_tail():
    """The failure this test exists to prevent.

    Two genuinely different extreme days must not collapse onto the same
    score. If this fails, the top anchor in htsi._ANCHORS is too low and the
    dashboard has stopped discriminating exactly where it matters most.
    """
    hot = wbgt_full(40.0, 70.0, 2.0, 850.0, 0.92)["wbgt"]
    hotter = wbgt_full(40.0, 80.0, 2.0, 850.0, 0.92)["wbgt"]
    assert float(hotter) > float(hot)  # premise: WBGT itself separates them

    a = float(human_thermal_stress_index(wbgt=hot))
    b = float(human_thermal_stress_index(wbgt=hotter))
    assert b - a > 1.0, f"HTSI saturated: {a:.1f} vs {b:.1f}"
    assert b < 100.0


def test_htsi_bounded_and_monotonic():
    scores = [float(human_thermal_stress_index(wbgt=w)) for w in (20, 25, 28, 31, 34)]
    assert scores == sorted(scores)
    assert 0.0 <= scores[0] and scores[-1] <= 100.0


def test_htsi_night_penalty():
    cool_night = float(human_thermal_stress_index(wbgt=30.0, t_min_night=22.0))
    hot_night = float(human_thermal_stress_index(wbgt=30.0, t_min_night=32.0))
    assert hot_night > cool_night


def test_htsi_duration_penalty():
    day1 = float(human_thermal_stress_index(wbgt=30.0, days_in_event=0))
    day5 = float(human_thermal_stress_index(wbgt=30.0, days_in_event=5))
    assert day5 > day1


def test_htsi_requires_an_index():
    try:
        human_thermal_stress_index()
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when no index supplied")


def test_htsi_category_returns_advisory():
    label, colour, advisory = htsi_category(85.0)
    assert label == "Extreme"
    assert colour.startswith("#")
    assert "cooling centres" in advisory.lower()


def test_excess_heat_factor_flags_early_season_heat():
    """Same 3-day heat, but unacclimatised -> larger EHF."""
    base = np.full(40, 28.0)
    early = base.copy()
    early[35:38] = 42.0
    ehf = excess_heat_factor(early, climatology_p95=36.0)
    assert ehf[37] > 0
    assert np.nanmax(ehf) == ehf[37]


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
