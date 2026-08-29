#!/usr/bin/env python3
"""
validate_against_reference.py
=============================

Cross-checks this module against *independent* implementations, so you are not
just trusting your own arithmetic.

    python validate_against_reference.py

What can and cannot be validated
--------------------------------
`pythermalcomfort` gives genuinely independent implementations of the wet bulb,
dew point, Heat Index, Humidex and UTCI. Those are checked here properly.

It does **not** contain a solar WBGT model, so the chain that matters most --
Tmrt -> Tg -> Tnw -> WBGT -- has no reference implementation in it. For that
this script does two weaker things:

  * checks physical invariants that any correct implementation must satisfy;
  * compares against `thermofeel` (ECMWF) if you install it, which *does*
    carry a Liljegren WBGT and is the closest thing to a gold standard you can
    pip-install:  pip install thermofeel

Until the thermofeel comparison passes, treat the absolute WBGT numbers as
"physically consistent but unvalidated" on your slides. Report the *differences*
between scenarios (which are robust) rather than absolute values (which are not
yet). That is a much safer claim and it is still the whole story of the pitch.
"""

from __future__ import annotations

import sys

import numpy as np

from heatstress import (
    dewpoint_from_rh,
    globe_temperature,
    heat_index,
    humidex,
    mean_radiant_temperature,
    natural_wet_bulb,
    utci,
    utci_available,
    wbgt_full,
    wet_bulb_temperature,
)

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
results = []


def report(name, status, detail=""):
    results.append((name, status, detail))
    print(f"  {status:<5} {name}" + (f"  --  {detail}" if detail else ""))


def compare(name, ours, theirs, tol, unit="degC"):
    ours = np.asarray(ours, dtype=float)
    theirs = np.asarray(theirs, dtype=float)
    ok = np.isfinite(ours) & np.isfinite(theirs)
    if not np.any(ok):
        report(name, SKIP, "no finite values to compare")
        return
    diff = ours[ok] - theirs[ok]
    bias, worst = float(np.mean(diff)), float(np.max(np.abs(diff)))
    detail = f"bias {bias:+.2f} {unit}, max |diff| {worst:.2f} {unit} (tol {tol})"
    report(name, PASS if worst <= tol else FAIL, detail)


# ---------------------------------------------------------------------------
# Test grid -- Indian pre-monsoon conditions
# ---------------------------------------------------------------------------
TA = np.array([28.0, 32.0, 35.0, 38.0, 40.0, 42.0, 45.0, 40.0, 40.0, 36.0])
RH = np.array([80.0, 65.0, 55.0, 45.0, 20.0, 35.0, 15.0, 70.0, 50.0, 85.0])
V10 = np.array([1.0, 2.0, 2.0, 3.0, 2.0, 1.5, 4.0, 2.0, 2.0, 1.0])
GHI = np.array([300.0, 600.0, 800.0, 900.0, 850.0, 950.0, 900.0, 850.0, 0.0, 200.0])
CZ = np.array([0.5, 0.75, 0.9, 0.95, 0.92, 0.95, 0.9, 0.92, 0.0, 0.4])


def _first_attr(module, *names):
    """pythermalcomfort renames functions between majors; probe for any of them."""
    for n in names:
        fn = getattr(module, n, None)
        if fn is not None:
            return fn, n
    return None, None


def _scalarise(obj, *attrs):
    """Unwrap pythermalcomfort's dataclass returns into a plain float/array."""
    for a in attrs:
        if hasattr(obj, a):
            return np.asarray(getattr(obj, a), dtype=float)
    if isinstance(obj, dict):
        for a in attrs:
            if a in obj:
                return np.asarray(obj[a], dtype=float)
    return np.asarray(obj, dtype=float)


# ---------------------------------------------------------------------------
# 1. Independent-library comparisons
# ---------------------------------------------------------------------------
def validate_against_pythermalcomfort():
    print("\n1. Against pythermalcomfort (independent implementation)")
    print("-" * 78)
    try:
        import pythermalcomfort
        from pythermalcomfort import models, utilities
    except ImportError:
        report("pythermalcomfort", SKIP, "not installed -- pip install pythermalcomfort")
        return
    print(f"     version {getattr(pythermalcomfort, '__version__', 'unknown')}")

    # --- wet bulb & dew point -------------------------------------------
    psy, _ = _first_attr(utilities, "psy_ta_rh")
    if psy is None:
        report("wet bulb / dew point", SKIP, "psy_ta_rh not found in this version")
    else:
        try:
            ref_wb, ref_dp = [], []
            for ta, rh in zip(TA, RH):
                out = psy(ta, rh)
                ref_wb.append(float(_scalarise(out, "t_wb")))
                ref_dp.append(float(_scalarise(out, "t_dp")))
            compare("wet-bulb temperature", wet_bulb_temperature(TA, RH), ref_wb, 0.5)
            compare("dew-point temperature", dewpoint_from_rh(TA, RH), ref_dp, 0.5)
        except Exception as exc:  # noqa: BLE001
            report("wet bulb / dew point", SKIP, f"API mismatch: {exc}")

    # --- heat index ------------------------------------------------------
    hi_fn, hi_name = _first_attr(models, "heat_index_rothfusz", "heat_index")
    if hi_fn is None:
        report("heat index", SKIP, "not found in this version")
    else:
        try:
            ref = [float(_scalarise(hi_fn(ta, rh), "hi")) for ta, rh in zip(TA, RH)]
            compare(f"heat index (vs {hi_name})", heat_index(TA, RH), ref, 1.0)
        except Exception as exc:  # noqa: BLE001
            report("heat index", SKIP, f"API mismatch: {exc}")

    # --- humidex ---------------------------------------------------------
    hx_fn, _ = _first_attr(models, "humidex")
    if hx_fn is None:
        report("humidex", SKIP, "not found in this version")
    else:
        try:
            ref = [float(_scalarise(hx_fn(ta, rh), "humidex")) for ta, rh in zip(TA, RH)]
            compare("humidex", humidex(TA, RH), ref, 1.0)
        except Exception as exc:  # noqa: BLE001
            report("humidex", SKIP, f"API mismatch: {exc}")

    # --- UTCI: confirms our Tmrt is being consumed sanely ----------------
    if utci_available():
        tmrt = mean_radiant_temperature(TA, GHI, CZ, rh=RH)
        ours = utci(TA, RH, V10, tmrt, strict=False)
        finite = np.isfinite(ours)
        if np.any(finite):
            lo, hi = float(np.min(ours[finite])), float(np.max(ours[finite]))
            plausible = lo > 20.0 and hi < 75.0
            report("UTCI range plausible", PASS if plausible else FAIL,
                   f"{lo:.1f} .. {hi:.1f} degC across the test grid")
    else:
        report("UTCI", SKIP, "no backend")


def validate_against_thermofeel():
    print("\n2. Against thermofeel / ECMWF (Liljegren WBGT -- the real check)")
    print("-" * 78)
    try:
        import thermofeel
    except ImportError:
        report("thermofeel", SKIP,
               "not installed -- pip install thermofeel  <-- DO THIS, it is the "
               "only pip-installable Liljegren WBGT")
        return

    fn = getattr(thermofeel, "calculate_wbgt_liljegren", None)
    if fn is None:
        report("WBGT vs Liljegren", SKIP,
               "calculate_wbgt_liljegren not in this version; "
               f"available: {[n for n in dir(thermofeel) if 'wbgt' in n.lower()]}")
        return

    # thermofeel signature (verified against its docstring):
    #   calculate_wbgt_liljegren(t2_k, rh, pressure, va, ssrd, fdir, cossza)
    #   t2_k  [K], rh [%], pressure [hPa], va = 10 m wind [m/s],
    #   ssrd [W/m2], fdir = direct-beam fraction of ssrd [0-1],
    #   cossza = cos(solar zenith); returns WBGT in [K].
    #
    # Note: do NOT use thermofeel.calculate_wbgt -- that one takes
    # (t2_k, mrt, va, td_k) and will silently return nonsense if fed radiation.
    from heatstress import erbs_diffuse_fraction

    fdir = 1.0 - erbs_diffuse_fraction(GHI, np.maximum(CZ, 1e-3))
    fdir = np.clip(fdir, 0.0, 0.9)          # thermofeel clamps to 0.9
    fdir = np.where(CZ <= np.cos(np.radians(89.5)), 0.0, fdir)
    pressure = np.full_like(TA, 1013.25)

    try:
        theirs_k = np.asarray(
            fn(TA + 273.15, RH, pressure, V10, GHI, fdir, CZ), dtype=float)
    except Exception as exc:  # noqa: BLE001
        report("WBGT vs Liljegren", SKIP, f"call failed: {exc}")
        return

    theirs = theirs_k - 273.15

    # Compare on OPEN-FIELD assumptions. Liljegren's model is derived for an
    # unobstructed site, so pitting it against our "suburban" roughness would
    # measure a deliberate modelling difference rather than a coding error.
    ours = wbgt_full(TA, RH, V10, GHI, CZ, land_use="open")["wbgt"]

    # Tolerance tightened from 2.0 to 1.0 after giving the globe and the wick
    # their own radiant loads (see wbgt_full). Do not loosen it again to make a
    # future change pass -- if this starts failing, something regressed.
    compare("WBGT (vs thermofeel Liljegren)", ours, theirs, 1.0)

    # Per-case table -- a single bias number hides where the disagreement lives.
    print("\n     case-by-case:")
    print(f"     {'Ta':>5} {'RH':>5} {'wind':>5} {'GHI':>6} "
          f"{'ours':>7} {'theirs':>7} {'diff':>7}")
    for i in range(len(TA)):
        t = theirs[i]
        t_txt = f"{t:>7.1f}" if np.isfinite(t) else f"{'nan':>7}"
        d_txt = f"{float(ours[i]) - t:>7.2f}" if np.isfinite(t) else f"{'-':>7}"
        print(f"     {TA[i]:>5.0f} {RH[i]:>5.0f} {V10[i]:>5.1f} {GHI[i]:>6.0f} "
              f"{float(ours[i]):>7.1f} {t_txt} {d_txt}")


# ---------------------------------------------------------------------------
# 3. Physical invariants (no external library needed)
# ---------------------------------------------------------------------------
def validate_invariants():
    print("\n3. Physical invariants (must hold for any correct implementation)")
    print("-" * 78)
    res = wbgt_full(TA, RH, V10, GHI, CZ)
    tw, tnw, tg = res["t_wet_bulb"], res["t_natural_wet"], res["t_globe"]

    checks = [
        ("Tw <= Ta everywhere", np.all(tw <= TA + 1e-6)),
        ("Tdew <= Tw everywhere", np.all(dewpoint_from_rh(TA, RH) <= tw + 0.6)),
        ("Tw <= Tnw (radiation only adds heat)", np.all(tw <= tnw + 0.3)),
        ("Tnw <= Ta in sun", np.all(tnw <= TA + 0.5)),
        ("Tg >= Ta when sun is up", np.all(tg[CZ > 0.1] >= TA[CZ > 0.1] - 0.5)),
        ("WBGT between Tnw and Tg", np.all((res["wbgt"] >= tnw - 0.1)
                                           & (res["wbgt"] <= np.maximum(tg, TA) + 0.1))),
        ("no NaNs anywhere", all(np.all(np.isfinite(np.asarray(v)))
                                 for v in res.values())),
    ]
    for name, ok in checks:
        report(name, PASS if ok else FAIL)

    # Globe temperature round trip
    from heatstress.radiation import STANDARD_GLOBE, ZERO_CELSIUS
    ta, v, tg_true = 38.0, 1.5, 55.0
    c = 1.1e8 * v ** 0.6 / (STANDARD_GLOBE.emissivity * STANDARD_GLOBE.diameter_m ** 0.4)
    tmrt = ((tg_true + ZERO_CELSIUS) ** 4 + c * (tg_true - ta)) ** 0.25 - ZERO_CELSIUS
    err = abs(float(globe_temperature(ta, v, tmrt)) - tg_true)
    report("ISO 7726 globe round trip", PASS if err < 0.01 else FAIL, f"error {err:.4f} degC")

    # Shaded natural wet bulb must collapse onto the psychrometric wet bulb
    shaded = natural_wet_bulb(38.0, 45.0, wind_speed=4.0, tmrt=38.0)
    psy = wet_bulb_temperature(38.0, 45.0)
    d = abs(float(shaded) - float(psy))
    report("shaded Tnw -> psychrometric Tw", PASS if d < 1.0 else FAIL,
           f"gap {d:.2f} degC")


# ---------------------------------------------------------------------------
# 4. Sanity against published WBGT expectations
# ---------------------------------------------------------------------------
def validate_plausibility():
    print("\n4. Plausibility against published WBGT ranges")
    print("-" * 78)
    cases = [
        ("Shaded, 35 degC, 50 % RH, light breeze", dict(
            t_air=35.0, rh=50.0, wind_10m=2.0, global_horizontal=0.0,
            cos_zenith=0.0), 25.0, 32.0),
        ("Full sun, 35 degC, 50 % RH", dict(
            t_air=35.0, rh=50.0, wind_10m=2.0, global_horizontal=800.0,
            cos_zenith=0.9), 28.0, 35.0),
        ("Full sun, 45 degC, 15 % RH (Rajasthan dry heat)", dict(
            t_air=45.0, rh=15.0, wind_10m=4.0, global_horizontal=950.0,
            cos_zenith=0.95), 27.0, 36.0),
        ("Full sun, 38 degC, 80 % RH (coastal humid)", dict(
            t_air=38.0, rh=80.0, wind_10m=2.0, global_horizontal=800.0,
            cos_zenith=0.9), 33.0, 42.0),
    ]
    for label, kwargs, lo, hi in cases:
        w = float(wbgt_full(**kwargs)["wbgt"])
        ok = lo <= w <= hi
        report(label, PASS if ok else FAIL, f"WBGT {w:.1f} degC (expected {lo}-{hi})")


if __name__ == "__main__":
    print("\nheatstress -- validation against independent references")
    print("=" * 78)
    validate_against_pythermalcomfort()
    validate_against_thermofeel()
    validate_invariants()
    validate_plausibility()

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, s, _ in results if s == PASS)
    n_fail = sum(1 for _, s, _ in results if s == FAIL)
    n_skip = sum(1 for _, s, _ in results if s == SKIP)
    print(f"{n_pass} passed, {n_fail} failed, {n_skip} skipped")

    if n_fail:
        print("\nFAILURES -- fix these before trusting any number on a slide:")
        for name, status, detail in results:
            if status == FAIL:
                print(f"  * {name}: {detail}")
    if n_skip:
        print("\nSkipped checks are not passes. Install the missing libraries and")
        print("re-run before claiming the module is validated.")
    print()
    sys.exit(1 if n_fail else 0)
