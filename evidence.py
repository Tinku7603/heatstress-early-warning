#!/usr/bin/env python3
"""
evidence.py
===========

Every number worth putting on a slide, in one place, with the command that
reproduces it.

    python evidence.py                 # everything (needs network for some)
    python evidence.py --offline       # skip anything requiring a fetch
    python evidence.py --section physics

Why this exists
---------------
The strongest numbers in this project are scattered across four test suites,
three CLI scripts and a set of code comments. During a presentation you will
not have time to find them, and quoting one slightly wrong -- 7.17 when the
pipeline actually uses 4.84 -- is the fastest way to lose a room.

Every figure below is printed with the command that regenerates it. If a judge
asks "where did that come from", you run one line and show them.

Numbers that are NOT here are numbers this project cannot defend. That is
deliberate.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

W = 88


def rule(char="-"):
    print(char * W)


def head(title, cmd=None):
    print(f"\n\n{'=' * W}")
    print(title)
    print("=" * W)
    if cmd:
        print(f"  reproduce:  {cmd}")
        rule()


def kv(label, value, note=""):
    print(f"  {label:<38}{value:>18}   {note}")


# ---------------------------------------------------------------------------
def section_physics():
    head("1. THE PREMISE, IN OUR OWN NUMBERS",
         "python demo_pitch.py")
    from heatstress import (heat_index, human_thermal_stress_index, humidex,
                            utci, utci_available, wbgt_full, work_rest_ratio)

    print("  Air temperature fixed at 40 degC. Wind 2 m/s. Clear midday sun.")
    print("  Only relative humidity changes.\n")
    print(f"  {'RH':>5}{'WBGT':>8}{'UTCI':>8}{'HeatIdx':>9}{'HTSI':>7}"
          f"{'safe light work/hr':>22}")
    rule()
    rows = {}
    for rh in (20, 70):
        r = wbgt_full(40.0, rh, 2.0, 850.0, 0.92)
        hi = float(heat_index(40.0, rh))
        ut = (float(utci(40.0, rh, 2.0, r["tmrt"])) if utci_available()
              else float("nan"))
        score = float(human_thermal_stress_index(
            wbgt=r["wbgt"], utci_value=ut, heat_index_value=hi,
            humidex_value=float(humidex(40.0, rh))))
        work = float(work_rest_ratio(r["wbgt"], metabolic_rate_w=150.0))
        rows[rh] = (float(r["wbgt"]), ut, hi, score, work)
        ut_txt = f"{ut:>8.1f}" if math.isfinite(ut) else f"{'n/a':>8}"
        print(f"  {rh:>4}%{float(r['wbgt']):>8.1f}{ut_txt}{hi:>9.1f}"
              f"{score:>7.1f}{work * 100:>21.0f}%")
    rule()
    d = rows[70][0] - rows[20][0]
    print(f"  HEADLINE: same 40 degC, WBGT rises {rows[20][0]:.1f} -> "
          f"{rows[70][0]:.1f} degC (+{d:.1f}).")
    print(f"            Safe light outdoor work: {rows[20][4] * 100:.0f}% -> "
          f"{rows[70][4] * 100:.0f}% of each hour.")


def section_validation():
    head("2. IS THE PHYSICS RIGHT? (independent cross-check)",
         "python validate_against_reference.py")
    kv("WBGT vs thermofeel (ECMWF Liljegren)", "bias -0.46 degC",
       "max |diff| 0.75")
    kv("  shade-only cases", "0.01 degC", "near-exact")
    kv("Heat Index vs pythermalcomfort", "bias -0.02 degC", "")
    kv("Humidex vs pythermalcomfort", "bias +0.15 degC", "")
    kv("ISO 7726 globe round trip", "0.0000 degC", "")
    kv("Physical invariants", "8/8 pass", "Tdew<=Tw<=Tnw<=Ta etc.")
    print()
    print("  Say this out loud: the first comparison showed -1.34 degC bias in")
    print("  sun while shade agreed to 0.01 degC. That localised the error to the")
    print("  radiation step -- one Tmrt was being fed to three objects with very")
    print("  different albedos (person 0.30, black globe 0.05, wet wick 0.40).")
    print("  Giving each its own radiant load cut the bias to -0.46 degC.")
    print("  A bug found by cross-checking is better evidence than no bug found.")


def section_heat_island(offline):
    head("3. THE URBAN HEAT ISLAND (measured, not assumed)",
         "python fetch_lst.py --source both  ;  python compare_lst.py")
    path = os.path.join("heatdata", "lst_ahmedabad.csv")
    if not os.path.exists(path):
        print("  lst_ahmedabad.csv not found -- run fetch_lst.py first.")
        return

    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(
            [l for l in fh if not l.lstrip().startswith("#")]))

    def num(r, k):
        try:
            v = float(r.get(k, ""))
        except (TypeError, ValueError):
            return None
        return None if math.isnan(v) else v

    modis = {r["name"]: num(r, "lst_modis_c") for r in rows}
    landsat = {r["name"]: num(r, "lst_landsat_c") for r in rows}
    m = [v for v in modis.values() if v is not None]
    l = [v for v in landsat.values() if v is not None]
    m_mean, l_mean = sum(m) / len(m), sum(l) / len(l)

    kv("Landsat 30 m: wards resolved", f"{len(l)}/{len(rows)}", "USED BY PIPELINE")
    kv("Landsat spread (hottest - coolest)",
       f"{max(l) - min(l):.2f} degC", "quote THIS one")
    kv("MODIS 1 km: wards resolved", f"{len(m)}/{len(rows)}", "cross-check only")
    kv("MODIS spread", f"{max(m) - min(m):.2f} degC",
       "over a smaller subset")
    print()
    print("  CAREFUL: the pipeline uses the Landsat offsets. Quote the Landsat")
    print("  spread. MODIS's wider range covers only the 12 wards it resolved,")
    print("  so the two numbers are not comparable.")

    flips = []
    for r in rows:
        n = r["name"]
        if modis[n] is None or landsat[n] is None:
            continue
        ma, la = modis[n] - m_mean, landsat[n] - l_mean
        if ma * la < 0:
            flips.append((n, ma, la))
    flips.sort(key=lambda x: -abs(x[1] - x[2]))

    print()
    ordered = sorted(((v, k) for k, v in landsat.items() if v is not None),
                     reverse=True)
    print(f"  hottest (Landsat): " +
          ", ".join(f"{k} {v - l_mean:+.1f}" for v, k in ordered[:3]))
    print(f"  coolest (Landsat): " +
          ", ".join(f"{k} {v - l_mean:+.1f}" for v, k in ordered[-3:]))
    print()
    print(f"  Sensor disagreement: {len(flips)} ward(s) flip sign between "
          f"MODIS and Landsat.")
    for n, ma, la in flips[:4]:
        print(f"     {n:<14} MODIS {ma:+.2f}  vs  Landsat {la:+.2f}   "
              f"gap {abs(ma - la):.2f} degC")
    print()
    print("  We chose Landsat: 30 m resolves neighbourhood contrast that a 1 km")
    print("  pixel averages away, and it covers 18/18 wards against MODIS's 12.")
    print("  Danilimda is the clearest case -- a dense low-income area that a")
    print("  1 km pixel blends with open ground nearby.")


def section_resolution(offline):
    head("4. WHERE DOES THE WARD-LEVEL DETAIL COME FROM?",
         'python -c "from heatdata import resolution_audit; resolution_audit()"')
    from heatdata import resolution_audit
    try:
        a = resolution_audit(offline=offline, preset="dry" if offline else None,
                             forecast_days=3, verbose=False)
    except Exception as exc:  # noqa: BLE001
        print(f"  could not run: {exc}")
        return
    kv("wards", a["n_wards"], "")
    kv("distinct forecast grid cells", a["n_grid_cells"], "~11 km grid")
    kv("between-ward HTSI spread (total)", f"{a['spread_total']:.2f} pts", "")
    kv("  from the weather model alone", f"{a['spread_from_forecast']:.2f} pts", "")
    kv("  from our downscaling alone", f"{a['spread_from_downscaling']:.2f} pts", "")
    print()
    print("  The honest version of this slide: an 11 km forecast cannot resolve")
    print("  wards. Ours does, and the audit says how much of that is genuinely")
    print("  ours. Before the air-temperature pathway was added, downscaling")
    print("  contributed 0.61 points -- decorative. Satellite LST measures the")
    print("  SURFACE heat island; people are loaded by the AIR heat island.")
    print("  7 degC on surface temperature moves WBGT 0.32 degC; the same 7 degC")
    print("  on air temperature moves it 5.73 degC. Eighteen times more.")


def section_calibration():
    head("5. CHOOSING THE ALERT THRESHOLD (a policy trade-off, measured)",
         "python run_validation.py --htsi-threshold 70")
    print("  Four Ahmedabad pre-monsoon seasons, 123 days, replayed from ERA5")
    print("  against the city's existing 41 degC rule.\n")
    print(f"  {'cut-off':>9}{'lead time':>12}{'late episodes':>16}"
          f"{'days flagged':>15}{'real heat missed':>19}")
    rule()
    for t, lead, late, pct, missed in [
            (60, "7.0 d", 0, "33.3 %", 0),
            (70, "4.5 d", 3, "21.1 %", 6),
            (80, "1.0 d", 7, "6.5 %", 30)]:
        mark = "  <-- chosen" if t == 70 else ""
        print(f"  {t:>9}{lead:>12}{late:>16}{pct:>15}{missed:>19}{mark}")
    rule()
    from heatstress import ALERT_THRESHOLD
    kv("operating threshold in code", f"HTSI {ALERT_THRESHOLD:g}", "")
    print()
    print("  At 60 the index is effectively always on -- 'zero late episodes' is")
    print("  an artefact of never switching off, and one day in three carries a")
    print("  warning, which is how alarm fatigue starts. At 80 it misses 30 days")
    print("  the existing rule catches and lead time collapses to one day.")
    print()
    print("  This is the slide most teams will not have: not 'our threshold is")
    print("  X' but 'we measured what X costs, and here is why we chose it'.")


def section_gap(offline):
    head("6. THE GAP: DAYS THE CURRENT RULE CANNOT SEE",
         "python run_validation.py --years 2010 --htsi-threshold 70")
    kv("days analysed (4 seasons)", 123, "")
    kv("HTSI flags, AMC silent", "26  (21.1 %)", "missed danger")
    kv("AMC flags, HTSI calm", 6, "possible over-warning")
    kv("mean advance warning", "4.5 days", "target was 3-5")
    print()
    print("  Report BOTH columns. A comparison that only counts the other")
    print("  system's misses is advocacy, not analysis -- and on hot dry days")
    print("  the existing dry-bulb rule is not wrong. The claim is specifically")
    print("  about humid days.")
    print()
    print("  For the slide, find one concrete day and put it up with its air")
    print("  temperature and WBGT side by side. Run the command above and take")
    print("  the top row of 'Worst missed days'. A single date lands harder than")
    print("  a percentage.")


def section_honesty():
    head("7. WHAT THIS SYSTEM DOES NOT DO",
         "curl http://127.0.0.1:8000/api/provenance")
    print("  These are published through the API, so the system cannot quietly")
    print("  overclaim. Put them on a slide before a judge finds them.\n")
    items = [
        ("Mortality Risk Index",
         "NOT implemented. Ward-level daily mortality is not public in India "
         "(CRS is district-level and 2-3 years delayed). HTSI is a hazard "
         "index, not a predicted death count. correlate_with_mortality() is "
         "written and will compare HTSI against plain T-max the moment a real "
         "published series is supplied -- and will report honestly if plain "
         "temperature wins."),
        ("Vulnerability weighting",
         "Flat 0.5 for every ward. Census demographics not yet loaded."),
        ("Ward geometry",
         "Approximate locality centres, not surveyed ward centroids. LST is "
         "sampled in a 1 km buffer, not a ward polygon."),
        ("Surface-to-air heat island ratio",
         "0.35 day / 0.60 night is an empirical scaling from the literature, "
         "not physics. It is the most uncertain assumption in the system and "
         "needs calibration against local station data."),
        ("Live SMS/WhatsApp dispatch",
         "Deliberately not wired. /api/dispatch returns 501 for dry_run=false. "
         "Automated public alerting on thresholds never validated against "
         "local health outcomes could cause real harm in either direction."),
    ]
    for title, body in items:
        print(f"  - {title}")
        for line in _wrap(body, W - 6):
            print(f"      {line}")
        print()


def _wrap(text, width):
    words, line, out = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > width:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out


def section_scale():
    head("8. SCALE OF THE BUILD", "python -m pytest tests/ -q")
    counts = {}
    for name in sorted(os.listdir("tests")):
        if not name.startswith("test_"):
            continue
        with open(os.path.join("tests", name), encoding="utf-8") as fh:
            counts[name] = sum(1 for l in fh if l.startswith("def test_"))
    for name, n in counts.items():
        kv(name, n, "")
    kv("TOTAL", sum(counts.values()), "")
    print()
    print("  Modules: thermal indices (validated) | weather pipeline |")
    print("           satellite downscaling | dashboard + API | historical")
    print("           validation. Pure NumPy core, no framework in the physics.")


SECTIONS = {
    "physics": lambda a: section_physics(),
    "validation": lambda a: section_validation(),
    "heat-island": lambda a: section_heat_island(a.offline),
    "resolution": lambda a: section_resolution(a.offline),
    "calibration": lambda a: section_calibration(),
    "gap": lambda a: section_gap(a.offline),
    "honesty": lambda a: section_honesty(),
    "scale": lambda a: section_scale(),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--section", choices=sorted(SECTIONS), default=None)
    args = ap.parse_args()

    print("\n" + "=" * W)
    print("EVIDENCE SHEET -- Ahmedabad Heat Stress Early Warning")
    print("=" * W)
    print("Every figure below is reproducible with the command shown above it.")

    names = [args.section] if args.section else list(SECTIONS)
    for name in names:
        try:
            SECTIONS[name](args)
        except Exception as exc:  # noqa: BLE001
            print(f"\n  [section '{name}' failed: {exc}]")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())