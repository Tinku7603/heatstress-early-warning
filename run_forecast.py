#!/usr/bin/env python3
"""
run_forecast.py
===============

Module 2 runner. Fetches a real 5-day forecast for the Ahmedabad wards, runs
Module 1 over it, and prints what a municipal officer would actually want:
which wards, which days, which hours, and what to do.

    python run_forecast.py                 # live Open-Meteo forecast
    python run_forecast.py --offline       # synthetic, no network
    python run_forecast.py --offline --preset humid
    python run_forecast.py --climatology   # recompute the ERA5 p95 (slow, once)

The --offline path is not a toy. Run it once before demo day so you know your
presentation survives bad venue wifi.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from heatdata import (
    AHMEDABAD,
    amc_alert_level,
    compare_with_amc_thresholds,
    compute_climatology,
    daily_summary,
    forecast_city,
    resolution_audit,
)


def rule(char="-", width=92):
    print(char * width)


def print_provenance(result):
    print(f"\nSource      : {result['source']}")
    print(f"City        : {result['city'].name}   "
          f"({len(result['wards'])} wards, {result['time'].size} hourly steps)")
    print(f"EHF p95     : {result['climatology_p95']:.1f} degC")
    if result["has_placeholder_wards"]:
        print("PROVENANCE   : coordinates are AMC 48-ward polygon centroids (real).")
        print("               LST offsets are measured -- MODIS + Landsat via")
        print("               Earth Engine, pre-monsoon composite.")
        print("               sky_view_factor / beam_shade_fraction remain educated")
        print("               guesses. A counterfactual audit puts them at ~9% of")
        print("               between-ward spread; measured LST accounts for ~94%.")
        print("               Reproduce with: python decompose_audit.py")


def print_daily(result, top_n=6):
    print("\n\nDAY-BY-DAY -- worst wards first")
    rule("=")
    for day in daily_summary(result):
        amc_worst = max(w["t_max"] for w in day["wards"])
        print(f"\n{day['date']}    city peak air temp {amc_worst:.1f} degC    "
              f"AMC rule would say: {amc_alert_level(amc_worst)}")
        rule()
        print(f"{'Ward':<14} {'Zone':<11} {'HTSI':>5} {'Band':<9} {'WBGT':>6} "
              f"{'UTCI':>6} {'Tmax':>6} {'Tnight':>7} {'Peak':>6} {'Work':>6}")
        rule()
        for w in day["wards"][:top_n]:
            utci_txt = f"{w['peak_utci']:>6.1f}" if np.isfinite(w["peak_utci"]) \
                else f"{'n/a':>6}"
            print(f"{w['ward']:<14} {w['zone']:<11} {w['peak_htsi']:>5.1f} "
                  f"{w['band']:<9} {w['peak_wbgt']:>6.1f} {utci_txt} "
                  f"{w['t_max']:>6.1f} {w['t_min_night']:>7.1f} "
                  f"{w['peak_hour_local']:>5.0f}h {w['min_work_fraction']*100:>5.0f}%")
        if len(day["wards"]) > top_n:
            print(f"{'...':<14} ({len(day['wards']) - top_n} more wards)")
        print(f"\n  Advisory: {day['wards'][0]['advisory']}")


def print_gap_analysis(result):
    """The slide that justifies the project."""
    print("\n\nGAP ANALYSIS -- where impact-based forecasting disagrees with "
          "the current rule")
    rule("=")
    print("AMC's Heat Action Plan triggers on daily maximum air temperature")
    print("(41 / 43 / 45 degC). HTSI triggers on physiological load. Every row")
    print("below is a ward-day where the two disagree.\n")

    rows = compare_with_amc_thresholds(result)
    if not rows:
        print("  No disagreements in this forecast window.")
        print("  That is a real finding, not a bug: on hot DRY days the two")
        print("  approaches agree well. Run --preset humid to see the gap that")
        print("  dry-bulb thresholds cannot see.")
        return

    missed = [r for r in rows if r["disagreement"].startswith("HTSI")]
    over = [r for r in rows if not r["disagreement"].startswith("HTSI")]

    print(f"  HTSI alerts while AMC is silent : {len(missed):>4}  <-- missed danger")
    print(f"  AMC alerts while HTSI is calm   : {len(over):>4}  <-- possible "
          f"over-warning")

    if missed:
        rule()
        print(f"  {'Date':<12} {'Ward':<14} {'Tmax':>6} {'AMC':<10} "
              f"{'HTSI':>6} {'Band':<9}")
        rule()
        for r in sorted(missed, key=lambda r: -r["htsi"])[:12]:
            print(f"  {r['date']:<12} {r['ward']:<14} {r['t_max']:>6.1f} "
                  f"{'silent':<10} {r['htsi']:>6.1f} {r['htsi_band']:<9}")
        worst = max(missed, key=lambda r: r["htsi"])
        rule()
        print(f"  Headline: {worst['ward']} on {worst['date']} peaks at "
              f"{worst['t_max']:.1f} degC air temperature --")
        print(f"            below AMC's 41 degC trigger, so no alert is issued --")
        print(f"            yet HTSI reads {worst['htsi']:.0f} ({worst['htsi_band']}).")


def print_resolution_audit(offline, preset, days):
    """Say plainly where the ward-level detail comes from."""
    print("\n\nRESOLUTION AUDIT -- where does the ward-level detail come from?")
    rule("=")
    print("The forecast grid is ~11 km. Ahmedabad spans only a few cells, so the")
    print("weather model cannot tell most wards apart. Everything finer is our")
    print("downscaling. State this before a judge works it out.\n")
    resolution_audit(offline=offline, preset=preset if offline else None,
                     forecast_days=min(days, 3), verbose=True)


def print_hourly_window(result, ward_index=0, day=1):
    """Hour-by-hour for one ward -- what a cooling-centre roster needs."""
    w = result["wards"][ward_index]
    mask = result["day_index"] == day
    if not mask.any():
        return
    print(f"\n\nHOURLY DETAIL -- {w.name} ({w.zone}), "
          f"{result['days'][day]}")
    rule("=")
    print(f"{'Local':>6} {'Tair':>6} {'RH':>5} {'WBGT':>6} {'HTSI':>6} "
          f"{'Band':<9} {'Work/hr':>8}")
    rule()
    hours = result["hour_local"][mask]
    order = np.argsort(hours)
    for j in order:
        idx = np.flatnonzero(mask)[j]
        h = hours[j]
        # IST is UTC+5:30, so local hours are 0.5, 1.5, 2.5 ... and never
        # integers. `h % 2` was therefore truthy for every row and silently
        # skipped the entire table. Floor first.
        if int(h) % 2:  # every other hour keeps the table readable
            continue
        print(f"{h:>5.0f}h {result['t_air'][ward_index, idx]:>6.1f} "
              f"{result['rh'][ward_index, idx]:>5.0f} "
              f"{result['wbgt'][ward_index, idx]:>6.1f} "
              f"{result['htsi'][ward_index, idx]:>6.1f} "
              f"{result['band'][ward_index, idx]:<9} "
              f"{result['work_fraction'][ward_index, idx]*100:>7.0f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true",
                    help="use the synthetic provider instead of the network")
    ap.add_argument("--preset", choices=["dry", "humid", "mild"], default="dry",
                    help="synthetic spell to generate (offline only)")
    ap.add_argument("--days", type=int, default=5, help="forecast days")
    ap.add_argument("--top", type=int, default=6, help="wards shown per day")
    ap.add_argument("--climatology", action="store_true",
                    help="recompute the ERA5 95th percentile (slow, cached a month)")
    args = ap.parse_args()

    p95 = None
    if args.climatology:
        if args.offline:
            print("--climatology needs the network; drop --offline.")
            return 1
        print("Fetching 30 years of ERA5 from Open-Meteo (slow the first time, "
              "then cached)...")
        p95 = compute_climatology(AHMEDABAD)
        print(f"  Ahmedabad pre-monsoon p95 daily mean temperature: {p95:.2f} degC")
        print(f"  Put this in heatdata/city.py as climatology_p95_c.")

    try:
        result = forecast_city(
            offline=args.offline, forecast_days=args.days,
            climatology_p95=p95,
            preset=args.preset if args.offline else None,
        )
    except RuntimeError as exc:
        print(f"\nFetch failed: {exc}")
        print("\nFalling back to the synthetic provider so you can keep working.")
        result = forecast_city(offline=True, forecast_days=args.days,
                               preset=args.preset)

    print_provenance(result)
    print_daily(result, top_n=args.top)
    print_gap_analysis(result)
    print_resolution_audit(args.offline, args.preset, args.days)
    print_hourly_window(result, ward_index=0, day=min(1, result["days"].size - 1))
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())