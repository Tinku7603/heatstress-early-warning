#!/usr/bin/env python3
"""
run_validation.py
=================

Replay past Ahmedabad pre-monsoon seasons and test the two claims that can be
checked with the data on hand:

    python run_validation.py                    # 2010, 2015, 2016, 2019
    python run_validation.py --years 2010
    python run_validation.py --years 2010 2016 --htsi-threshold 55

    1. Advance warning. Does HTSI reach Danger before AMC's 41 degC rule fires,
       and by how many days? The problem statement asks for 3-5 days.
    2. The humid gap. Across a real season, how many days does HTSI flag that
       the dry-bulb rule cannot see?

2010 is the season that matters most: the May 2010 heat wave is what led
Ahmedabad to write India's first Heat Action Plan.

Read the output honestly. A negative lead time means HTSI warned LATER than the
existing rule on that episode. If that happens often, the index is mis-tuned
and the fix is calibration, not a different chart.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from heatdata import AHMEDABAD
from heatdata.validation import (
    lead_time_analysis,
    replay_season,
    seasonal_gap_analysis,
)


def rule(char="-", width=84):
    print(char * width)


def print_season(season, htsi_threshold):
    print(f"\n\n{'=' * 84}")
    print(f"{season['city']} pre-monsoon {season['year']}   "
          f"({len(season['dates'])} days)")
    print("=" * 84)
    print(f"  source            : {season['source']}")
    print(f"  hottest day       : {np.max(season['t_max']):.1f} degC air "
          f"on {season['dates'][int(np.argmax(season['t_max']))]}")
    print(f"  peak WBGT         : {np.max(season['peak_wbgt']):.1f} degC")
    print(f"  peak HTSI         : {np.max(season['peak_htsi']):.1f}")
    print(f"  warmest night     : {np.max(season['t_min_night']):.1f} degC")

    # --- the ten worst days by HTSI ---
    order = np.argsort(-season["peak_htsi"])[:10]
    order = sorted(order)
    print(f"\n  Ten highest-stress days")
    rule()
    print(f"  {'date':<12}{'Tmax':>6}{'Tnight':>8}{'WBGT':>7}{'HTSI':>7}  "
          f"{'band':<9}{'AMC rule':<26}{'EHF':>7}")
    rule()
    for i in order:
        ehf = season["excess_heat_factor"][i]
        ehf_txt = f"{ehf:>7.1f}" if np.isfinite(ehf) else f"{'--':>7}"
        print(f"  {str(season['dates'][i]):<12}{season['t_max'][i]:>6.1f}"
              f"{season['t_min_night'][i]:>8.1f}{season['peak_wbgt'][i]:>7.1f}"
              f"{season['peak_htsi'][i]:>7.1f}  {season['band'][i]:<9}"
              f"{season['amc_alert'][i]:<26}{ehf_txt}")

    # --- lead time ---
    lead = lead_time_analysis(season, htsi_threshold=htsi_threshold)
    print(f"\n  Advance warning vs AMC's dry-bulb rule")
    rule()
    if not lead["episodes"]:
        print("  No AMC alert episodes this season -- nothing to lead.")
        print("  This is a normal outcome for a mild year, not a failure.")
    else:
        print(f"  {'AMC episode':<26}{'days':>6}{'peak Tmax':>11}"
              f"{'peak HTSI':>11}{'HTSI lead':>11}")
        rule()
        for e in lead["episodes"]:
            lead_txt = (f"{e['lead_days']:>8} d" if e["lead_days"] >= 0
                        else "    LATE")
            print(f"  {e['amc_start'] + ' to ' + e['amc_end']:<26}"
                  f"{e['duration_days']:>6}{e['peak_t_max']:>11.1f}"
                  f"{e['peak_htsi']:>11.1f}{lead_txt:>11}")
        rule()
        if lead["mean_lead_days"] is not None:
            print(f"  mean lead {lead['mean_lead_days']:.1f} days, "
                  f"max {lead['max_lead_days']} days")
            target = 3.0
            if lead["mean_lead_days"] >= target:
                print(f"  [+] Meets the 3-5 day advance-warning requirement.")
            else:
                print(f"  [~] Below the 3-day target. Lowering the HTSI Danger")
                print(f"      threshold would buy lead time at the cost of more")
                print(f"      false alarms -- that trade-off is a calibration")
                print(f"      decision, not a bug.")
        if lead["n_episodes_htsi_late"]:
            print(f"  [!] HTSI was LATE on {lead['n_episodes_htsi_late']} "
                  f"episode(s). Investigate before presenting.")

    # --- gap ---
    gap = seasonal_gap_analysis(season, htsi_threshold=htsi_threshold)
    print(f"\n  Where the two approaches disagree, on real data")
    rule()
    print(f"  days in season              : {gap['n_days']}")
    print(f"  both agree                  : {gap['both_agree']}")
    print(f"  HTSI flags, AMC silent      : {gap['htsi_hot_amc_silent']}"
          f"   <-- days the current rule misses")
    print(f"  AMC flags, HTSI calm        : {gap['amc_hot_htsi_calm']}")

    if gap["missed_days"]:
        print(f"\n  Worst missed days (air temperature below "
              f"{int(gap['missed_days'][0]['t_max']) if False else 41} degC, "
              f"so no AMC alert):")
        rule()
        print(f"  {'date':<12}{'Tmax':>6}{'Tnight':>8}{'WBGT':>7}{'HTSI':>7}  "
              f"band")
        rule()
        worst = sorted(gap["missed_days"], key=lambda r: -r["peak_htsi"])[:8]
        for r in worst:
            print(f"  {r['date']:<12}{r['t_max']:>6.1f}{r['t_min_night']:>8.1f}"
                  f"{r['peak_wbgt']:>7.1f}{r['peak_htsi']:>7.1f}  {r['band']}")
    return lead, gap


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", nargs="+", type=int,
                    default=[2010, 2015, 2016, 2019])
    ap.add_argument("--htsi-threshold", type=float, default=60.0,
                    help="HTSI value counted as a warning (60 = Danger)")
    ap.add_argument("--months", nargs=2, type=int, default=[3, 6],
                    metavar=("START", "END"))
    args = ap.parse_args()

    print("\nHistorical validation -- Ahmedabad")
    print("=" * 84)
    print("ERA5 reanalysis on a ~11 km grid, not a station record. Absolute")
    print("temperatures are indicative; the comparisons between HTSI and the")
    print("dry-bulb rule are the real result.")

    all_leads, all_gaps = [], []
    for year in args.years:
        try:
            season = replay_season(year, AHMEDABAD, args.months[0],
                                   args.months[1])
        except Exception as exc:  # noqa: BLE001
            print(f"\n  {year}: fetch failed -- {exc}")
            continue
        lead, gap = print_season(season, args.htsi_threshold)
        all_leads.append(lead)
        all_gaps.append(gap)

    if not all_leads:
        print("\nNo seasons retrieved.")
        return 1

    print(f"\n\n{'=' * 84}")
    print("SUMMARY ACROSS SEASONS")
    print("=" * 84)
    leads = [l["mean_lead_days"] for l in all_leads
             if l["mean_lead_days"] is not None]
    n_late = sum(l["n_episodes_htsi_late"] for l in all_leads)
    missed = sum(g["htsi_hot_amc_silent"] for g in all_gaps)
    over = sum(g["amc_hot_htsi_calm"] for g in all_gaps)
    days = sum(g["n_days"] for g in all_gaps)

    if leads:
        print(f"  mean advance warning        : {np.mean(leads):.1f} days")
    print(f"  episodes where HTSI was late: {n_late}")
    print(f"  days analysed               : {days}")
    print(f"  HTSI flags, AMC silent      : {missed} "
          f"({100 * missed / days:.1f} % of all days)")
    print(f"  AMC flags, HTSI calm        : {over}")
    print()
    print("  For the presentation: quote the missed-day count and one specific")
    print("  date with its air temperature and WBGT side by side. A single")
    print("  concrete day lands harder than a percentage.")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())