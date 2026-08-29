#!/usr/bin/env python3
"""
demo_pitch.py
=============

Two demonstrations, both aimed straight at the SIH evaluation criteria.

  Demo 1 -- "40 degC is not 40 degC".
      Holds dry-bulb temperature fixed and varies only humidity, wind and sun.
      This is the slide that proves the premise of the problem statement with
      your own numbers instead of a quoted claim.

  Demo 2 -- A full diurnal cycle over Delhi, showing how the danger window
      shifts and how HTSI reacts to a hot night.

Run:  python demo_pitch.py
"""

from __future__ import annotations

import datetime

import numpy as np

from heatstress import (
    heat_index,
    htsi_category,
    human_thermal_stress_index,
    humidex,
    solar_position,
    utci,
    utci_available,
    utci_category,
    wbgt_full,
    wbgt_risk_category,
    wet_bulb_temperature,
    work_rest_ratio,
)


def rule(char="-", width=88):
    print(char * width)


HAS_UTCI = utci_available()


def safe_utci(t_air, rh, wind_10m, tmrt):
    """UTCI if a backend exists, else NaN -- without spamming warnings."""
    if not HAS_UTCI:
        return float("nan")
    return float(utci(t_air, rh, wind_10m, tmrt))


def demo_humidity_kills():
    print("\nDEMO 1  --  Same thermometer reading, very different danger")
    rule("=")
    print("All rows: air temperature = 40.0 degC, wind = 2 m/s @10m, clear midday sun\n")

    header = (
        f"{'RH %':>5} {'Twet':>6} {'Tmrt':>6} {'WBGT':>6} {'UTCI':>6} "
        f"{'HeatIdx':>8} {'Humidex':>8} {'HTSI':>6}  {'Category':<10} {'Work/hr':>8}"
    )
    print(header)
    rule()

    for rh in (10, 20, 30, 40, 50, 60, 70, 80):
        res = wbgt_full(40.0, rh, wind_10m=2.0, global_horizontal=850.0,
                        cos_zenith=0.92)
        hi = float(heat_index(40.0, rh))
        hx = float(humidex(40.0, rh))
        # NaN if no UTCI backend; HTSI drops it and reweights automatically.
        ut = safe_utci(40.0, rh, 2.0, res["tmrt"])
        score = float(human_thermal_stress_index(
            wbgt=res["wbgt"], utci_value=ut,
            heat_index_value=hi, humidex_value=hx))
        label, _, _ = htsi_category(score)
        work = float(work_rest_ratio(res["wbgt"]))
        ut_txt = f"{ut:>6.1f}" if np.isfinite(ut) else f"{'n/a':>6}"
        print(
            f"{rh:>5} {float(res['t_wet_bulb']):>6.1f} {float(res['tmrt']):>6.1f} "
            f"{float(res['wbgt']):>6.1f} {ut_txt} "
            f"{hi:>8.1f} {hx:>8.1f} {score:>6.1f}  {label:<10} {work*100:>7.0f}%"
        )

    rule()
    if HAS_UTCI:
        u_dry = float(utci(40.0, 20.0, 2.0,
                           wbgt_full(40.0, 20.0, 2.0, 850.0, 0.92)["tmrt"]))
        u_hum = float(utci(40.0, 70.0, 2.0,
                           wbgt_full(40.0, 70.0, 2.0, 850.0, 0.92)["tmrt"]))
        print(f"UTCI: {u_dry:.1f} degC ({utci_category(u_dry)[0]})  ->  "
              f"{u_hum:.1f} degC ({utci_category(u_hum)[0]})")
    dry = wbgt_full(40.0, 20.0, 2.0, 850.0, 0.92)
    humid = wbgt_full(40.0, 70.0, 2.0, 850.0, 0.92)
    print(
        f"Headline: identical 40 degC, but WBGT rises from "
        f"{float(dry['wbgt']):.1f} to {float(humid['wbgt']):.1f} degC "
        f"(+{float(humid['wbgt']) - float(dry['wbgt']):.1f} degC) when RH goes 20% -> 70%."
    )
    # Light workload (e.g. a street vendor sitting, a guard on duty) -- at
    # moderate/heavy loads both columns are already zero and the contrast is
    # lost, which understates rather than overstates the point.
    light = dict(metabolic_rate_w=150.0)
    print(
        f"          Even at a LIGHT workload, safe outdoor work drops from "
        f"{float(work_rest_ratio(dry['wbgt'], **light))*100:.0f}% of the hour "
        f"to {float(work_rest_ratio(humid['wbgt'], **light))*100:.0f}%."
    )


def demo_shade_and_wind():
    print("\n\nDEMO 2  --  The levers a city administration actually controls")
    print("(38 degC air, 45 % RH, clear midday sun -- only the micro-environment changes)")
    rule("=")
    # (label, Tair, wind10m, land_use, sky_view_factor, beam_shade_fraction)
    scenarios = [
        ("Open ground, still air",     38.0, 1.0, "open",     1.00, 0.00),
        ("Open ground, 6 m/s breeze",  38.0, 6.0, "open",     1.00, 0.00),
        ("Street canyon (SVF 0.35)",   38.0, 2.0, "urban",    0.35, 0.30),
        ("Under tree canopy",          38.0, 2.0, "suburban", 0.45, 0.90),
        ("Shaded + breeze",            38.0, 6.0, "suburban", 0.45, 0.90),
        ("Cooling centre (29 degC)",   29.0, 0.5, "open",     0.00, 1.00),
    ]
    print(f"{'Scenario':<28} {'WBGT':>7} {'Tmrt':>7}  {'Risk band':<18} {'Work/hr':>8}")
    rule()
    for name, ta, wind, land, svf, shade in scenarios:
        rad, cz = (0.0, 0.0) if svf == 0.0 else (850.0, 0.92)
        res = wbgt_full(ta, 45.0, wind, rad, cz, land_use=land,
                        sky_view_factor=max(svf, 0.05),
                        beam_shade_fraction=shade)
        band, _ = wbgt_risk_category(res["wbgt"])
        work = float(work_rest_ratio(res["wbgt"]))
        print(
            f"{name:<28} {float(res['wbgt']):>7.1f} {float(res['tmrt']):>7.1f}  "
            f"{band:<18} {work*100:>7.0f}%"
        )
    rule()
    print("Interpretation: blocking the direct beam buys more than wind does. That is a")
    print("quantified argument for tree cover and shaded bus stops in the action plan --")
    print("and every row here is a lever a municipal corporation can actually pull.")


def demo_delhi_day():
    print("\n\nDEMO 3  --  Delhi diurnal cycle, 15 May (synthetic but realistic)")
    rule("=")

    hours_ist = np.arange(0, 24)
    # Synthetic but typical pre-monsoon Delhi profile: min ~05:30, max ~15:00
    t_min, t_max = 28.5, 43.0
    phase = np.cos((hours_ist - 15.0) / 24.0 * 2 * np.pi)
    t_air = 0.5 * (t_max + t_min) + 0.5 * (t_max - t_min) * phase
    rh = np.clip(62.0 - 1.9 * (t_air - 30.0), 12.0, 85.0)
    wind = np.full(24, 2.5)

    lat, lon = 28.61, 77.21
    times = [
        datetime.datetime(2024, 5, 15) + datetime.timedelta(hours=float(h) - 5.5)
        for h in hours_ist
    ]
    pos = solar_position(np.array(times, dtype="datetime64[s]"), lat, lon)
    cz = pos["cos_zenith"]
    ghi = 950.0 * cz ** 1.15  # clear-sky proxy

    res = wbgt_full(t_air, rh, wind, ghi, cz)
    t_min_night = float(np.min(t_air[:7]))

    print(f"Overnight minimum: {t_min_night:.1f} degC  "
          f"(a 'tropical night' -- no physiological recovery)\n")
    print(f"{'IST':>4} {'Tair':>6} {'RH%':>5} {'Twet':>6} {'WBGT':>6} {'HTSI':>6}  {'Band':<10}")
    rule()
    for i, h in enumerate(hours_ist):
        score = float(human_thermal_stress_index(
            wbgt=res["wbgt"][i],
            utci_value=safe_utci(t_air[i], rh[i], wind[i], res["tmrt"][i]),
            heat_index_value=float(heat_index(t_air[i], rh[i])),
            t_min_night=t_min_night,
            days_in_event=3,
        ))
        band, _, _ = htsi_category(score)
        marker = "  <== peak danger" if 11 <= h <= 16 and score >= 60 else ""
        print(
            f"{h:>4} {t_air[i]:>6.1f} {rh[i]:>5.0f} "
            f"{float(res['t_wet_bulb'][i]):>6.1f} {float(res['wbgt'][i]):>6.1f} "
            f"{score:>6.1f}  {band:<10}{marker}"
        )
    rule()
    peak = int(np.argmax(res["wbgt"]))
    print(f"Peak WBGT {float(res['wbgt'][peak]):.1f} degC at {hours_ist[peak]:02d}:00 IST.")
    print("Note the lag: WBGT peaks with the sun, not with air temperature.")


if __name__ == "__main__":
    print("\nHuman Thermal Stress Index -- Module 1 demonstration")
    print(f"UTCI backend available: {HAS_UTCI}")
    if not HAS_UTCI:
        print("  (install pythermalcomfort to add UTCI; WBGT/HI/Humidex run regardless)")
    demo_humidity_kills()
    demo_shade_and_wind()
    demo_delhi_day()
    print()
