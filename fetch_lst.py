#!/usr/bin/env python3
"""
fetch_lst.py
============

Pull ward-level land surface temperature from Earth Engine, write it to
``heatdata/lst_ahmedabad.csv``, and report whether the spread is wide enough to
matter.

    python fetch_lst.py --source both
    python fetch_lst.py --source landsat --buffer 500
    python fetch_lst.py --source modis --years 2015 2024

Run this ONCE. The result is frozen to CSV and the forecast pipeline reads the
CSV, never Earth Engine. Live dependencies in a demo path are how demos die.

What to look for in the output
------------------------------
The number that decides everything is the ward-to-ward spread. Published urban
heat island studies find 4-7 degC between the hottest and coolest parts of an
Indian city on a clear pre-monsoon afternoon. If this script reports a range
much narrower than that, either the sensor is too coarse to see it (try
Landsat instead of MODIS) or the sample geometry is wrong (try a smaller
buffer, or real ward polygons).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from heatdata import load_wards
from heatdata.lst import (
    LST_CSV,
    init_earth_engine,
    landsat_lst_composite,
    modis_lst_composite,
    sample_wards,
    write_lst_csv,
)


def rule(char="-", width=78):
    print(char * width)


def report_spread(name, values_by_ward):
    values = np.array([v for v in values_by_ward.values()], dtype=float)
    finite = values[np.isfinite(values)]
    n_missing = values.size - finite.size

    print(f"\n{name}")
    rule()
    if finite.size == 0:
        print("  No valid pixels. Every ward masked -- check the date range, "
              "cloud filter, and that the region actually has coverage.")
        return None

    spread = float(finite.max() - finite.min())
    print(f"  wards with data : {finite.size}/{values.size}"
          + (f"  ({n_missing} masked)" if n_missing else ""))
    print(f"  mean            : {finite.mean():.2f} degC")
    print(f"  range           : {finite.min():.2f} .. {finite.max():.2f} degC")
    print(f"  spread          : {spread:.2f} degC")
    print(f"  std dev         : {finite.std():.2f} degC")

    ordered = sorted(((v, k) for k, v in values_by_ward.items()
                      if np.isfinite(v)), reverse=True)
    print(f"\n  hottest: " + ", ".join(f"{k} ({v:.1f})" for v, k in ordered[:3]))
    print(f"  coolest: " + ", ".join(f"{k} ({v:.1f})" for v, k in ordered[-3:]))

    if spread < 2.0:
        print("\n  [!] This spread is too narrow to move any ward across an "
              "alert band.")
        print("      Published urban heat islands in Indian cities span "
              "4-7 degC.")
        print("      Likely causes, in order: sensor too coarse (use "
              "--source landsat),")
        print("      buffer too large (try --buffer 500), or centroids too "
              "close together.")
    elif spread < 4.0:
        print("\n  [~] Narrower than the 4-7 degC typical of Indian cities, but "
              "usable.")
    else:
        print("\n  [+] Consistent with published urban heat island magnitudes.")
    return spread


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["modis", "landsat", "both"],
                    default="both")
    ap.add_argument("--years", nargs=2, type=int, default=[2019, 2024],
                    metavar=("START", "END"))
    ap.add_argument("--buffer", type=float, default=1000.0,
                    help="metres around each centroid (ignored if polygons "
                         "are supplied)")
    ap.add_argument("--geojson", default=None,
                    help="path to real ward polygons; strictly better than "
                         "centroid buffers")
    ap.add_argument("--project", default=None,
                    help="Earth Engine cloud project id")
    args = ap.parse_args()

    print("\nWard-level land surface temperature from Earth Engine")
    rule("=")

    wards = load_wards()
    print(f"  wards        : {len(wards)}")
    print(f"  years        : {args.years[0]}-{args.years[1]} "
          f"(pre-monsoon months only)")

    ee = init_earth_engine(args.project)
    print("  Earth Engine : connected")

    results = {}
    notes = []

    if args.source in ("modis", "both"):
        print("\nBuilding MODIS composite (1 km, Terra + Aqua) ...")
        img, count = modis_lst_composite(ee, args.years[0], args.years[1])
        n = count.getInfo()
        print(f"  {n} clear-sky scenes")
        values, geom_note = sample_wards(ee, img, wards, buffer_m=args.buffer,
                                         scale=1000, geojson_path=args.geojson)
        results["modis"] = values
        notes.append(f"MODIS: {n} scenes, {geom_note}, scale 1000 m")
        report_spread("MODIS  (1 km)", values)

    if args.source in ("landsat", "both"):
        print("\nBuilding Landsat composite (30 m, L8 + L9) ...")
        img, count = landsat_lst_composite(ee, args.years[0], args.years[1])
        n = count.getInfo()
        print(f"  {n} clear-sky scenes")
        if n == 0:
            print("  [!] No scenes passed the cloud filter. Try a wider year "
                  "range.")
        else:
            values, geom_note = sample_wards(ee, img, wards,
                                             buffer_m=args.buffer, scale=30,
                                             geojson_path=args.geojson)
            results["landsat"] = values
            notes.append(f"Landsat: {n} scenes, {geom_note}, scale 30 m")
            report_spread("Landsat  (30 m)", values)

    if not results:
        print("\nNothing to write.")
        return 1

    path, city_mean, preferred = write_lst_csv(results, LST_CSV,
                                               notes="\n".join(notes))
    print("\n" + "=" * 78)
    print(f"Written: {path}")
    print(f"  offsets are relative to the '{preferred}' city mean "
          f"({city_mean:.2f} degC)")
    print("\nNext:")
    print("  python -c \"from heatdata import resolution_audit; "
          "resolution_audit()\"")
    print("  If the downscaling spread now exceeds 1 HTSI point, the "
          "ward-level")
    print("  claim is supported and tests/test_heatdata.py "
          "test_audit_flags_weak_downscaling")
    print("  will fail on purpose -- flip its assertion then.")
    return 0


if __name__ == "__main__":
    sys.exit(main())