"""
Ahmedabad slum -> ward vulnerability layer.

Inputs (put in same folder):
    ahmedabad_slums_2009.csv   - 375 AMC slum records (Census DCHB Town Statement-VII)
    amc_wards_48.geojson       - AMC 48-ward polygons (DataMeet, cleaned)

Outputs:
    geocode_cache.json         - cached Nominatim responses (safe to re-run)
    slums_geocoded.csv         - per-slum lat/lon + matched ward
    ward_slum_vulnerability.csv- per-ward aggregate + normalised index
    coverage_report.txt        - what matched, what didn't

Usage:
    pip install requests shapely pandas
    python slum_ward_pipeline.py

Nominatim usage policy: max 1 request/second, real User-Agent required.
375 records => ~7 minutes on first run. Cached afterwards.
"""

import json
import os
import re
import time

import pandas as pd
import requests
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

# --- config -----------------------------------------------------------------
SLUMS_CSV = "ahmedabad_slums_2009.csv"
WARDS_GEOJSON = "amc_wards_48.geojson"
CACHE = "geocode_cache.json"
USER_AGENT = "SIH-heatwave-project/1.0 (gargt8462@gmail.com)"  

# AMC bounding box - anything outside is a bad geocode hit
BBOX = dict(lat_min=22.90, lat_max=23.20, lon_min=72.40, lon_max=72.75)

# Gujarati descriptors that are not place names
NOISE = (
    r"\b(ni|na|nu|no|ke|ka)\b"
    r"|\b(chali|chaali|chhapra|chapra|jhupda|jhupada|vistar|line|part"
    r"|nr\.?|near|pase|pachhad|najik|najikno|soc|society)\b"
)


def clean_name(s: str) -> str:
    """Strip Gujarati possessives/descriptors, keep the landmark token."""
    s = str(s).lower()
    s = re.split(r"[,/]", s)[0]          # keep first clause only
    s = re.sub(NOISE, " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_cache() -> dict:
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict) -> None:
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)


def geocode(query: str, cache: dict) -> dict | None:
    """One Nominatim lookup, cached. Returns {lat, lon, display} or None."""
    if query in cache:
        return cache[query]

    url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": f"{query}, Ahmedabad, Gujarat, India",
        "format": "json",
        "limit": 1,
        "countrycodes": "in",
    }
    try:
        r = requests.get(url, params=params,
                         headers={"User-Agent": USER_AGENT}, timeout=20)
        r.raise_for_status()
        js = r.json()
        hit = None
        if js:
            hit = {
                "lat": float(js[0]["lat"]),
                "lon": float(js[0]["lon"]),
                "display": js[0].get("display_name", ""),
            }
    except Exception as e:
        print(f"  ! geocode failed for {query!r}: {e}")
        hit = None

    cache[query] = hit
    time.sleep(1.1)  # Nominatim rate limit
    return hit


def in_bbox(lat: float, lon: float) -> bool:
    return (BBOX["lat_min"] <= lat <= BBOX["lat_max"]
            and BBOX["lon_min"] <= lon <= BBOX["lon_max"])


def main() -> None:
    if "your-email@example.com" in USER_AGENT:
        print("WARNING: set a real contact in USER_AGENT before running at scale.\n")

    slums = pd.read_csv(SLUMS_CSV)
    slums["query"] = slums["slum_name"].map(clean_name)
    print(f"{len(slums)} slums, {slums['query'].nunique()} unique queries")

    # --- geocode ------------------------------------------------------------
    cache = load_cache()
    try:
        for i, q in enumerate(sorted(slums["query"].unique()), 1):
            if q not in cache:
                geocode(q, cache)
            if i % 25 == 0:
                save_cache(cache)
                print(f"  {i} queries done")
    finally:
        save_cache(cache)

    slums["lat"] = slums["query"].map(lambda q: (cache.get(q) or {}).get("lat"))
    slums["lon"] = slums["query"].map(lambda q: (cache.get(q) or {}).get("lon"))

    # drop hits outside Ahmedabad - Nominatim loves to return random villages
    bad = slums["lat"].notna() & ~slums.apply(
        lambda r: in_bbox(r["lat"], r["lon"]) if pd.notna(r["lat"]) else False,
        axis=1)
    slums.loc[bad, ["lat", "lon"]] = None
    print(f"geocoded: {slums['lat'].notna().sum()}/{len(slums)} "
          f"({bad.sum()} rejected as out-of-bbox)")

    # --- point in polygon ---------------------------------------------------
    with open(WARDS_GEOJSON, encoding="utf-8") as f:
        gj = json.load(f)
    geoms, props = [], []
    for feat in gj["features"]:
        geoms.append(shape(feat["geometry"]))
        props.append(feat["properties"])
    tree = STRtree(geoms)

    def find_ward(lat, lon):
        if pd.isna(lat):
            return None, None
        pt = Point(lon, lat)
        for idx in tree.query(pt):
            if geoms[idx].contains(pt):
                return props[idx]["ward_no"], props[idx]["ward_name"]
        return None, None

    matched = slums.apply(lambda r: find_ward(r["lat"], r["lon"]),
                          axis=1, result_type="expand")
    slums["ward_no"], slums["ward_name"] = matched[0], matched[1]
    slums.to_csv("slums_geocoded.csv", index=False)

    hit = slums["ward_no"].notna()
    print(f"ward-matched: {hit.sum()}/{len(slums)} slums, "
          f"{int(slums.loc[hit, 'population'].sum()):,} of "
          f"{int(slums['population'].sum()):,} slum population")

    # --- ward aggregate -----------------------------------------------------
    wards = pd.DataFrame(props)
    agg = (slums[hit].groupby("ward_no")
           .agg(slum_count=("slum_name", "size"),
                slum_households=("households", "sum"),
                slum_population=("population", "sum"))
           .reset_index())

    out = wards.merge(agg, on="ward_no", how="left").fillna(
        {"slum_count": 0, "slum_households": 0, "slum_population": 0})
    out["slum_pop_density"] = out["slum_population"] / out["area_sqkm"]

    # normalise 0-1 so it can be dropped straight into the HTSI weighting
    d = out["slum_pop_density"]
    out["vulnerability_norm"] = ((d - d.min()) / (d.max() - d.min())).round(4)

    out = out.sort_values("vulnerability_norm", ascending=False)
    out.to_csv("ward_slum_vulnerability.csv", index=False)

    # --- report -------------------------------------------------------------
    unmatched = slums[~hit]
    with open("coverage_report.txt", "w", encoding="utf-8") as f:
        f.write(f"total slums:        {len(slums)}\n")
        f.write(f"geocoded:           {slums['lat'].notna().sum()}\n")
        f.write(f"ward-matched:       {hit.sum()}\n")
        f.write(f"population covered: {int(slums.loc[hit,'population'].sum()):,}"
                f" / {int(slums['population'].sum()):,}\n")
        f.write(f"wards with 0 slums: "
                f"{int((out['slum_count'] == 0).sum())} of 48\n\n")
        f.write("UNMATCHED (need manual placement or drop):\n")
        for _, r in unmatched.iterrows():
            f.write(f"  {r['slum_name']}  (pop {r['population']})\n")

    print("\ntop 8 most vulnerable wards:")
    print(out.head(8)[["ward_no", "ward_name", "slum_count",
                       "slum_population", "vulnerability_norm"]]
          .to_string(index=False))
    print("\nwrote: slums_geocoded.csv, ward_slum_vulnerability.csv, "
          "coverage_report.txt")


if __name__ == "__main__":
    main()
