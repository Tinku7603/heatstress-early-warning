"""
lst.py
======

Land surface temperature from Google Earth Engine, reduced to one urban heat
island offset per ward.

This is the module that decides whether the project's ward-level claim is real.
`resolution_audit` currently reports that the placeholder urban-form values move
HTSI by under half a point between wards -- not enough to shift any ward across
an alert band. Real LST is the input that should change that.

Two sources, deliberately both:

    MODIS  MOD11A1 / MYD11A1, 1 km, daily.
           Reliable and dense in time, but at 1 km several Ahmedabad wards fall
           inside a single pixel, so it may under-resolve the very gradients we
           care about.

    Landsat  Collection 2 Level 2 surface temperature, 30 m (resampled from a
           100 m thermal sensor), every 16 days per satellite.
           Much sharper, but sparse in time and easily lost to cloud.

Run both and compare the spreads. If Landsat shows a far wider ward-to-ward
range than MODIS, the 1 km pixel was the bottleneck. If both are narrow, the
bottleneck is not the data -- it is somewhere in how surface temperature
propagates into Tmrt, and that is a physics problem, not a data problem.

Usage
-----
    python fetch_lst.py --source both

Costs a few minutes and a negligible slice of the Community Tier quota. Run it
once; the result is written to CSV and frozen. Do not call Earth Engine from
the forecast pipeline.
"""

from __future__ import annotations

import csv
import os

import numpy as np

__all__ = [
    "init_earth_engine",
    "modis_lst_composite",
    "landsat_lst_composite",
    "sample_wards",
    "write_lst_csv",
    "load_lst_csv",
    "LST_CSV",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
LST_CSV = os.path.join(_HERE, "lst_ahmedabad.csv")

#: Pre-monsoon. Including the monsoon would average away the dry-season heat
#: island that actually matters for heat-wave risk.
PRE_MONSOON_MONTHS = (3, 4, 5, 6)


def init_earth_engine(project=None):
    """Initialise Earth Engine, with a useful error if it is not set up."""
    try:
        import ee
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "earthengine-api is not installed.\n"
            "  pip install earthengine-api\n"
            "  earthengine authenticate"
        ) from exc

    project = project or os.environ.get("EE_PROJECT") or "heatstress-sih"
    try:
        ee.Initialize(project=project)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Could not initialise Earth Engine with project {project!r}.\n"
            f"  {exc}\n"
            "Fixes:\n"
            "  earthengine authenticate\n"
            "  set EE_PROJECT=<your-cloud-project-id>\n"
            "Register the project at https://code.earthengine.google.com "
            "(noncommercial, Community tier)."
        ) from exc
    return ee


# ---------------------------------------------------------------------------
# Composites
# ---------------------------------------------------------------------------
def modis_lst_composite(ee, start_year=2019, end_year=2024,
                        months=PRE_MONSOON_MONTHS, use_aqua=True):
    """Clear-sky daytime LST composite from MODIS [degC].

    MOD11A1 is Terra (~10:30 local overpass), MYD11A1 is Aqua (~13:30). Aqua is
    closer to peak heating, so both are merged and Aqua is worth keeping even
    though Terra alone would be simpler.

    Quality: ``QC_Day`` bits 0-1 hold the mandatory QA flag; 0 means good
    quality. Anything else is dropped rather than trusted.
    """
    def prep(img):
        qc = img.select("QC_Day")
        good = qc.bitwiseAnd(3).eq(0)
        lst = img.select("LST_Day_1km").multiply(0.02).subtract(273.15)
        return lst.updateMask(good).rename("lst")

    collections = ["MODIS/061/MOD11A1"]
    if use_aqua:
        collections.append("MODIS/061/MYD11A1")

    merged = None
    for name in collections:
        col = (ee.ImageCollection(name)
               .filter(ee.Filter.calendarRange(start_year, end_year, "year"))
               .filter(ee.Filter.calendarRange(months[0], months[-1], "month"))
               .map(prep))
        merged = col if merged is None else merged.merge(col)

    return merged.mean().rename("lst"), merged.size()


def landsat_lst_composite(ee, start_year=2019, end_year=2024,
                          months=PRE_MONSOON_MONTHS, max_cloud=30):
    """Clear-sky surface temperature composite from Landsat 8 + 9 [degC].

    Collection 2 Level 2 ``ST_B10`` is stored scaled: multiply by 0.00341802
    and add 149.0 to get Kelvin. Getting this wrong yields temperatures around
    -273 degC or +1000 degC, so if the output looks absurd, check here first.

    Cloud masking uses ``QA_PIXEL`` bits 1-4 (dilated cloud, cirrus, cloud,
    cloud shadow). Shadow matters as much as cloud for thermal work: a shadowed
    pixel reads cold and would fake a cool ward.
    """
    def prep(img):
        qa = img.select("QA_PIXEL")
        bad = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
        clear = qa.bitwiseAnd(bad).eq(0)
        st = (img.select("ST_B10")
              .multiply(0.00341802).add(149.0).subtract(273.15))
        return st.updateMask(clear).rename("lst")

    merged = None
    for name in ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"]:
        col = (ee.ImageCollection(name)
               .filter(ee.Filter.calendarRange(start_year, end_year, "year"))
               .filter(ee.Filter.calendarRange(months[0], months[-1], "month"))
               .filter(ee.Filter.lt("CLOUD_COVER", max_cloud))
               .map(prep))
        merged = col if merged is None else merged.merge(col)

    return merged.mean().rename("lst"), merged.size()


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def sample_wards(ee, image, wards, buffer_m=1000, scale=None,
                 geojson_path=None):
    """Mean LST per ward [degC].

    Parameters
    ----------
    buffer_m : float
        Radius around each ward centroid. Only used when no polygons are
        available. 1 km is a compromise: smaller buffers are noisier, larger
        ones blur exactly the neighbourhood contrast we are trying to measure.
    geojson_path : str, optional
        Path to real ward polygons. When present these are used instead of
        centroid buffers, which is strictly better -- a circle around a
        centroid is not a ward.

    Returns
    -------
    dict mapping ward name -> mean LST in degC (NaN where fully masked).
    """
    if geojson_path and os.path.exists(geojson_path):
        import json
        with open(geojson_path, "r", encoding="utf-8") as fh:
            gj = json.load(fh)
        features = []
        for feat in gj["features"]:
            name = (feat.get("properties", {}).get("name")
                    or feat.get("properties", {}).get("NAME")
                    or feat.get("id"))
            features.append(ee.Feature(ee.Geometry(feat["geometry"]),
                                       {"name": name}))
        fc = ee.FeatureCollection(features)
        geometry_note = f"polygons from {os.path.basename(geojson_path)}"
    else:
        features = [
            ee.Feature(
                ee.Geometry.Point([w.longitude, w.latitude]).buffer(buffer_m),
                {"name": w.name})
            for w in wards
        ]
        fc = ee.FeatureCollection(features)
        geometry_note = f"{buffer_m:.0f} m buffers around centroids"

    if scale is None:
        scale = 1000

    reduced = image.reduceRegions(
        collection=fc,
        reducer=ee.Reducer.mean(),
        scale=scale,
    )

    rows = reduced.getInfo()["features"]
    out = {}
    for r in rows:
        props = r["properties"]
        value = props.get("mean")
        out[props["name"]] = float(value) if value is not None else float("nan")
    return out, geometry_note


# ---------------------------------------------------------------------------
# CSV round trip
# ---------------------------------------------------------------------------
def write_lst_csv(results, path=LST_CSV, notes=""):
    """Write per-ward LST and offsets.

    ``results`` maps source name -> {ward name: mean LST degC}.
    The offset written is (ward LST - city mean LST) for the preferred source,
    since the pipeline wants a relative anomaly, not an absolute surface
    temperature.
    """
    sources = list(results)
    names = sorted({n for src in results.values() for n in src})

    preferred = "landsat" if "landsat" in results else sources[0]
    base_values = np.array([results[preferred].get(n, np.nan) for n in names],
                           dtype=float)
    city_mean = float(np.nanmean(base_values))

    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"# Land surface temperature per ward, from Earth Engine.\n")
        fh.write(f"# Offsets are relative to the city mean "
                 f"({city_mean:.2f} degC) of the '{preferred}' source.\n")
        if notes:
            for line in notes.splitlines():
                fh.write(f"# {line}\n")
        fh.write("# Regenerate with: python fetch_lst.py --source both\n")
        writer = csv.writer(fh)
        header = ["name"] + [f"lst_{s}_c" for s in sources] + ["lst_offset_c"]
        writer.writerow(header)
        for i, n in enumerate(names):
            row = [n] + [f"{results[s].get(n, float('nan')):.3f}" for s in sources]
            offset = base_values[i] - city_mean
            row.append(f"{offset:.3f}" if np.isfinite(offset) else "")
            writer.writerow(row)
    return path, city_mean, preferred


def load_lst_csv(path=LST_CSV):
    """Load ward -> lst_offset_c. Returns {} if the file does not exist."""
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, "r", encoding="utf-8") as fh:
        lines = [ln for ln in fh if not ln.lstrip().startswith("#")]
    for row in csv.DictReader(lines):
        value = row.get("lst_offset_c")
        if value not in (None, ""):
            try:
                out[row["name"]] = float(value)
            except ValueError:
                continue
    return out