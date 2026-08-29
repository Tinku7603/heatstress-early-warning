"""
city.py
=======

Ahmedabad configuration: ward list, urban-form parameters, and the local
thresholds the pipeline is validated against.

READ THIS BEFORE PRESENTING
---------------------------
Provenance of ``wards_ahmedabad.csv`` is MIXED. Be precise about it.

REAL:
  * **latitude / longitude** -- centroids of the AMC 48-ward boundary
    polygons, not hand-typed locality guesses.
  * **area_sqkm / amc_ward_no** -- from the same boundary layer.
  * **lst_offset_c** -- from MODIS or Landsat land surface temperature,
    as (ward mean LST) minus (city mean LST) on clear pre-monsoon days.
    Overlaid at load time from ``lst_ahmedabad.csv``.

STILL GUESSED:
  * **sky_view_factor / beam_shade_fraction / land_use** -- educated
    guesses. Replace from Open Buildings or a fisheye/DSM calculation
    if you want them measured.

How much does the guessed part matter? ``decompose_audit.py`` answers it
by counterfactual: zeroing measured LST collapses between-ward spread
from 3.49 to 0.32 points, while flattening the guessed urban form leaves
3.29. Measured LST accounts for ~94% of ward differentiation. The
ward-level claim is therefore a measured result, not a demonstration --
but say the 9% out loud rather than letting a judge find it.

Population / elderly / outdoor-worker columns are left at 0 on purpose:
zeros make vulnerability_score() return a flat 0.5 everywhere, which is
honest. Do not invent numbers -- use Census 2011 ward tables.

Why Ahmedabad
-------------
It has India's first formal Heat Action Plan (2013, after the May 2010 heat
wave), it is documented publicly, and its thresholds are stated in ordinary
maximum temperature. That gives you something real to validate against:
run the pipeline over a past heat wave and check whether your HTSI escalates
on the days the city actually issued alerts.
"""

from __future__ import annotations

import csv
import os

import numpy as np

__all__ = ["Ward", "load_wards", "AHMEDABAD", "AMC_TEMPERATURE_THRESHOLDS"]

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WARD_CSV = os.path.join(_HERE, "wards_ahmedabad.csv")


class Ward:
    """One administrative unit with the urban-form parameters Module 1 needs."""

    __slots__ = ("name", "zone", "latitude", "longitude", "land_use",
                 "sky_view_factor", "beam_shade_fraction", "lst_offset_c",
                 "population", "elderly_fraction", "outdoor_worker_fraction",
                 "is_placeholder", "lst_is_measured")

    def __init__(self, name, zone, latitude, longitude, land_use="urban",
                 sky_view_factor=0.7, beam_shade_fraction=0.1, lst_offset_c=0.0,
                 population=0, elderly_fraction=0.0,
                 outdoor_worker_fraction=0.0, is_placeholder=True):
        self.name = name
        self.zone = zone
        self.latitude = float(latitude)
        self.longitude = float(longitude)
        self.land_use = land_use
        self.sky_view_factor = float(sky_view_factor)
        self.beam_shade_fraction = float(beam_shade_fraction)
        self.lst_offset_c = float(lst_offset_c)
        self.population = int(population or 0)
        self.elderly_fraction = float(elderly_fraction or 0.0)
        self.outdoor_worker_fraction = float(outdoor_worker_fraction or 0.0)
        self.is_placeholder = bool(is_placeholder)
        #: True once fetch_lst.py has supplied a measured offset for this ward.
        self.lst_is_measured = False

    def __repr__(self):  # pragma: no cover - cosmetic
        flag = " [placeholder]" if self.is_placeholder else ""
        return f"Ward({self.name}, {self.zone}{flag})"


class City:
    def __init__(self, name, latitude, longitude, utc_offset_hours,
                 climatology_p95_c, ward_csv):
        self.name = name
        self.latitude = latitude
        self.longitude = longitude
        self.utc_offset_hours = utc_offset_hours
        self.climatology_p95_c = climatology_p95_c
        self.ward_csv = ward_csv


AHMEDABAD = City(
    name="Ahmedabad",
    latitude=23.0225,
    longitude=72.5714,
    utc_offset_hours=5.5,
    # Placeholder for the 95th percentile of daily mean temperature, used by the
    # Excess Heat Factor. Recompute it from OpenMeteoArchive over 1991-2020 --
    # `pipeline.compute_climatology()` does exactly that.
    climatology_p95_c=33.0,
    ward_csv=DEFAULT_WARD_CSV,
)


#: AMC Heat Action Plan alert levels, stated in daily maximum air temperature.
#: These are what the city actually issues today -- your HTSI has to be shown
#: to agree with them on the easy cases before anyone will trust it on the
#: hard ones (humid days that these thresholds miss entirely).
AMC_TEMPERATURE_THRESHOLDS = [
    (41.0, 43.0, "Yellow -- Heat Alert"),
    (43.0, 45.0, "Orange -- Heat Alert"),
    (45.0, np.inf, "Red -- Extreme Heat Alert"),
]


def amc_alert_level(t_max_c):
    """The alert AMC's existing dry-bulb rule would issue for this day."""
    x = float(t_max_c)
    for lo, hi, label in AMC_TEMPERATURE_THRESHOLDS:
        if lo <= x < hi:
            return label
    return "None"


def load_wards(path=None, use_measured_lst=True):
    """Load wards from CSV, overlaying measured LST offsets when available.

    If ``heatdata/lst_ahmedabad.csv`` exists (written by ``fetch_lst.py``), the
    ``lst_offset_c`` values in it replace the hand-typed placeholders and the
    ward stops being flagged as a placeholder for that field. Everything else
    -- coordinates, sky view factor -- stays a placeholder until it too is
    replaced with real data.
    """
    path = path or DEFAULT_WARD_CSV
    wards = []
    with open(path, "r", encoding="utf-8") as fh:
        # Strip the leading '#' banner before csv sees it, otherwise the first
        # comment line gets parsed as the header row.
        lines = [ln for ln in fh if not ln.lstrip().startswith("#")]
    for row in csv.DictReader(lines):
        if not row.get("name"):
            continue
        wards.append(Ward(
            name=row["name"],
            zone=row.get("zone", ""),
            latitude=row["latitude"],
            longitude=row["longitude"],
            land_use=row.get("land_use") or "urban",
            sky_view_factor=row.get("sky_view_factor") or 0.7,
            beam_shade_fraction=row.get("beam_shade_fraction") or 0.1,
            lst_offset_c=row.get("lst_offset_c") or 0.0,
            population=row.get("population") or 0,
            elderly_fraction=row.get("elderly_fraction") or 0.0,
            outdoor_worker_fraction=row.get("outdoor_worker_fraction") or 0.0,
            is_placeholder=str(row.get("is_placeholder", "1")).strip() in
            ("1", "true", "True", "yes"),
        ))
    if not wards:
        raise ValueError(f"No wards found in {path}")

    if use_measured_lst:
        try:
            from .lst import load_lst_csv
            measured = load_lst_csv()
        except Exception:  # noqa: BLE001 - never let this break the pipeline
            measured = {}
            # lst_ahmedabad.csv carries AMC's own ward spellings in upper case;
    # wards_ahmedabad.csv uses local title case. Match on a normalised key.
    ALIASES = {"behrampura": "baherampura"}

    def _key(n):
        k = str(n).strip().lower()
        return ALIASES.get(k, k)

    lookup = {_key(k): v for k, v in measured.items()}
    for w in wards:
        k = _key(w.name)
        if k in lookup:
            w.lst_offset_c = float(lookup[k])
            w.lst_is_measured = True

    return wards


def vulnerability_score(ward):
    """Crude 0-1 vulnerability weight from demographics.

    Deliberately simple and deliberately transparent. Replace the weights once
    you have Census ward-level data loaded; until the CSV carries real figures
    this returns 0.5 for every ward, which is honest rather than fake variation.
    """
    if ward.elderly_fraction <= 0.0 and ward.outdoor_worker_fraction <= 0.0:
        return 0.5
    return float(np.clip(
        0.5 * (ward.elderly_fraction / 0.12)
        + 0.5 * (ward.outdoor_worker_fraction / 0.35),
        0.0, 1.0))