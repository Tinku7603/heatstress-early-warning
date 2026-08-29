"""
providers.py
============

Weather input for the pipeline. Three providers, one interface:

    OpenMeteoForecast   5-7 day hourly forecast. Free, no API key, no signup.
    OpenMeteoArchive    ERA5 reanalysis back to 1940, same API shape.
    SyntheticProvider   Offline generator. Not a toy -- this is your demo-day
                        insurance and your unit-test fixture.

Every provider returns the same dict of numpy arrays::

    {
      "time":        (n_hours,) datetime64[s], UTC
      "latitude":    (n_sites,)
      "longitude":   (n_sites,)
      "t_air":       (n_sites, n_hours)  degC
      "rh":          (n_sites, n_hours)  %
      "wind_10m":    (n_sites, n_hours)  m/s
      "ghi":         (n_sites, n_hours)  W/m2   global horizontal shortwave
      "diffuse":     (n_sites, n_hours)  W/m2
      "cloud":       (n_sites, n_hours)  fraction 0-1
      "pressure":    (n_sites, n_hours)  hPa
    }

Design notes
------------
* **Cache everything to disk.** Open-Meteo is generous but rate-limited, and
  you will re-run the pipeline dozens of times while building the dashboard.
  More importantly: on demo day the venue wifi will be bad. A warm cache means
  your presentation still runs.
* **One request for all wards.** Open-Meteo accepts comma-separated
  coordinates, so 48 Ahmedabad wards cost one HTTP call, not 48.
* **stdlib only.** urllib, not requests -- one less thing to install.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

__all__ = [
    "OpenMeteoForecast",
    "OpenMeteoArchive",
    "SyntheticProvider",
    "HOURLY_VARIABLES",
    "CACHE_DIR",
]

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         ".weather_cache")

#: Exactly the variables Module 1 needs. Nothing more -- every extra variable
#: is more payload to download and more to go stale in the cache.
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "diffuse_radiation",
    "cloud_cover",
    "surface_pressure",
]


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def _cache_path(url: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()[:24]
    return os.path.join(CACHE_DIR, f"{key}.json")


def _fetch_json(url: str, max_age_s: float, retries: int = 3, timeout: float = 30.0):
    """GET with an on-disk cache and exponential backoff.

    A stale cache entry beats a failed request: if the network is down but a
    cached copy exists at any age, it is returned with a warning rather than
    raising. That is the behaviour you want mid-demo.
    """
    path = _cache_path(url)

    if os.path.exists(path):
        age = time.time() - os.path.getmtime(path)
        if age < max_age_s:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh), "cache"

    last_error = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "heatstress-sih/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            return payload, "network"
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
                json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(2.0 ** attempt)

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            print(f"  [warn] network failed ({last_error}); using stale cache")
            return json.load(fh), "stale-cache"

    raise RuntimeError(
        f"Could not fetch {url[:80]}... and no cached copy exists.\n"
        f"Last error: {last_error}\n"
        f"Fall back to SyntheticProvider if you need to keep working offline."
    )


# ---------------------------------------------------------------------------
# Open-Meteo
# ---------------------------------------------------------------------------
def _parse_openmeteo(payload, latitudes, longitudes):
    """Normalise Open-Meteo's response into our array contract.

    Open-Meteo returns a bare object for one location and a list for many, so
    both shapes are handled here rather than at every call site.
    """
    blocks = payload if isinstance(payload, list) else [payload]

    times = np.array(blocks[0]["hourly"]["time"], dtype="datetime64[s]")
    n_h = times.size

    def stack(key, fallback=None):
        rows = []
        for b in blocks:
            series = b["hourly"].get(key)
            if series is None:
                if fallback is None:
                    raise KeyError(f"Open-Meteo returned no '{key}'")
                rows.append(np.full(n_h, float(fallback)))
            else:
                arr = np.array([np.nan if v is None else float(v) for v in series])
                rows.append(arr)
        return np.vstack(rows)

    out = {
        "time": times,
        "latitude": np.array([b.get("latitude", la)
                              for b, la in zip(blocks, latitudes)], dtype=float),
        "longitude": np.array([b.get("longitude", lo)
                               for b, lo in zip(blocks, longitudes)], dtype=float),
        "t_air": stack("temperature_2m"),
        "rh": stack("relative_humidity_2m"),
        "wind_10m": stack("wind_speed_10m"),
        "ghi": stack("shortwave_radiation", 0.0),
        "diffuse": stack("diffuse_radiation", 0.0),
        "cloud": stack("cloud_cover", 0.0) / 100.0,
        "pressure": stack("surface_pressure", 1013.25),
    }

    # Gap-fill: a single missing hour should not poison a whole ward's series.
    for key in ("t_air", "rh", "wind_10m", "ghi", "diffuse", "cloud", "pressure"):
        arr = out[key]
        for i in range(arr.shape[0]):
            row = arr[i]
            bad = ~np.isfinite(row)
            if bad.any() and (~bad).any():
                row[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad),
                                     row[~bad])
        out[key] = arr

    out["ghi"] = np.maximum(out["ghi"], 0.0)
    out["diffuse"] = np.clip(out["diffuse"], 0.0, out["ghi"])
    out["rh"] = np.clip(out["rh"], 1.0, 100.0)
    out["wind_10m"] = np.maximum(out["wind_10m"], 0.0)
    return out


class _OpenMeteoBase:
    BASE = ""
    CACHE_SECONDS = 3600.0

    def _build_url(self, latitudes, longitudes, **extra):
        params = {
            "latitude": ",".join(f"{v:.4f}" for v in latitudes),
            "longitude": ",".join(f"{v:.4f}" for v in longitudes),
            "hourly": ",".join(HOURLY_VARIABLES),
            "timezone": "UTC",
            "wind_speed_unit": "ms",   # default is km/h -- this matters a lot
        }
        params.update(extra)
        return self.BASE + "?" + urllib.parse.urlencode(params)

    def fetch(self, latitudes, longitudes, **extra):
        lat = np.atleast_1d(np.asarray(latitudes, dtype=float))
        lon = np.atleast_1d(np.asarray(longitudes, dtype=float))
        url = self._build_url(lat, lon, **extra)
        payload, source = _fetch_json(url, self.CACHE_SECONDS)
        data = _parse_openmeteo(payload, lat, lon)
        data["source"] = f"{self.__class__.__name__} ({source})"
        return data


class OpenMeteoForecast(_OpenMeteoBase):
    """Free 5-7 day hourly forecast. No API key required."""

    BASE = "https://api.open-meteo.com/v1/forecast"
    CACHE_SECONDS = 3600.0  # forecasts update hourly; no point re-fetching faster

    def fetch(self, latitudes, longitudes, forecast_days=7, past_days=1):
        # past_days=1 gives you last night's minimum, which HTSI needs for the
        # night-relief term on today's forecast.
        return super().fetch(latitudes, longitudes,
                             forecast_days=forecast_days, past_days=past_days)


class OpenMeteoArchive(_OpenMeteoBase):
    """ERA5 reanalysis via Open-Meteo's archive endpoint.

    Far easier than the Copernicus CDS API -- no account, no queue, no GRIB
    files -- and it is the same underlying ERA5 data. Use CDS directly only if
    you need gridded fields rather than point time series.
    """

    BASE = "https://archive-api.open-meteo.com/v1/archive"
    CACHE_SECONDS = 30 * 24 * 3600.0  # reanalysis never changes; cache for a month

    def fetch(self, latitudes, longitudes, start_date=None, end_date=None):
        if start_date is None or end_date is None:
            raise ValueError("OpenMeteoArchive needs start_date and end_date "
                             "as 'YYYY-MM-DD' strings")
        return super().fetch(latitudes, longitudes,
                             start_date=start_date, end_date=end_date)


# ---------------------------------------------------------------------------
# Synthetic
# ---------------------------------------------------------------------------
class SyntheticProvider:
    """Offline generator for a hot pre-monsoon spell.

    Use it for unit tests, for working on a train, and as the demo-day fallback
    when the venue wifi dies. It is deliberately labelled in ``source`` so a
    synthetic run can never be mistaken for a real forecast on a screenshot.
    """

    #: Preset spells. "dry" is a classic Ahmedabad May; "humid" is the case
    #: the city's dry-bulb thresholds miss -- lower air temperature, far higher
    #: physiological load. Comparing the two is the core argument of the whole
    #: project, so both ship as fixtures rather than being typed by hand.
    #: Tuned to Ahmedabad, not to make a point. "dry" is a May spell (peak RH
    #: near 20 %); "humid" is late June before monsoon onset (peak RH near
    #: 60 %) -- deliberately kept BELOW the 41 degC AMC trigger, because that
    #: is the case the current rule cannot see.
    PRESETS = {
        "dry":   dict(t_min=28.0, t_max=43.5, rh_at_30c=45.0, trend_c=1.5),
        "humid": dict(t_min=28.5, t_max=38.5, rh_at_30c=80.0, trend_c=1.0),
        "mild":  dict(t_min=24.0, t_max=35.0, rh_at_30c=55.0, trend_c=0.5),
    }

    def __init__(self, seed=0, t_min=28.0, t_max=43.0, peak_hour_local=15,
                 utc_offset_hours=5.5, rh_at_30c=62.0, preset=None,
                 trend_c=2.5, site_noise_c=0.0):
        if preset is not None:
            if preset not in self.PRESETS:
                raise KeyError(f"preset must be one of {sorted(self.PRESETS)}")
            cfg = self.PRESETS[preset]
            t_min, t_max = cfg["t_min"], cfg["t_max"]
            rh_at_30c, trend_c = cfg["rh_at_30c"], cfg["trend_c"]
        self.trend_c = float(trend_c)
        # Per-site random offset, DEFAULT OFF. It used to default to 0.8 degC,
        # which quietly fabricated ward-to-ward differences on top of the real
        # ones from urban form -- and those fake differences were large enough
        # to reverse the ranking of a genuinely hotter ward. Ward variation
        # must come from sky view factor, land use and LST, never from noise.
        self.site_noise_c = float(site_noise_c)
        self.preset = preset
        self.rh_at_30c = float(rh_at_30c)
        self.rng = np.random.default_rng(seed)
        self.t_min, self.t_max = t_min, t_max
        self.peak_hour_local = peak_hour_local
        self.utc_offset_hours = utc_offset_hours

    def fetch(self, latitudes, longitudes, forecast_days=5, start=None, **_):
        lat = np.atleast_1d(np.asarray(latitudes, dtype=float))
        lon = np.atleast_1d(np.asarray(longitudes, dtype=float))
        n_sites = lat.size
        n_hours = int(forecast_days) * 24

        if start is None:
            start = np.datetime64("today", "D").astype("datetime64[s]")
        times = start + np.arange(n_hours) * np.timedelta64(3600, "s")

        hour_local = ((np.arange(n_hours) % 24) + self.utc_offset_hours) % 24
        phase = np.cos((hour_local - self.peak_hour_local) / 24.0 * 2 * np.pi)
        base_t = 0.5 * (self.t_max + self.t_min) + 0.5 * (self.t_max - self.t_min) * phase

        # Warming trend across the spell, so the duration term has something
        # to bite on.
        trend = np.repeat(np.linspace(0.0, self.trend_c, int(forecast_days)),
                          24)[:n_hours]

        t_air = np.empty((n_sites, n_hours))
        for i in range(n_sites):
            offset = (self.rng.normal(0.0, self.site_noise_c)
                      if self.site_noise_c > 0 else 0.0)
            t_air[i] = base_t + trend + offset

        # RH falls as the day heats up (same absolute moisture, warmer air).
        #
        # Weather noise is generated ONCE and shared across sites. Drawing it
        # per site would fabricate spatial variation -- the same mistake that
        # the per-site temperature offset used to make, just wearing a
        # different hat. A real 11 km forecast gives neighbouring wards nearly
        # identical series; the synthetic provider must do the same, or the
        # resolution audit reports a comforting lie.
        rh_noise = self.rng.normal(0, 3, (1, n_hours))
        wind_noise = self.rng.normal(0, 0.8, (1, n_hours))
        rh = np.clip(self.rh_at_30c - 1.9 * (t_air - 30.0) + rh_noise, 12.0, 96.0)
        wind = np.clip(2.5 + wind_noise, 0.3, 9.0) * np.ones((n_sites, 1))

        solar_shape = np.clip(np.sin((hour_local - 6.0) / 12.0 * np.pi), 0.0, None)
        ghi = np.tile(950.0 * solar_shape ** 1.15, (n_sites, 1))
        cloud = np.clip(self.rng.normal(0.15, 0.1, (1, n_hours)), 0.0, 1.0) \
            * np.ones((n_sites, 1))
        ghi = ghi * (1.0 - 0.6 * cloud)

        return {
            "time": times,
            "latitude": lat,
            "longitude": lon,
            "t_air": t_air,
            "rh": rh,
            "wind_10m": wind,
            "ghi": ghi,
            "diffuse": ghi * 0.28,
            "cloud": cloud,
            "pressure": np.full(t_air.shape, 1008.0),
            "source": "SyntheticProvider"
                      + (f" [{self.preset}]" if self.preset else "")
                      + " (NOT REAL DATA)",
        }