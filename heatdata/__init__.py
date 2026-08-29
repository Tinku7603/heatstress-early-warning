"""
heatdata -- Module 2: real weather in, ward-level heat risk out.

Wraps Open-Meteo (forecast + ERA5 archive), carries the Ahmedabad ward
configuration, and feeds Module 1 to produce WBGT / UTCI / HTSI per ward per
hour.

    from heatdata import forecast_city, daily_summary
    result = forecast_city()                 # live, Ahmedabad
    result = forecast_city(offline=True)     # synthetic, no network
    for day in daily_summary(result):
        print(day["date"], day["wards"][0])  # worst ward first
"""

from .city import (
    AHMEDABAD,
    AMC_TEMPERATURE_THRESHOLDS,
    City,
    Ward,
    amc_alert_level,
    load_wards,
    vulnerability_score,
)
from .pipeline import (
    compare_with_amc_thresholds,
    compute_climatology,
    daily_summary,
    forecast_city,
    resolution_audit,
)
from .lst import LST_CSV, load_lst_csv
from .validation import (
    lead_time_analysis,
    replay_season,
    seasonal_gap_analysis,
)
from .providers import (
    CACHE_DIR,
    HOURLY_VARIABLES,
    OpenMeteoArchive,
    OpenMeteoForecast,
    SyntheticProvider,
)

__all__ = [
    "AHMEDABAD",
    "AMC_TEMPERATURE_THRESHOLDS",
    "CACHE_DIR",
    "City",
    "HOURLY_VARIABLES",
    "OpenMeteoArchive",
    "OpenMeteoForecast",
    "SyntheticProvider",
    "Ward",
    "amc_alert_level",
    "compare_with_amc_thresholds",
    "compute_climatology",
    "daily_summary",
    "forecast_city",
    "LST_CSV",
    "load_lst_csv",
    "lead_time_analysis",
    "load_wards",
    "replay_season",
    "seasonal_gap_analysis",
    "resolution_audit",
    "vulnerability_score",
]

__version__ = "0.1.0"