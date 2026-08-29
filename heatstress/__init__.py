"""
heatstress -- physics-based human thermal stress metrics for heat-health early
warning systems.

Module 1 of the Extreme Heatwave Early Warning platform. Everything here is
pure NumPy: no network, no service dependencies, fully unit-testable, and safe
to vectorise over a whole forecast grid.

Quick start
-----------
>>> from heatstress import wbgt_full, heat_index, human_thermal_stress_index
>>> res = wbgt_full(t_air=40.0, rh=70.0, wind_10m=2.0,
...                 global_horizontal=800.0, cos_zenith=0.9)
>>> round(float(res["wbgt"]), 1)                       # doctest: +SKIP
"""

from .psychrometrics import (
    ZERO_CELSIUS,
    air_density,
    dewpoint_from_rh,
    relative_humidity_from_dewpoint,
    saturation_vapour_pressure,
    specific_humidity,
    vapour_pressure,
    wet_bulb_stull,
    wet_bulb_temperature,
)
from .radiation import (
    SMALL_GLOBE,
    STANDARD_GLOBE,
    GlobeSpec,
    downwelling_longwave,
    erbs_diffuse_fraction,
    globe_temperature,
    mean_radiant_temperature,
    solar_position,
)
from .wbgt import (
    log_profile_scale,
    natural_wet_bulb,
    wbgt_full,
    wbgt_indoor,
    wbgt_outdoor,
    wbgt_risk_category,
    wbgt_simplified,
    work_rest_ratio,
)
from .indices import (
    apparent_temperature,
    discomfort_index,
    heat_index,
    heat_index_category,
    humidex,
    humidex_category,
)
from .utci import UTCIUnavailableError, utci, utci_available, utci_category
from .htsi import (
    ALERT_THRESHOLD,
    HTSI_BANDS,
    excess_heat_factor,
    htsi_category,
    human_thermal_stress_index,
    night_relief_factor,
    normalise_index,
)

__version__ = "0.1.0"