# `heatstress` — Module 1: Human Thermal Stress Metrics

Physics-based heat-stress indices for the *Extreme Heatwave Early Warning and
Human Thermal Stress Index* platform. Pure NumPy, no network calls, fully
vectorised, 35 passing tests.

```
heatstress/
├── psychrometrics.py   Buck vapour pressure, dew point, exact wet bulb
├── radiation.py        Solar position, Erbs split, Tmrt, black-globe temperature
├── wbgt.py             Natural wet bulb (wick energy balance), WBGT, work/rest
├── indices.py          NWS Heat Index, Humidex, Apparent Temperature, DI
├── utci.py             UTCI (honest wrapper — read the caveat below)
└── htsi.py             Composite 0–100 HTSI + EHF + night/duration terms
tests/test_heatstress.py
demo_pitch.py           Three demos, including the core pitch-deck table
```

## Run it

```bash
pip install numpy pytest pythermalcomfort thermofeel

python tests/test_heatstress.py         # 37/37 should pass
python validate_against_reference.py    # cross-check vs independent libraries
python demo_pitch.py                    # the numbers for your slides
```

`pythermalcomfort` unlocks UTCI (otherwise the module refuses to guess and
HTSI reweights without it). `thermofeel` unlocks the Liljegren WBGT comparison.

## The one-line pitch, computed

Air temperature fixed at 40 °C, same wind, same sun — only humidity changes:

| RH | WBGT | UTCI | Heat Index | HTSI | Safe light work per hour |
|---|---|---|---|---|---|
| 20 % | 32.0 °C | 45.3 °C (very strong) | 39.4 °C | 65.2 | 49 % |
| 70 % | 40.4 °C | 57.2 °C (extreme) | 71.9 °C | 95.9 | 0 % |

Same thermometer reading. One is a hard day; the other is a mass-casualty day.
That gap is the entire justification for the project, and now it is your own
number rather than a quoted claim.

## Design decisions worth defending in the viva

**A validation bug worth telling the story of.** The first thermofeel
comparison showed a −1.34 °C bias in sunshine while shade cases agreed to
0.01 °C — which localised the error precisely to the radiation step. Cause: one
Tmrt was being fed to three objects that absorb very different amounts of
shortwave (person albedo 0.30, black globe 0.05, wet wick 0.40). Giving each
its own radiant load cut the bias to −0.46 °C. This is the single best evidence
that the module is checked rather than merely written.

**Everything is solved, not fitted.** The wet bulb comes from bisection on the
psychrometer equation; the natural wet bulb comes from the wick's convective /
radiative / evaporative energy balance; the globe temperature comes from
inverting ISO 7726. No opaque regressions in the critical path, so every
assumption is inspectable.

**Bisection, not Newton.** Slower per call, but it cannot diverge. This code
will run unattended over a forecast grid; a solver that occasionally returns
garbage for one ward is far worse than one that is 3× slower.

**Urban form enters the physics, not just the colour scale.** `surface_temp`
(satellite LST), `sky_view_factor` and `beam_shade_fraction` are first-class
inputs to `mean_radiant_temperature`. This is the hook for ward-level
downscaling — the same 9 km reanalysis cell produces genuinely different stress
for a tree-lined colony and a tin-roof settlement.

**HTSI aggravates into headroom, not by multiplication.** Night-time relief and
event duration scale the *remaining* distance to 100 rather than multiplying
the score, so the index stays bounded and keeps discriminating at the top of
the scale, where the alerts actually matter.

**Outputs are actionable.** `work_rest_ratio` converts WBGT into an ACGIH-style
permissible work fraction per hour, and `htsi_category` returns the advisory
text alongside the colour. That is the bridge from "index" to "shift outdoor
work hours" that the problem statement asks for.

## UTCI: read this

UTCI is a **210-coefficient polynomial** fitted to the Fiala multi-node
thermophysiology model. It cannot be written from memory, and any short
"UTCI approximation" you find online is not UTCI. So `utci.py` deliberately
refuses to guess. It resolves through, in order:

1. `pip install pythermalcomfort` — the maintained reference implementation.
2. A coefficient table you extract once from the official `UTCI_a002.f90`
   on utci.org, pointed at by `UTCI_COEFF_FILE`.
3. Otherwise it raises loudly.

An early-warning system that silently fabricates a physiological index is worse
than one that has none. WBGT, Heat Index and Humidex carry the pipeline in the
meantime, and HTSI reweights automatically when UTCI is missing.

## Known limitations — put these on a slide before a judge finds them

- **Validated, with a known −0.5 °C bias.** `validate_against_reference.py`
  compares WBGT against `thermofeel`'s Liljegren implementation (ECMWF) over a
  ten-case Indian grid: bias −0.46 °C, max |diff| 0.75 °C. Shade cases agree to
  0.01 °C. Heat Index, Humidex and UTCI are checked against `pythermalcomfort`.
  The residual bias is small and one-directional (we read slightly cool in
  sun); say so rather than claiming exact agreement.
  One check still skips: `psy_ta_rh` does not accept array input in
  pythermalcomfort 4.4. Cosmetic — the wet bulb is already confirmed by the
  0.01 °C shade agreement.
- **The log wind profile is not valid inside a street canyon.** Below roof
  height you need a displacement height and a canyon model. The roughness
  presets are deliberately conservative to avoid over-suppressing wind (which
  would inflate WBGT), but this is an approximation.
- **The `posture` and clothing assumptions are fixed** (standing adult, UTCI
  clothing albedo 0.30). Outdoor labourers and infants differ.
- **HTSI weights are a judgement call**, not a fit. They are documented in the
  docstring and easy to change. Do not claim they are validated — claim they
  are transparent and tunable, which is true and stronger.
- **`night_relief_factor`'s 26 °C threshold** comes from tropical-night
  literature, not from Indian mortality data. Recalibrate it per city as soon
  as you have any mortality series.

## What Module 2 needs from this

```python
from heatstress import solar_position, wbgt_full, human_thermal_stress_index

pos = solar_position(times_utc, lat, lon)
res = wbgt_full(t_air, rh, wind_10m, ghi, pos["cos_zenith"],
                surface_temp=ward_lst,          # MODIS/Landsat
                sky_view_factor=ward_svf,       # building footprints
                land_use="urban")
score = human_thermal_stress_index(wbgt=res["wbgt"], t_min_night=tmin,
                                   days_in_event=streak)
```

Everything is array-in / array-out, so this runs over `(n_wards, n_hours)`
without a loop.
