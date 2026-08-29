"""Uncapped lead time, split by AMC episode severity."""
from heatdata.validation import replay_season, lead_time_analysis

rows = []
for year in (2010, 2015, 2016, 2019):
    season = replay_season(year, verbose=False)
    res = lead_time_analysis(season, htsi_threshold=70.0, max_lookback=30)
    print(f"\n=== {year} ===")
    print(f"{'episode':<26}{'days':>5}{'peakT':>7}{'tier':>8}{'lead':>6}")
    for ep in res["episodes"]:
        t = ep["peak_t_max"]
        tier = "Red" if t >= 45 else "Orange" if t >= 43 else "Yellow"
        lead = ep["lead_days"]
        rows.append((tier, lead, ep["duration_days"]))
        print(f"{ep['amc_start'] + ' to ' + ep['amc_end']:<26}"
              f"{ep['duration_days']:>5}{t:>7.1f}{tier:>8}{str(lead):>6}")

print("\n\n=== BY SEVERITY (uncapped) ===")
for tier in ("Red", "Orange", "Yellow"):
    sel = [(l, d) for tr, l, d in rows if tr == tier and l is not None]
    if sel:
        leads = [l for l, _ in sel]
        print(f"{tier:<8} n={len(sel):<3} mean lead {sum(leads)/len(leads):5.1f} d"
              f"   range {min(leads)}-{max(leads)}"
              f"   mean episode {sum(d for _, d in sel)/len(sel):.1f} d")

print("\n=== SHORT EPISODES ONLY (<=5 days) ===")
sel = [l for tr, l, d in rows if d <= 5 and l is not None]
if sel:
    print(f"n={len(sel)}  mean lead {sum(sel)/len(sel):.1f} d  range {min(sel)}-{max(sel)}")