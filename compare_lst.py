"""Compare the MODIS and Landsat LST columns ward by ward.

Two sensors disagreeing about a ward is a finding, not a nuisance: it tells you
which rankings on the dashboard you can defend and which you cannot.

NaN handling matters here. MODIS masks wards it could not resolve, and those
arrive as NaN. Every comparison with NaN is False, so a naive sign check
silently reports "no disagreements" no matter what the data says.
"""
import csv
import math


def num(row, key):
    try:
        v = float(row.get(key, ""))
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


with open("heatdata/lst_ahmedabad.csv", encoding="utf-8") as fh:
    rows = list(csv.DictReader([l for l in fh if not l.lstrip().startswith("#")]))

modis = {r["name"]: num(r, "lst_modis_c") for r in rows}
landsat = {r["name"]: num(r, "lst_landsat_c") for r in rows}

m_vals = [v for v in modis.values() if v is not None]
l_vals = [v for v in landsat.values() if v is not None]
m_mean = sum(m_vals) / len(m_vals)
l_mean = sum(l_vals) / len(l_vals)

print(f"MODIS   mean {m_mean:6.2f} degC  ({len(m_vals)}/{len(rows)} wards resolved)")
print(f"Landsat mean {l_mean:6.2f} degC  ({len(l_vals)}/{len(rows)} wards resolved)")
print(f"MODIS   anomaly range {max(m_vals)-m_mean:+.2f} .. {min(m_vals)-m_mean:+.2f}")
print(f"Landsat anomaly range {max(l_vals)-l_mean:+.2f} .. {min(l_vals)-l_mean:+.2f}")
print()
print(f"{'ward':<14}{'M anom':>9}{'L anom':>9}{'gap':>8}  flag")
print("-" * 60)

disagree, modis_only_missing = [], []
for r in sorted(rows, key=lambda r: r["name"]):
    n = r["name"]
    m, l = modis[n], landsat[n]
    if m is None:
        modis_only_missing.append(n)
        print(f"{n:<14}{'--':>9}{l - l_mean:>+9.2f}{'--':>8}  MODIS masked, Landsat only")
        continue
    ma, la = m - m_mean, l - l_mean
    flag = "SIGN FLIP" if ma * la < 0 else ""
    if flag:
        disagree.append((n, ma, la))

    print(f"{n:<14}{ma:>+9.2f}{la:>+9.2f}{ma - la:>+8.2f}  {flag}")

print()
print(f"{len(modis_only_missing)} ward(s) rest on Landsat alone: "
      + ", ".join(modis_only_missing))

print(f"{len(disagree)} sign flips:")
for n, ma, la in sorted(disagree, key=lambda x: -abs(x[1] - x[2])):
    print(f"   {n:<14} MODIS {ma:+.2f}  vs  Landsat {la:+.2f}   gap {abs(ma-la):.2f} degC")