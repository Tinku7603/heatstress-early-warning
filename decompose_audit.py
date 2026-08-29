"""
decompose_audit.py
==================

Of the between-ward HTSI spread the resolution audit reports, how much comes
from MEASURED satellite LST, and how much from the STILL-GUESSED urban-form
columns (sky_view_factor / beam_shade_fraction)?

There is a third source that is neither: ward centroids are up to ~30 km apart,
so solar geometry alone separates them slightly even when every other input is
identical. That floor is measured here and subtracted, so the two percentages
describe the part of the spread the model actually controls.

Run from the project root:

    python decompose_audit.py

Nothing is written to disk; ward objects are mutated in memory only.
"""

from heatdata import resolution_audit
from heatdata.city import load_wards


def spread(wards=None):
    kwargs = dict(offline=True, preset="dry")
    if wards is not None:
        kwargs["wards"] = wards
    return float(resolution_audit(**kwargs)["spread_total"])


def flatten_form(w):
    for x in w:
        x.sky_view_factor = 0.7        # class defaults
        x.beam_shade_fraction = 0.1
        x.land_use = "urban"


def main():
    base = spread()

    w = load_wards()
    for x in w:
        x.lst_offset_c = 0.0
    no_lst = spread(w)

    w = load_wards()
    flatten_form(w)
    flat_form = spread(w)

    w = load_wards()
    for x in w:
        x.lst_offset_c = 0.0
    flatten_form(w)
    floor = spread(w)                  # solar geometry only

    W = 66
    print("\n" + "=" * W)
    print("WARD SPREAD DECOMPOSITION -- what actually separates the wards?")
    print("=" * W)
    print(f"  baseline (as shipped)            : {base:6.3f} points")
    print(f"  measured LST zeroed              : {no_lst:6.3f}"
          f"   <- guessed form + geometry")
    print(f"  guessed urban form flattened     : {flat_form:6.3f}"
          f"   <- measured LST + geometry")
    print(f"  both removed (geometry floor)    : {floor:6.3f}"
          f"   <- ward centroids ~30 km apart")
    print("-" * W)

    # everything above the geometry floor is what the model contributes
    controlled = base - floor
    lst_part = max(flat_form - floor, 0.0)
    form_part = max(no_lst - floor, 0.0)

    if controlled > 1e-9:
        print(f"  spread the model controls        : {controlled:6.3f} points")
        print(f"    measured satellite LST         : {lst_part / controlled * 100:5.1f}%")
        print(f"    estimated urban form           : {form_part / controlled * 100:5.1f}%")
        print("    (they interact, so these do not sum to 100)")
    print("=" * W + "\n")

    if lst_part < 0.5:
        print("READ: measured LST is NOT moving wards on its own. The ward-level")
        print("      claim still rests on guessed urban form. Replacing")
        print("      sky_view_factor / beam_shade_fraction with NDVI / NDBI is")
        print("      the work that makes the claim real.\n")
    elif form_part < 0.5:
        print("READ: the spread the model controls is essentially all measured")
        print("      LST. The guessed urban-form columns are near-inert, so")
        print("      replacing them with NDVI / NDBI is optional.\n")
    else:
        print("READ: both contribute materially above the geometry floor.")
        print("      State the split honestly rather than claiming the whole")
        print("      spread is measured.\n")

    print("NOTE: the offline provider builds its synthetic spell around today's")
    print("      date, so these absolute values drift by a few tenths of a point")
    print("      from run to run. The percentages are the stable result.\n")


if __name__ == "__main__":
    main()
