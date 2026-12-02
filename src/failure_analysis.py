"""Experiment 5: where GeoCLIP fails (slides 12-13).

Computes every number on the two "Where it fails" slides from the saved predictions:
  slide 12: the Eiffel Tower -> Las Vegas and Lahore -> Schiphol cases, and the
            Irvine-area photos (how many were correct, where the misses went)
  slide 13: the SoCal skew in the Low category, the number of distinct locations,
            accuracy at looser distance cutoffs, and 95% Wilson confidence intervals
It also saves every Highly Distinctive miss to a CSV as sample predictions.

    python src/failure_analysis.py
"""
import argparse
import csv
from pathlib import Path

from geo_utils import (BAY_AREA_BOX, CATEGORIES, DEFAULT_PREDICTIONS, IRVINE_CENTER, IRVINE_RADIUS_MILES, RESULTS_DIR,
                       SAN_DIEGO_BOX, SOCAL_BOX, accuracy, haversine_miles, in_box, load_records, wilson_interval,
                       write_json)

# The two photos shown on slide 12.
CASE_STUDIES = {
    "eiffel_tower_to_las_vegas": "PXL_20230907_121640160.jpg",
    "lahore_airport_to_schiphol": "PXL_20230227_013610690.jpg",
}
LAS_VEGAS_STRIP = (36.1125, -115.1725)   # Paris Las Vegas hotel
SCHIPHOL = (52.3105, 4.7683)             # Amsterdam Airport Schiphol


def case_study(r, landmark):
    return {
        "file": r["file"],
        "category": r["category"],
        "actual": [r["lat"], r["lon"]],
        "top5": [[p["latitude"], p["longitude"], p["probability"]] for p in r["preds"]],
        "top1_miles_from_truth": r["dists"][0],
        "closest_guess_miles": r["best"],
        "guesses_within_1_mile_of_landmark": sum(
            haversine_miles(p["latitude"], p["longitude"], *landmark) <= 1 for p in r["preds"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS, type=Path)
    parser.add_argument("--out", default=RESULTS_DIR / "failure_analysis.json", type=Path)
    parser.add_argument("--csv", default=RESULTS_DIR / "highly_distinctive_failures.csv", type=Path)
    args = parser.parse_args()

    records = load_records(args.predictions)
    by_file = {r["file"]: r for r in records}
    by_cat = {c: [r for r in records if r["category"] == c] for c in CATEGORIES}
    out = {}

    # ---- Slide 12, failures 1 and 2 ----
    out["eiffel_tower_to_las_vegas"] = case_study(by_file[CASE_STUDIES["eiffel_tower_to_las_vegas"]], LAS_VEGAS_STRIP)
    out["lahore_airport_to_schiphol"] = case_study(by_file[CASE_STUDIES["lahore_airport_to_schiphol"]], SCHIPHOL)
    for key in CASE_STUDIES:
        c = out[key]
        print(f"{key}: closest guess {c['closest_guess_miles']:,.0f} mi off, "
              f"{c['guesses_within_1_mile_of_landmark']}/5 guesses at the look-alike")

    # ---- Slide 12, failure 3: Irvine-area photos ----
    irvine = [r for r in records if haversine_miles(r["lat"], r["lon"], *IRVINE_CENTER) <= IRVINE_RADIUS_MILES]
    misses = [r for r in irvine if not r["correct"]]

    def where(p):
        if in_box(p["latitude"], p["longitude"], SAN_DIEGO_BOX):
            return "San Diego County"
        if in_box(p["latitude"], p["longitude"], BAY_AREA_BOX):
            return "Bay Area"
        return "Elsewhere"

    top1_dest = {}
    for r in misses:
        d = where(r["preds"][0])
        top1_dest[d] = top1_dest.get(d, 0) + 1
    out["irvine_area"] = {
        "definition": f"photos within {IRVINE_RADIUS_MILES:g} miles of Irvine city center {IRVINE_CENTER}",
        "photos": len(irvine),
        "correct": len(irvine) - len(misses),
        "misses": len(misses),
        "misses_top1_destination": top1_dest,
        "categories": {c: sum(r["category"] == c for r in irvine) for c in CATEGORIES},
    }
    print(f"Irvine area: {len(irvine) - len(misses)}/{len(irvine)} correct; top guess of misses: {top1_dest}")

    # ---- Slide 13: location skew in the Low category ----
    low = by_cat["Low Distinctive"]
    low_socal = [r for r in low if in_box(r["lat"], r["lon"], SOCAL_BOX)]
    low_other = [r for r in low if not in_box(r["lat"], r["lon"], SOCAL_BOX)]
    out["low_category_location_skew"] = {
        "socal_box": SOCAL_BOX,
        "low_total": len(low),
        "low_in_socal": len(low_socal),
        "low_in_socal_correct": sum(r["correct"] for r in low_socal),
        "low_outside_socal": len(low_other),
        "low_outside_socal_correct": sum(r["correct"] for r in low_other),
        "low_outside_socal_accuracy": accuracy(low_other),
        "accuracy_by_region_all_categories": {
            "SoCal": accuracy([r for r in records if in_box(r["lat"], r["lon"], SOCAL_BOX)]),
            "Outside SoCal": accuracy([r for r in records if not in_box(r["lat"], r["lon"], SOCAL_BOX)]),
        },
    }
    s = out["low_category_location_skew"]
    print(f"Low: {s['low_in_socal']}/{s['low_total']} from SoCal ({s['low_in_socal_correct']} correct); "
          f"outside SoCal accuracy {s['low_outside_socal_accuracy']:.1%}")

    # ---- Slide 13: distinct locations (GPS rounded to 2 decimal places, a cell about 1 km wide) ----
    cells = {(round(r["lat"], 2), round(r["lon"], 2)) for r in records}
    out["distinct_locations"] = {"method": "GPS rounded to 2 decimal places", "images": len(records), "distinct": len(cells)}
    print(f"Distinct locations: {len(cells)} from {len(records)} images")

    # ---- Slide 13: accuracy at several cutoffs ----
    cutoffs = [1, 5, 10, 25, 100, 750]
    out["accuracy_by_cutoff_miles"] = {
        name: {str(t): accuracy(rs, t) for t in cutoffs}
        for name, rs in {"Baseline": records, **by_cat}.items()
    }
    print(f"Low accuracy: 5 mi {accuracy(low, 5):.1%} -> 25 mi {accuracy(low, 25):.1%}")

    # ---- Slide 13: 95% Wilson confidence intervals ----
    out["wilson_95_ci"] = {}
    for c, rs in by_cat.items():
        k = sum(r["correct"] for r in rs)
        lo, hi = wilson_interval(k, len(rs))
        out["wilson_95_ci"][c] = {"correct": k, "total": len(rs), "accuracy": k / len(rs), "low": lo, "high": hi}
        print(f"95% CI {c:20s}: {lo:.1%} to {hi:.1%}")

    write_json(out, args.out)

    # ---- Sample predictions: every Highly Distinctive miss ----
    fails = sorted((r for r in by_cat["Highly Distinctive"] if not r["correct"]), key=lambda r: -r["best"])
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "actual_lat", "actual_lon", "top1_lat", "top1_lon", "top1_probability", "closest_guess_miles"])
        for r in fails:
            p = r["preds"][0]
            w.writerow([r["file"], f"{r['lat']:.5f}", f"{r['lon']:.5f}", f"{p['latitude']:.5f}", f"{p['longitude']:.5f}",
                        f"{p['probability']:.4f}", f"{r['best']:.1f}"])
    print(f"Saved {args.csv.name} ({len(fails)} Highly Distinctive misses)")


if __name__ == "__main__":
    main()
