"""Experiment 4: the Northeast US anomaly (slides 8-9).

Counts how many photos in each category were taken in the Northeast US and
whether GeoCLIP got them right (all 17 were correct).

    python src/northeast.py

Ported from src/original_colab/Map_Plots.ipynb (cell 5).
"""
import argparse
from pathlib import Path

from geo_utils import CATEGORIES, DEFAULT_PREDICTIONS, NORTHEAST_BOX, RESULTS_DIR, in_box, load_records, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS, type=Path)
    parser.add_argument("--out", default=RESULTS_DIR / "northeast.json", type=Path)
    args = parser.parse_args()

    records = load_records(args.predictions)
    out = {"northeast_box": NORTHEAST_BOX, "by_category": {}, "images": []}
    print("Percentage of images in the Northeast US by category:")
    for cat in CATEGORIES:
        rs = [r for r in records if r["category"] == cat]
        ne = [r for r in rs if in_box(r["lat"], r["lon"], NORTHEAST_BOX)]
        out["by_category"][cat] = {
            "northeast": len(ne), "total": len(rs), "percent": 100 * len(ne) / len(rs),
            "northeast_correct": sum(r["correct"] for r in ne),
        }
        print(f"  {cat:20s}: {100 * len(ne) / len(rs):5.2f}% ({len(ne)}/{len(rs)} images), {sum(r['correct'] for r in ne)} correct")
        out["images"] += [{"file": r["file"], "category": cat, "closest_guess_miles": round(r["best"], 2), "correct": r["correct"]} for r in ne]
    total = len(out["images"])
    correct = sum(i["correct"] for i in out["images"])
    out["total_northeast"] = total
    out["total_northeast_correct"] = correct
    print(f"  Total: {total} Northeast images, {correct} correct")
    write_json(out, args.out)


if __name__ == "__main__":
    main()
