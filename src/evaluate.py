"""Experiment 2: accuracy overall (baseline) and per distinctiveness category.

A photo is correct when any of GeoCLIP's top-5 guesses is within 5 miles of
its true location (Haversine distance). Produces the numbers on slides 3 and 5
and the bar chart on slide 5. Runs in seconds from the saved predictions.

    python src/evaluate.py

Ported from src/original_colab/CS117_Team1_Project_Data_Processing.ipynb (cells 11-14).
"""
import argparse
from pathlib import Path

from geo_utils import CATEGORIES, CORRECT_RADIUS_MILES, DEFAULT_PREDICTIONS, FIGS_DIR, REPO_ROOT, RESULTS_DIR, accuracy, load_records, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS, type=Path)
    parser.add_argument("--radius", default=CORRECT_RADIUS_MILES, type=float, help="miles")
    parser.add_argument("--out", default=RESULTS_DIR / "accuracy.json", type=Path)
    parser.add_argument("--fig", default=FIGS_DIR / "accuracy_by_category.png", type=Path)
    args = parser.parse_args()

    records = load_records(args.predictions)
    groups = {"Baseline": records, **{c: [r for r in records if r["category"] == c] for c in CATEGORIES}}

    rows = {}
    print(f"Accuracy (any of top-5 within {args.radius:g} miles)")
    for name, rs in groups.items():
        if not rs:
            print(f"  {name:20s} (no photos)")
            rows[name] = {"accuracy": None, "correct": 0, "total": 0, "top1_accuracy": None}
            continue
        correct = sum(r["best"] <= args.radius for r in rs)
        top1 = sum(r["dists"][0] <= args.radius for r in rs) / len(rs)
        rows[name] = {"accuracy": accuracy(rs, args.radius), "correct": correct, "total": len(rs), "top1_accuracy": top1}
        print(f"  {name:20s} {rows[name]['accuracy']:.5f}  ({correct}/{len(rs)})")

    write_json({"radius_miles": args.radius, "top_k": 5, "results": rows}, args.out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Baseline", "Highly\nDistinctive", "Medium\nDistinctive", "Low\nDistinctive"]
    values = [rows[n]["accuracy"] or 0.0 for n in groups]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color="#5b8fae")
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3)
    ax.set_ylim(0, 1)
    ax.set_ylabel(f"Accuracy (top-5 within {args.radius:g} mi)")
    ax.set_title("Prediction Accuracies by Distinctiveness")
    ax.spines[["top", "right"]].set_visible(False)
    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=200, bbox_inches="tight")
    print(f"Saved {args.fig.relative_to(REPO_ROOT) if args.fig.is_relative_to(REPO_ROOT) else args.fig}")


if __name__ == "__main__":
    main()
