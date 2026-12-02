"""Experiment 1: run pretrained GeoCLIP on our sorted photos.

For every photo it reads the true GPS location from EXIF, asks GeoCLIP for its
top-5 GPS guesses, and saves both to a JSON file that every analysis script reads.
Photos without EXIF GPS are skipped and listed in the run summary.

Full run (all 375 photos, needs data/images/ from the README download link):
    python src/run_geoclip.py

Quick version (a few sample photos, a couple of minutes):
    python src/run_geoclip.py --images data/sample --out results/quick/geoclip_predictions_sample.json

Ported from src/original_colab/CS117_Team1_Project_Data_Processing.ipynb (cells 3-10).
"""
import argparse
import sys
import time
from pathlib import Path

from geo_utils import DEFAULT_IMAGES, DEFAULT_PREDICTIONS, REPO_ROOT, category_of, read_exif_gps, write_json

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def find_images(images_dir):
    files = sorted(p for p in Path(images_dir).rglob("*") if p.is_file() and not p.name.startswith("."))
    images = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
    skipped = [p for p in files if p.suffix.lower() not in IMAGE_EXTENSIONS]
    return images, skipped


def pick_device(requested):
    import torch

    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(device, clip_pretrained=True):
    from geoclip import GeoCLIP

    # The first call downloads the CLIP ViT-L/14 backbone (~1.7 GB) from Hugging Face.
    model = GeoCLIP(from_pretrained=True, clip_pretrained=clip_pretrained)
    return model.to(device).eval()


def run(images_dir, out_path, top_k=5, limit=None, device="auto", model=None):
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        sys.exit(f"Image folder not found: {images_dir}\nSee 'Setup and experiments' in README.md for the download link.")

    images, skipped = find_images(images_dir)
    if limit:
        images = images[:limit]
    if not images:
        sys.exit(f"No .jpg/.jpeg/.png files found under {images_dir}")
    if skipped:
        print(f"Skipping {len(skipped)} non-image files (e.g. {skipped[0].name})")

    device = pick_device(device)
    if model is None:
        print(f"Loading GeoCLIP on {device} ...")
        model = load_model(device)

    results, missing_gps = [], []
    start = time.time()
    for i, path in enumerate(images, 1):
        rel = path.relative_to(images_dir).as_posix()
        gps = read_exif_gps(path)
        if gps is None:
            missing_gps.append(rel)
            continue
        top_gps, top_prob = model.predict(str(path), top_k=top_k)
        results.append({
            "file_path": rel,
            "actual_gps": {"latitude": gps[0], "longitude": gps[1]},
            "top_5_predictions": [
                {"latitude": float(g[0]), "longitude": float(g[1]), "probability": float(p)}
                for g, p in zip(top_gps, top_prob)
            ],
        })
        if i % 10 == 0 or i == len(images):
            print(f"  {i}/{len(images)} photos ({time.time() - start:.0f}s)")

    write_json(results, out_path)
    summary = {
        "images_folder": str(images_dir.relative_to(REPO_ROOT)) if images_dir.is_relative_to(REPO_ROOT) else str(images_dir),
        "total_images": len(images),
        "images_with_gps": len(results),
        "images_without_gps": len(missing_gps),
        "missing_gps_files": missing_gps,
        "per_category": {
            cat: sum(category_of(r["file_path"]) == cat for r in results)
            for cat in ("Highly Distinctive", "Medium Distinctive", "Low Distinctive")
        },
        "top_k": top_k,
        "device": device,
    }
    write_json(summary, Path(out_path).with_name(Path(out_path).stem + "_run_summary.json"))
    print(f"{len(images)} photos, {len(results)} with GPS, {len(missing_gps)} without GPS")
    return results, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", default=DEFAULT_IMAGES, type=Path,
                        help="folder containing 'Highly Distinctive', 'Medium Distinctive' and 'Low Distinctive' subfolders")
    parser.add_argument("--out", default=DEFAULT_PREDICTIONS, type=Path, help="where to write the predictions JSON")
    parser.add_argument("--top-k", default=5, type=int, help="number of GPS guesses to keep per photo")
    parser.add_argument("--limit", default=None, type=int, help="only process the first N photos")
    parser.add_argument("--device", default="auto", help="auto (cuda if available, else cpu), cpu, cuda or mps")
    args = parser.parse_args()
    run(args.images, args.out, args.top_k, args.limit, args.device)


if __name__ == "__main__":
    main()
