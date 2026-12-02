"""Shared helpers: paths, GPS math, EXIF reading, and the region definitions
used in the analysis scripts.

Logic ported from our original Colab notebooks (see src/original_colab/).
"""
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGS_DIR = RESULTS_DIR / "figs"
DEFAULT_PREDICTIONS = RESULTS_DIR / "geoclip_predictions.json"
DEFAULT_IMAGES = REPO_ROOT / "data" / "images"

# Folder names used when the photos were hand-sorted (src/sort_images.py).
# "Low Distinctive" is called "Not Distinctive" on slide 2 of the presentation.
CATEGORIES = ["Highly Distinctive", "Medium Distinctive", "Low Distinctive"]

# A prediction counts as correct if ANY of the top-k guesses is within this many miles.
CORRECT_RADIUS_MILES = 5.0

# Region definitions (latitude/longitude boxes or a center + radius).
SOCAL_BOX = dict(lat_min=32.5, lat_max=34.8, lon_min=-121.0, lon_max=-116.0)        # same box as the SoCal maps
NORTHEAST_BOX = dict(lat_min=37.5, lat_max=47.5, lon_min=-80.5, lon_max=-66.9)      # from Map_Plots.ipynb
SAN_DIEGO_BOX = dict(lat_min=32.5, lat_max=33.5, lon_min=-117.6, lon_max=-116.0)    # San Diego County, incl. Carlsbad/Oceanside
BAY_AREA_BOX = dict(lat_min=37.2, lat_max=38.2, lon_min=-122.7, lon_max=-121.7)
IRVINE_CENTER = (33.6846, -117.8265)
IRVINE_RADIUS_MILES = 6.0


def haversine_miles(lat1, lon1, lat2, lon2):
    """Great-circle distance between two (lat, lon) points in miles."""
    R = 3958.8  # mean Earth radius in miles
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def in_box(lat, lon, box):
    return box["lat_min"] <= lat <= box["lat_max"] and box["lon_min"] <= lon <= box["lon_max"]


def dms_to_decimal(dms, ref):
    """(degrees, minutes, seconds) + 'N'/'S'/'E'/'W' -> signed decimal degrees."""
    degrees, minutes, seconds = (float(x) for x in dms)
    value = degrees + minutes / 60.0 + seconds / 3600.0
    return -value if ref in ("S", "W") else value


def read_exif_gps(image_path):
    """Return (lat, lon) from a photo's EXIF metadata, or None if it has no GPS."""
    from PIL import Image
    from PIL.ExifTags import GPSTAGS

    try:
        with Image.open(image_path) as img:
            gps_ifd = img.getexif().get_ifd(0x8825)  # GPSInfo
    except Exception:
        return None
    gps = {GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
    if "GPSLatitude" not in gps or "GPSLongitude" not in gps:
        return None
    lat = dms_to_decimal(gps["GPSLatitude"], gps.get("GPSLatitudeRef", "N"))
    lon = dms_to_decimal(gps["GPSLongitude"], gps.get("GPSLongitudeRef", "E"))
    return lat, lon


def category_of(file_path):
    """Category is the name of the folder the photo was sorted into."""
    for cat in CATEGORIES:
        if cat in str(file_path):
            return cat
    return None


def load_records(predictions_path=DEFAULT_PREDICTIONS):
    """Load GeoCLIP predictions and add per-image distances.

    Each record gets: file, category, lat, lon, preds (list of dicts),
    dists (miles from each of the top-k guesses), best (closest guess, miles),
    correct (best <= 5 miles).
    """
    data = json.loads(Path(predictions_path).read_text())
    records = []
    for item in data:
        lat = item["actual_gps"]["latitude"]
        lon = item["actual_gps"]["longitude"]
        preds = item["top_5_predictions"]
        dists = [haversine_miles(lat, lon, p["latitude"], p["longitude"]) for p in preds]
        best = min(dists) if dists else float("inf")
        records.append({
            "file": Path(item["file_path"]).name,
            "file_path": item["file_path"],
            "category": category_of(item["file_path"]),
            "lat": lat,
            "lon": lon,
            "preds": preds,
            "dists": dists,
            "best": best,
            "correct": best <= CORRECT_RADIUS_MILES,
        })
    return records


def accuracy(records, radius=CORRECT_RADIUS_MILES):
    if not records:
        return None
    return sum(r["best"] <= radius for r in records) / len(records)


def wilson_interval(k, n, z=1.96):
    """95% Wilson score confidence interval for a proportion k/n."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [center - half, center + half]


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    try:
        shown = path.relative_to(REPO_ROOT)
    except ValueError:
        shown = path
    print(f"Saved {shown}")
