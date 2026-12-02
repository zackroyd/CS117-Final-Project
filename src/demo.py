"""Demo: ask GeoCLIP where a photo was taken.

    python src/demo.py path/to/photo.jpg
    python src/demo.py photo1.jpg photo2.jpg     # several photos, model loads once

For each photo it prints GeoCLIP's top-5 guesses with place names and Google Maps
links. If the photo has GPS in its EXIF metadata, it also prints how far each guess
is from the truth and whether it counts as correct under our rule (any guess within
5 miles). It saves the photo next to a map of the guesses to results/demo/.

Options: --no-names skips the place-name lookup (OpenStreetMap Nominatim, needs
internet); --no-map skips the figure. Works with .jpg/.jpeg/.png, not iPhone .heic.
"""
import argparse
import sys
import time
from pathlib import Path

from geo_utils import CORRECT_RADIUS_MILES, RESULTS_DIR, haversine_miles, read_exif_gps

SUPPORTED = {".jpg", ".jpeg", ".png"}


class PlaceNamer:
    """Reverse-geocodes coordinates to 'City, State, Country' with OpenStreetMap Nominatim."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.last_call = 0.0
        self.geocoder = None

    def __call__(self, lat, lon):
        if not self.enabled:
            return ""
        try:
            if self.geocoder is None:
                from geopy.geocoders import Nominatim
                self.geocoder = Nominatim(user_agent="cs117-geoclip-demo")
            time.sleep(max(0.0, 1.0 - (time.time() - self.last_call)))  # Nominatim allows 1 request/second
            self.last_call = time.time()
            place = self.geocoder.reverse((lat, lon), language="en", zoom=10, timeout=10)
        except Exception as e:
            print(f"  (place names unavailable: {type(e).__name__}; continuing without them)")
            self.enabled = False
            return ""
        if place is None:
            return "(open water / unknown)"
        a = place.raw.get("address", {})
        city = a.get("city") or a.get("town") or a.get("village") or a.get("county") or ""
        parts = [p for p in (city, a.get("state"), a.get("country")) if p]
        return ", ".join(parts) or place.address


def save_figure(photo, truth, guesses, verdict, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from pyproj import Transformer

    to_merc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    gx, gy = zip(*(to_merc.transform(lon, lat) for lat, lon, _ in guesses))
    xs, ys = list(gx), list(gy)
    if truth:
        tx, ty = to_merc.transform(truth[1], truth[0])
        xs.append(tx)
        ys.append(ty)

    fig, (ax_img, ax_map) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1, 1.3]})
    ax_img.imshow(mpimg.imread(photo))
    ax_img.axis("off")
    ax_img.set_title(Path(photo).name)

    # Frame all points with padding; at least ~40 km across so the basemap has context.
    span = max(max(xs) - min(xs), max(ys) - min(ys), 40_000)
    cx_, cy_ = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    half = span * 0.65
    ax_map.set_xlim(cx_ - half, cx_ + half)
    ax_map.set_ylim(max(cy_ - half, -2.0e7), min(cy_ + half, 2.0e7))
    ax_map.scatter(gx, gy, s=90, c="red", edgecolor="black", zorder=3, label="GeoCLIP guesses (1 = top)")
    groups = []  # guesses that sit on top of each other share one label, e.g. "2,3"
    for i, (x, y) in enumerate(zip(gx, gy), 1):
        for g in groups:
            if abs(g[0] - x) < span * 0.02 and abs(g[1] - y) < span * 0.02:
                g[2].append(str(i))
                break
        else:
            groups.append((x, y, [str(i)]))
    for x, y, labels in groups:
        ax_map.annotate(",".join(labels), (x, y), xytext=(6, 6), textcoords="offset points",
                        fontsize=11, weight="bold", zorder=4)
    if truth:
        ax_map.scatter([tx], [ty], s=320, marker="*", c="limegreen", edgecolor="black", zorder=5, label="True location (EXIF)")

    try:
        import contextily as cx
        from plot_maps import basemap_providers, find_carto_key

        cx.add_basemap(ax_map, source=basemap_providers(find_carto_key())[0], zorder=1)
    except Exception as e:
        print(f"  (no background map: {type(e).__name__}; points are still plotted)")
    ax_map.set_axis_off()
    ax_map.legend(loc="lower left")
    ax_map.set_title(verdict)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--top-k", default=5, type=int)
    parser.add_argument("--no-names", action="store_true", help="skip place-name lookup")
    parser.add_argument("--no-map", action="store_true", help="don't save a figure")
    parser.add_argument("--outdir", default=RESULTS_DIR / "demo", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    args = parser.parse_args()

    photos = []
    for p in args.photos:
        if not p.is_file():
            print(f"Not found: {p}")
        elif p.suffix.lower() not in SUPPORTED:
            print(f"Skipping {p.name}: {p.suffix} isn't supported. Export it as JPEG first.")
        else:
            photos.append(p)
    if not photos:
        sys.exit("No photos to run.")

    from run_geoclip import load_model, pick_device

    device = pick_device(args.device)
    print(f"Loading GeoCLIP on {device} (first run downloads ~1.7 GB) ...")
    model = load_model(device)
    namer = PlaceNamer(enabled=not args.no_names)

    for photo in photos:
        print(f"\n=== {photo.name} ===")
        truth = read_exif_gps(photo)
        if truth:
            print(f"True location (EXIF): {truth[0]:.5f}, {truth[1]:.5f}  {namer(*truth)}")
        else:
            print("No GPS in this photo's metadata, so there's no right answer to compare against.")

        top_gps, top_prob = model.predict(str(photo), top_k=args.top_k)
        guesses = [(float(g[0]), float(g[1]), float(p)) for g, p in zip(top_gps, top_prob)]
        best = None
        for i, (lat, lon, prob) in enumerate(guesses, 1):
            line = f"  {i}. {lat:9.5f}, {lon:10.5f}  p={prob:.3f}"
            if truth:
                d = haversine_miles(truth[0], truth[1], lat, lon)
                best = d if best is None else min(best, d)
                line += f"  {d:8,.1f} mi off"
            name = namer(lat, lon)
            if name:
                line += f"  {name}"
            print(line)
            print(f"     https://www.google.com/maps?q={lat:.5f},{lon:.5f}")

        if truth:
            ok = best <= CORRECT_RADIUS_MILES
            verdict = f"{'CORRECT' if ok else 'WRONG'}: closest guess {best:,.1f} mi from the truth"
        else:
            verdict = "GeoCLIP's top guesses (no true location in EXIF)"
        print(verdict)

        if not args.no_map:
            out = args.outdir / f"{photo.stem}_demo.png"
            save_figure(photo, truth, guesses, verdict, out)
            print(f"Saved {out}")


if __name__ == "__main__":
    main()
