"""Experiment 3: maps of correct and incorrect predictions (slides 6, 7, 10, 11).

Plots each photo's TRUE location, green if any top-5 guess was within 5 miles
and red otherwise, globally and zoomed into Southern California. Saves one
figure per slide.

    python src/plot_maps.py               # needs internet for the map tiles
    python src/plot_maps.py --no-basemap  # offline: same points, no background map

Background maps: CARTO basemaps (as on our slides) need a free API key from
https://carto.com/basemaps/apikey. Put it in a file named .env in the repo root:
    CARTO_API_KEY=your_key_here
or pass --carto-key. Without a key the script uses Esri's light gray basemap,
which needs no key. The plotted points are identical either way.

Ported from src/original_colab/Map_Plots.ipynb (cell 2).
"""
import argparse
import os
import sys
from pathlib import Path

from geo_utils import DEFAULT_PREDICTIONS, FIGS_DIR, REPO_ROOT, SOCAL_BOX, load_records

FIGURES = [
    # (file name, slide, which points, region, title)
    ("map_global_within_5mi.png", 6, True, "global", "Predictions Within 5 Miles (Global)"),
    ("map_global_outside_5mi.png", 7, False, "global", "Predictions Outside 5 Miles (Global)"),
    ("map_socal_within_5mi.png", 10, True, "socal", "Predictions Within 5 Miles (SoCal Zoom)"),
    ("map_socal_outside_5mi.png", 11, False, "socal", "Predictions Outside 5 Miles (SoCal Zoom)"),
]


def find_carto_key(cli_key=None):
    """CARTO API key from --carto-key, the CARTO_API_KEY environment variable, or .env."""
    if cli_key:
        return cli_key
    if os.environ.get("CARTO_API_KEY"):
        return os.environ["CARTO_API_KEY"].strip()
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "CARTO_API_KEY":
                value = value.strip().strip('"').strip("'")
                if value and value != "your_key_here":
                    return value
    return None


def basemap_providers(carto_key):
    """(global provider, SoCal provider) for contextily."""
    import contextily as cx

    if carto_key:
        return cx.providers.CartoDB.Positron(apikey=carto_key), cx.providers.CartoDB.Voyager(apikey=carto_key)
    return cx.providers.Esri.WorldGrayCanvas, cx.providers.Esri.WorldGrayCanvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS, type=Path)
    parser.add_argument("--outdir", default=FIGS_DIR, type=Path)
    parser.add_argument("--no-basemap", action="store_true", help="skip downloading background map tiles")
    parser.add_argument("--carto-key", default=None, help="CARTO API key (otherwise read from CARTO_API_KEY or .env)")
    args = parser.parse_args()

    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.geometry import Point

    records = load_records(args.predictions)
    gdf = gpd.GeoDataFrame(
        {"correct": [r["correct"] for r in records]},
        geometry=[Point(r["lon"], r["lat"]) for r in records],
        crs="EPSG:4326",
    ).to_crs(epsg=3857)  # Web Mercator, the projection the map tiles use

    corners = gpd.GeoSeries(
        [Point(SOCAL_BOX["lon_min"], SOCAL_BOX["lat_min"]), Point(SOCAL_BOX["lon_max"], SOCAL_BOX["lat_max"])],
        crs="EPSG:4326").to_crs(epsg=3857)
    socal_xlim = (corners.x.min(), corners.x.max())
    socal_ylim = (corners.y.min(), corners.y.max())

    if not args.no_basemap:
        import contextily as cx

        carto_key = find_carto_key(args.carto_key)
        global_provider, socal_provider = basemap_providers(carto_key)
        print("Basemap:", "CARTO (API key found)" if carto_key else
              "Esri light gray (no CARTO_API_KEY found; see the top of this file to use CARTO)")

    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, slide, within, region, title in FIGURES:
        pts = gdf[gdf["correct"] == within]
        fig, ax = plt.subplots(figsize=(14, 8) if region == "global" else (12, 8))
        pts.plot(ax=ax, color="green" if within else "red", markersize=30 if region == "global" else 60,
                 alpha=0.6 if region == "global" else 0.8, edgecolor="black", linewidth=0.6, zorder=2)
        if region == "socal":
            ax.set_xlim(socal_xlim)
            ax.set_ylim(socal_ylim)
        else:
            ax.set_xlim(-1.9e7, 1.9e7)
            ax.set_ylim(-4.7e6, 1.0e7)
        if not args.no_basemap:
            provider = global_provider if region == "global" else socal_provider
            try:
                cx.add_basemap(ax, source=provider, zoom=9 if region == "socal" else "auto", zorder=1)
            except Exception as e:  # usually no internet connection
                sys.exit(f"Could not download map tiles ({e}).\nCheck your internet connection, or rerun with --no-basemap.")
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Longitude (Web Mercator, m)")
        ax.set_ylabel("Latitude (Web Mercator, m)")
        out = args.outdir / name
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}  (slide {slide})")


if __name__ == "__main__":
    main()
