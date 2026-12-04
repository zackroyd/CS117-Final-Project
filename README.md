# Where in the World Are We? GeoCLIP vs. Image Distinctiveness

CS 117 (Computer Vision), Group 1: Bala Vazrala, Zachary Ackroyd, Pratham Hebbar, Yicheng Tai

## 1. Summary

We asked how the distinctiveness of a photo affects how accurately the pretrained GeoCLIP model predicts where it was taken. We hand-sorted 375 of our own phone photos into Highly, Medium and Low Distinctive, ran GeoCLIP on each, and counted a prediction as correct when any of its top-5 GPS guesses landed within 5 miles of the photo's true EXIF location. On the 371 photos with GPS data, accuracy was **54.7% overall**, falling from **89.1% (Highly)** to **57.7% (Medium)** to **24.6% (Low Distinctive)**.

## 2. Code map

| Path | What it does |
|---|---|
| `src/run_geoclip.py` | Experiment 1. Runs pretrained GeoCLIP on every photo, reads its true GPS from EXIF, and saves the top-5 guesses to `results/geoclip_predictions.json` |
| `src/evaluate.py` | Experiment 2. Accuracy overall and per category (top-5 within 5 miles, Haversine distance), plus the bar chart |
| `src/plot_maps.py` | Experiment 3. Maps of photos guessed correctly (green) and incorrectly (red), globally and zoomed into Southern California |
| `src/northeast.py` | Experiment 4. The Northeast US anomaly: photo counts per category and their accuracy |
| `src/failure_analysis.py` | Experiment 5. Every number on the "Where it fails" slides: case studies, the Irvine-area photos, the SoCal skew, distinct locations, distance cutoffs, confidence intervals |
| `src/demo.py` | Live demo. Runs GeoCLIP on any photo you give it and prints the top-5 guesses with place names, map links and, if the photo has GPS, the error in miles; saves the photo next to a map of the guesses |
| `src/geo_utils.py` | Shared helpers: Haversine distance, EXIF GPS reading, region definitions, Wilson confidence interval |
| `src/sort_images.py` | Labeling tool. Shows each photo; press q, w or e to move it into a category folder |
| `src/original_colab/` | Our original Colab notebooks and scripts, kept unchanged for history. They use Google Drive paths, so they are **not** needed to reproduce the results; the scripts above are ports of them. `Image_Evaluation.ipynb` is an earlier run on an earlier sort of the photos, so its numbers differ slightly from the final ones |
| `results/` | Saved outputs behind every reported result (see section 5) |
| `data/sample/` | Small photo set for the quick version of Experiment 1 |

`src/original_colab/` contents: `CS117_Team1_Project_Data_Processing.ipynb` (GeoCLIP run and accuracies), `Map_Plots.ipynb` (maps and Northeast counts), `Image_Evaluation.ipynb` (earlier evaluation), `metadata.py` + `coordinateMath.py` (EXIF GPS to CSV), `ImageSorter/imagesorter.py` (original labeling tool).

## 3. Borrowed code, models, and data

This repository is not a fork, and no external code is copied into it (`third_party/` is empty except for a note).

| What | Link | How we used it |
|---|---|---|
| GeoCLIP (code, pretrained weights, 100K-coordinate GPS gallery) | [github.com/VicenteVivan/geo-clip](https://github.com/VicenteVivan/geo-clip), paper [arXiv:2309.16020](https://arxiv.org/abs/2309.16020) | Installed from PyPI (`geoclip==1.3.0`) and used unmodified for inference only (`GeoCLIP.predict(path, top_k=5)`). We did not train or fine-tune it |
| CLIP ViT-L/14 | [huggingface.co/openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) | Image backbone; GeoCLIP downloads it automatically on first use |
| MP-16 (Flickr) | described in the GeoCLIP paper | GeoCLIP's training data. We did not use it directly; we mention it because it explains some failures |
| CARTO basemaps / OpenStreetMap | [carto.com/basemaps](https://carto.com/basemaps), [openstreetmap.org/copyright](https://www.openstreetmap.org/copyright) | Background map tiles in `plot_maps.py` (and on our slides), fetched through [contextily](https://github.com/geopandas/contextily); needs a free API key |
| OpenStreetMap Nominatim | [nominatim.org](https://nominatim.org/) (via [geopy](https://github.com/geopy/geopy)) | Turns guessed coordinates into place names in `src/demo.py` |
| Esri World Light Gray Canvas | [World_Light_Gray_Base](https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer) | Fallback background map in `plot_maps.py` when no CARTO key is set |
| Haversine formula and Wilson score interval | standard formulas | Implemented in `src/geo_utils.py` |
| Python libraries | see `requirements.txt` | PyTorch, Transformers, Pillow, pandas, GeoPandas, Shapely, matplotlib |
| Photos | our own | All 375 photos were taken by team members. No external image dataset was used |
| Slide 12 reference images (Paris Las Vegas, Amsterdam Schiphol) | [Las Vegas Paris Hotel](https://stock.adobe.com/images/Paris-hotel-complex-in-The-Strip-in-Las-Vegas%2C-NV/2028942834) [Schiphol](https://velvetescape.com/wp-content/uploads/2011/10/IMG_7684-640x481.jpeg)| Shown next to our photos for comparison; not used in any experiment. 

**AI tools.** Claude (Anthropic) wrote the following files by porting our original notebooks and scripts into standalone command-line scripts: `src/geo_utils.py`, `src/run_geoclip.py`, `src/evaluate.py`, `src/plot_maps.py`, `src/northeast.py`, `src/failure_analysis.py`, `src/sort_images.py`, `src/demo.py`. It also drafted this README and `requirements.txt`. The experiment logic in those scripts comes from `src/original_colab/`. 

## 4. Setup and experiments

### Setup (from a fresh clone)

You need **Python 3.12 or 3.13**; older versions can't install the pinned packages. The `python3` that ships with macOS is 3.9, so on a Mac install Python 3.12 from [python.org](https://www.python.org/downloads/) first. Macs need Apple silicon and macOS 14 or newer (PyTorch publishes no wheels for Intel Macs or older macOS); otherwise use Google Colab.

```bash
git clone https://github.com/zackroyd/CS117-Final-Project.git
cd CS117-Final-Project
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from the repository root with the virtual environment active.

**Data.** Experiments 2 to 5 need only `results/geoclip_predictions.json`, which is committed, so they run right after setup. Experiment 1 needs the photos:

- **Full photo set** (375 photos): download from **https://drive.google.com/drive/folders/18aACI6Fhxn9Ey55LUI7ACNwVAsjmYXYp?usp=sharing (need UCI login)**, then unzip so the folders sit at `data/images/Highly Distinctive/`, `data/images/Medium Distinctive/` and `data/images/Low Distinctive/`.
- **Sample** (for the quick version): already in `data/sample/`.

The first GeoCLIP run downloads the CLIP backbone (about 1.7 GB) from Hugging Face.

### Experiments

| # | Experiment | Command | Time |
|---|---|---|---|
| 1 | Run GeoCLIP on all photos (full) | `python src/run_geoclip.py` | Long on a CPU (one GeoCLIP pass per photo); minutes on a GPU |
| 1q | **Quick version** of 1, on the sample photos | `python src/run_geoclip.py --images data/sample --out results/quick/geoclip_predictions_sample.json` then `python src/evaluate.py --predictions results/quick/geoclip_predictions_sample.json --out results/quick/accuracy_sample.json --fig results/quick/accuracy_sample.png` | A few minutes, plus the one-time model download |
| 2 | Accuracy per category | `python src/evaluate.py` | Seconds |
| 3 | Maps (needs internet for map tiles; see the note below on the CARTO key) | `python src/plot_maps.py` | Under a minute |
| 4 | Northeast anomaly | `python src/northeast.py` | Seconds |
| 5 | Where it fails | `python src/failure_analysis.py` | Seconds |

The quick version (1q) checks that the GeoCLIP pipeline runs end to end on a few photos. It reproduces the format of `results/geoclip_predictions.json` and an accuracy for those photos, not the full-set numbers.

Experiment 1 writes `results/geoclip_predictions.json`, which Experiments 2 to 5 read. The committed copy comes from our original Colab GPU run, so its `file_path` fields still show Google Drive paths; the scripts only use the category folder name in each path. Experiments 2 to 5 accept `--predictions <file>` to analyze a different run. **Map backgrounds (Experiment 3).** Our slides use CARTO basemaps, which need a free API key from [carto.com/basemaps/apikey](https://carto.com/basemaps/apikey). To use one, run `cp .env.example .env` and paste your key into `.env`; that file is git-ignored, so the key is never committed. Without a key, `plot_maps.py` uses Esri's light gray basemap, which needs no key; the plotted points are identical. `plot_maps.py --no-basemap` draws the same points without downloading any tiles.

### Demo: try GeoCLIP on any photo

This is not one of the reported results; it's for trying the model on new photos.

```bash
python src/demo.py path/to/photo.jpg               # one photo
python src/demo.py data/sample/HighDistinctive.jpg data/sample/LowDistinctive.jpg data/sample/MediumDistinctive.jpg    # runs all three provided sample images, and computes accuracy based on our pipeline (if one of any of the top 5 predictions is within 5 miles)
```

It prints GeoCLIP's top-5 guesses with place names and Google Maps links. If the photo has GPS in its EXIF metadata, it also prints each guess's distance from the true location and whether the photo counts as correct under our 5-mile rule. The figure is saved to `results/demo/<photo name>_demo.png`; that folder is git-ignored because it shows your photos. Use `.jpg`, `.jpeg` or `.png` files; convert iPhone `.heic` photos to JPEG first. Add `--no-names` to skip the place-name lookup.

## 5. Results

Slide numbers refer to our final presentation deck. Every result below is backed by a file in `results/`.

| Result (slide) | Produced by | Saved output |
|---|---|---|
| 375 photos, 371 with GPS data (slide 3) | Experiment 1: `python src/run_geoclip.py` | `results/geoclip_predictions_run_summary.json` |
| GeoCLIP's top-5 guesses for all 371 photos (input to every result below) | Experiment 1: `python src/run_geoclip.py` | `results/geoclip_predictions.json` |
| Baseline accuracy 54.72% (203/371) (slides 3, 5) | Experiment 2: `python src/evaluate.py` | `results/accuracy.json` |
| Highly 89.09% (98/110), Medium 57.72% (71/123), Low 24.64% (34/138) and the bar chart (slide 5) | Experiment 2: `python src/evaluate.py` | `results/accuracy.json`, `results/figs/accuracy_by_category.png` |
| Global map, correct predictions (slide 6) | Experiment 3: `python src/plot_maps.py` | `results/figs/map_global_within_5mi.png` |
| Global map, incorrect predictions (slide 7) | Experiment 3: `python src/plot_maps.py` | `results/figs/map_global_outside_5mi.png` |
| Northeast US: 9/110 Highly, 7/123 Medium, 1/138 Low = 17 photos (slide 8) | Experiment 4: `python src/northeast.py` | `results/northeast.json` |
| Northeast photos were all guessed correctly, including the two shown (slide 9) | Experiment 4: `python src/northeast.py` | `results/northeast.json` (`images`, each with `correct`) |
| SoCal map, correct predictions (slide 10) | Experiment 3: `python src/plot_maps.py` | `results/figs/map_socal_within_5mi.png` |
| SoCal map, incorrect predictions (slide 11) | Experiment 3: `python src/plot_maps.py` | `results/figs/map_socal_outside_5mi.png` |
| Eiffel Tower photo: all 5 guesses at Paris Las Vegas, 5,427 mi off (slide 12) | Experiment 5: `python src/failure_analysis.py` | `results/failure_analysis.json` → `eiffel_tower_to_las_vegas` |
| Lahore airport photo: top guess Amsterdam Schiphol, 3,696 mi off (slide 12) | Experiment 5: `python src/failure_analysis.py` | `results/failure_analysis.json` → `lahore_airport_to_schiphol` |
| Irvine area: 3 of 31 correct; top guess of the 28 misses was San Diego 11 times, Bay Area 7 times (slide 12) | Experiment 5: `python src/failure_analysis.py` | `results/failure_analysis.json` → `irvine_area` |
| 57 of 138 Low photos from SoCal, 5 correct; Low accuracy outside SoCal 35.8% (slide 13) | Experiment 5: `python src/failure_analysis.py` | `results/failure_analysis.json` → `low_category_location_skew` |
| 371 photos come from 224 distinct locations (slide 13) | Experiment 5: `python src/failure_analysis.py` | `results/failure_analysis.json` → `distinct_locations` |
| Low accuracy 24.6% at 5 mi vs 47.1% at 25 mi (slide 13) | Experiment 5: `python src/failure_analysis.py` | `results/failure_analysis.json` → `accuracy_by_cutoff_miles` |
| 95% Wilson CIs: Highly 82–94%, Medium 49–66%, Low 18–32% (slide 13) | Experiment 5: `python src/failure_analysis.py` | `results/failure_analysis.json` → `wilson_95_ci` |
| Sample predictions: all 12 Highly Distinctive misses | Experiment 5: `python src/failure_analysis.py` | `results/highly_distinctive_failures.csv` |
| Quick version on sample photos | Experiment 1q (see table above) | `results/quick/` |

**Definitions used on slides 12–13** (also in `src/geo_utils.py`): "Irvine area" is within 6 miles of Irvine city center; "SoCal" is the box 32.5–34.8°N, 116–121°W (the same box as the SoCal maps); "San Diego" is San Diego County, including Carlsbad and Oceanside; "distinct locations" counts GPS points rounded to 2 decimal places (cells about 1 km wide).

**Limitations.** One person labeled each photo, and we never checked whether teammates would agree. Many photos were taken at the same spot, so they are not independent. The Low category is concentrated in Southern California, where GeoCLIP does poorly regardless of category.
