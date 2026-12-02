"""Data labeling tool: shows each photo and moves it into a category folder.

Keys:  q = Highly Distinctive   w = Medium Distinctive   e = Low Distinctive   m = quit

    python src/sort_images.py --unsorted data/unsorted --out data/images

This is how our 375 photos were sorted (labels are one person's judgment; see the
README). It is a labeling step, not an experiment, and isn't needed to reproduce results.

Modified from src/original_colab/ImageSorter/imagesorter.py: key presses are read
through matplotlib instead of the `keyboard` package (which needs admin rights on
macOS), category folders are created automatically, and a name clash skips the
photo instead of deleting it.
"""
import argparse
from pathlib import Path

KEYS = {"q": "Highly Distinctive", "w": "Medium Distinctive", "e": "Low Distinctive"}
QUIT_KEY = "m"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unsorted", required=True, type=Path, help="folder of photos to sort")
    parser.add_argument("--out", required=True, type=Path, help="where the three category folders go")
    args = parser.parse_args()

    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    for cat in KEYS.values():
        (args.out / cat).mkdir(parents=True, exist_ok=True)
    photos = sorted(p for p in args.unsorted.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    print(f"{len(photos)} photos to sort. Keys: q=Highly, w=Medium, e=Low, m=quit")

    for i, photo in enumerate(photos, 1):
        choice = {}
        fig, ax = plt.subplots()
        ax.imshow(mpimg.imread(photo))
        ax.axis("off")
        ax.set_title(f"{i}/{len(photos)}  {photo.name}")

        def on_key(event):
            if event.key in KEYS or event.key == QUIT_KEY:
                choice["key"] = event.key
                plt.close(fig)

        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show()  # blocks until the window is closed

        key = choice.get("key")
        if key == QUIT_KEY:
            print("Quit.")
            return
        if key is None:
            print(f"Skipped {photo.name} (window closed without a key)")
            continue
        target = args.out / KEYS[key] / photo.name
        if target.exists():
            print(f"Skipped {photo.name}: already exists in {KEYS[key]}")
            continue
        photo.rename(target)


if __name__ == "__main__":
    main()
