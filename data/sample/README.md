# Sample photos for the quick version

`src/run_geoclip.py --images data/sample ...` runs GeoCLIP on the photos in this folder.
Photos go in the same three category subfolders as the full set:

```
data/sample/
├── Highly Distinctive/
├── Medium Distinctive/
└── Low Distinctive/
```

Each photo must keep its EXIF GPS metadata, which holds its true location.
See "Setup and experiments" in the top-level README for the commands.
