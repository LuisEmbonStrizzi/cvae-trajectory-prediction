# Data setup

This project uses the **rounD dataset** (drone recordings over three German roundabouts, RWTH Aachen / leveLXdata). Its license is non-commercial and access is granted **per user upon request** — that's why no data is included in this repository, raw or derived.

1. Request access at <https://www.round-dataset.com/> (academic/non-commercial form).
2. Once you receive the download, place (or symlink) it here:

```
data/
└── raw/            -> your rounD download (data/ and maps/ folders)
```

3. The pipeline notebook (`notebooks/01_pipeline_datos.ipynb`) builds the processed caches
   (`data/processed/*.npz`) from `raw/` automatically. Everything under `data/` is
   git-ignored.
