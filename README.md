# CryoGuard-PK

**DL + satellite glacier-collapse / slope-anomaly screening prototype — Shisper–Hunza AOI (Gilgit-Baltistan, Pakistan).**

> Seeing the slope before it fails. · *Research prototype — screening only, not an official warning.*
> Every output is an **uncalibrated anomaly score**, never a probability of failure, and always requires expert review.

A single **offline HTML dashboard** (`outputs/dashboard/index.html`, ~5.9 MB, no build tooling and no internet needed at runtime) that screens a 3133 × 934 cell (10 m) grid over the study area with four models and presents them side by side.

---

## What it does

| Track | Evidence | Source |
|---|---|---|
| **Lake** | water surfaces (NDWI) & ice/snow (NDSI), 7 season-matched annual epochs 2020–2026 | Sentinel-2 L2A (Planetary Computer STAC) |
| **Slope** | ΔVV / ΔVH backscatter hotspots 2020 → 2022 | Sentinel-1 GRD (**screening only** — no InSAR, no coherence) |
| **Climate** | temperature / precipitation / snowfall, 83 months + 7 years | ERA5 via Open-Meteo (**context only — never enters scoring**) |

### Models (all unsupervised — no labels)

| Model | Description |
|---|---|
| **IsolationForest** | scikit-learn, 200 trees, seed 42, 150 k stratified pixels |
| **CNN Autoencoder** | 16-channel 32×32 patch autoencoder, 8 000 patches, 15 epochs |
| **Deep CNN** *(live)* | convolutional autoencoder **implemented from scratch in NumPy** (im2col conv, max-pool, nearest upsample, ReLU, MSE, Adam) — 17 693 params, 2.6 M MACs/forward, trained unsupervised on 8 000 stable cells. Its weights ship inside the page and the **forward pass is replayed live in the browser on every map click** (verified against finite differences, `--check`, worst rel. error 1.5 × 10⁻⁸) |
| **Ensemble** | pixel-wise mean(IsolationForest, CNN AE, Deep CNN) |

Thresholds are transparent quantiles (p70 / p90 / p99) per model, adjustable live in **Settings**; categories are research bins — **Baseline / Watch / Elevated / Urgent Review** — not official hazard levels.

**Agreement:** IF ↔ AE Spearman ρ = 0.28, top-1 % Jaccard = 0.015 · Deep CNN ↔ IF ρ = 0.32, Jaccard = 0.052 (genuine model uncertainty → review lists need expert eyes).

---

## Dashboard (9 views, one screen @ 1920×1080 / 150 % ≈ 1280×610 CSS px)

Overview · Monitoring Map · Lake Change · Slope & Ice · Risk Review · Analytics · Data Catalog · Reports · Settings

- Real slippy maps (Leaflet 1.9.4 + Esri tiles) with zoom/pan anywhere.
- Evidence layers are georectified PNGs that cross-fade in a time-lapse (year + month filters, Play / Prev / Next, Extent vs Change).
- **Click any pixel** → live prediction card: four model scores + categories, feature values, coordinates, and the deep-CNN forward-pass timing/MACs with a Δ-vs-embedded-grid badge.
- “Re-run Prediction” scans all four embedded grids in the browser (731 789 cells, ≈35 ms).
- CSV / JSON exports, sortable review table, live threshold sliders.

Deep link to a view: `index.html?view=analytics` (or `#analytics`).

---

## Run it

```powershell
# 1. serve the already-built dashboard (no internet needed for the app itself)
python -m http.server 8899 --bind 127.0.0.1 --directory outputs/dashboard
#    open http://127.0.0.1:8899/index.html  in Chrome at 1920x1080 @150%
```

```powershell
# 2. rebuild everything from processed data (see docs/ for the full pipeline)
python scripts\16_train_deep_cnn.py --check     # gradient verification
python scripts\16_train_deep_cnn.py             # train + score + export deep-CNN weights
python scripts\11_prep_v3_data.py               # payload  (4.91 MB)
python scripts\12_build_dashboard_v3.py         # single-file index.html
```

Pipeline order and every script are documented in **[`docs/CryoGuard-PK_Documentation.md`](docs/CryoGuard-PK_Documentation.md)** — data sources, fetching, CRS, resolutions, quality flags, model definitions, artefacts and disclaimers.

---

## Repository layout

```
scripts/    01–16 pipeline + _v3_* view/JS/CSS parts used by the builder
docs/       full documentation
outputs/    dashboard/index.html (the app), maps, metrics CSVs
models/     trained deep-CNN weights (npz; weights JSON is embedded in the payload)
data/       raw & processed satellite data — NOT in git (see .gitignore)
notebooks/  exploration notebooks
```

**Data note:** `data/` (~1 GB of Sentinel-1/2 archives, DEM stacks and intermediate grids) is excluded from git because of GitHub's 100 MB per-file limit; regenerate it with the scripts in `scripts/` (steps 01–15) or from the source archives listed in the documentation.

---

*Prototype for the CryoGuard-PK proposal (Sec. 7.3 / 8.2). S1 GRD backscatter is used for screening only; ERA5 is context only; anomaly scores are not calibrated probabilities of failure.*
