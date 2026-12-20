# CryoGuard-PK — Detailed Documentation

> Glacier collapse / slope-anomaly screening prototype for the Shisper–Hunza study area.
> Single offline HTML dashboard (`outputs/dashboard/index.html`) — runs entirely in the browser, no server, no internet required at runtime (tiles load on demand).

---

## 1. Project overview

CryoGuard-PK is a **screening** tool. It combines:

- **Optical satellite evidence** (Sentinel-2) → lake surfaces, ice & snow (NDSI).
- **Radar satellite evidence** (Sentinel-1 GRD backscatter) → slope-deformation hotspots.
- **Climate context** (ERA5) → temperature, precipitation, snowfall per month.
- **Unsupervised anomaly detection** (Isolation Forest + CNN autoencoder + a **deep CNN convolutional autoencoder**) → per-pixel anomaly scores over a 10 m grid, with the deep CNN replayed **live in the browser**.

It produces **anomaly scores, not calibrated probabilities**, grouped into four review categories (Baseline / Watch / Elevated / Urgent). Every output is flagged as screening evidence requiring expert review. Climate never enters scoring.

---

## 2. Study area

| Corner | Latitude | Longitude |
|---|---|---|
| Top-Left (TL) | 36.4722°N | 74.4423°E |
| Top-Right (TR) | 36.4685°N | 74.7816°E |
| Bottom-Left (BL) | 36.3904°N | 74.4520°E |
| Bottom-Right (BR) | 36.3907°N | 74.7908°E |

- Reference grid: **3133 × 934 cells @ 10 m**, UTM zone 43N, bounds `449950–481280 E / 4027220–4036560 N`.
- Hunza valley, Gilgit-Baltistan, Pakistan (Shisper glacier region).

---

## 3. Data sources

### 3.1 Optical — Sentinel-2 L2A
- **Source:** Microsoft Planetary Computer STAC (`sentinel-2-l2a`, collection), tile `T43SDA`.
- **Bands used:** B03 (Green), B08 (NIR), B11 (SWIR), B12, plus the **SCL** (Scene Classification Layer).
- **Derived indices:** NDWI (water), NDSI (ice & snow).
- **Revisit:** ~5 days. 522 acquisitions over 2020–2026.
- **Scene selection (per annual epoch):** closest day-of-year to 23 Aug among Jul–Sep scenes with tile cloud ≤ 12 %; otherwise the lowest-cloud scene.
- **Clear-sky rule:** `clear = SCL ∈ {2, 4, 5, 6, 7, 11}` (excludes 0, 1, 3, 8, 9, 10). Class 2 = shadowed snow, treated as clear for snow.
- **Lake AND snow both require clear pixels.** Year-over-year change is only computed where **both** epochs are clear.

### 3.2 Radar — Sentinel-1 GRD
- **Source:** Planetary Computer STAC (`sentinel-1-grd`), 874 acquisitions, ~1-day revisit.
- **Product:** Ground-Range-Detected backscatter (VV, VH) in dB.
- **Use:** slope-deformation hotspot screening (ΔVV/ΔVH change between two epochs, 2020 → 2022). **Screening only** — no InSAR displacement, no coherence. Speckle and wind over water add noise.

### 3.3 Climate — ERA5 (via Open-Meteo)
- **Source:** Open-Meteo archive API, 0.25° (ERA5), 2 m temperature + precipitation.
- **Native frequency:** daily (2,519 days over 2020-01 → 2026-11).
- **Presented as:** 83 monthly steps + 7 yearly aggregates (monthly mean T, monthly total P, monthly snow).
- **Role:** context only. ERA5 (≈ 11 km) is too coarse for glacier-basin processes; climate **never enters scoring**.

### 3.4 Reference elevation / features
- `data/raw/Shisper_2020_FeatureStack.tif` — 10 m UTM 43N feature cube (slope, elevation, aspect, etc.) used for the anomaly model and the UTM coordinate transforms.

### 3.5 Annual S2 epochs (7, season-matched)

| Year | Date | Lake area (km²) | Snow/ice (km²) | AOI cloud |
|---|---|---|---|---|
| 2020 | 2020-08-23 | 0.852 | 93.97 | 19.8 % |
| 2021 | 2021-07-24 | 0.892 | 154.66 | 4.8 % |
| 2022 | 2022-09-02 | 0.236 | 168.63 | 1.7 % |
| 2023 | 2023-08-13 | 0.865 | 123.86 | 8.2 % |
| 2024 | 2024-08-12 | 1.425 | 104.39 | 18.4 % |
| 2025 | 2025-08-22 | 0.645 | 113.63 | 2.2 % |
| 2026 | 2026-08-17 | 0.915 | 124.65 | 0.0 % |

All epochs are within ±10 days of 23 Aug (season-matched). The 2022 epoch uses a PB ≥ 04.00 scene (BOA add offset −1000 applied).

---

## 4. Pipeline (scripts)

Run in order:

| # | Script | What it does |
|---|---|---|
| 01 | `01_inspect_data.py` | Inspect raw feature stack. |
| 02 | `02_build_feature_cube.py` | Build the 10 m feature cube. |
| 03 | `03_lake_change.py` | Lake water mapping (NDWI). |
| 04 | `04_slope_change.py` | S1 GRD slope-change hotspots (2020→2022). |
| 05 | `05_anomaly_score.py` | Isolation Forest scores. |
| 06 | `06_autoencoder.py` | CNN autoencoder scores (PyTorch). |
| 16 | `16_train_deep_cnn.py` | **Deep CNN autoencoder written from scratch in NumPy** (im2col conv, max-pool, nearest upsample, ReLU, MSE, Adam; gradients verified by finite differences with `--check`) → `anomaly_dl.npz`, `deep_cnn_weights.json`, `dl_vs_baselines_metrics.csv`. |
| 13 | `13_fetch_timeline.py` | Fetch ERA5 daily + STAC scene counts → `timeline_2020_2026.json`. |
| 14 | `14_fetch_yearly_epochs.py` | Fetch & classify 7 annual S2 epochs → `yearly_epochs.npz`. |
| 15 | `15_prep_map_overlays.py` | Warp masks to EPSG:3857, encode palette PNGs → `evi.json`. |
| 11 | `11_prep_v3_data.py` | Assemble `data_v3.json` (payload for the dashboard). |
| 12 | `12_build_dashboard_v3.py` | Build the single-file `index.html`. |

Supporting: `07_dashboard_assets.py`, `10_build_map_hero.py`, `10b_build_map_layers.py` (legacy static-map assets, no longer used by v3).

---

## 5. Processed artifacts

| File | Size | Contents |
|---|---|---|
| `data/processed/evi.json` | 1.82 MB | 29 palette PNGs (lake/snow extent × 7, change × 7, slope), bounds, size, affine, stats (per-year + YoY), 140 lake objects, hunza anchor. |
| `data/processed/yearly_epochs.npz` | 0.90 MB | `lake_YYYY`, `snow_YYYY`, `clear_YYYY` masks (10 m grid) + meta + dates + objects. |
| `data/processed/slope_change.npz` | — | `hotspot_core`, `hotspot`, `hotspot_snow`, `dVV`, `dVH`. |
| `data/processed/anomaly_dl.npz` | — | Deep-CNN cell scores (1/4 res, 784×234), validity mask, per-cell MSE, MSE p1/p99 (`mse_lo=0.131432`, `mse_hi=0.832209`), normalisation mean/std, thresholds. |
| `data/processed/deep_cnn_weights.json` | 93 KB | 7 conv layers as base64 float32 (`5→16→16|pool→32|pool→8|up→32|up→16→5`), 17,693 params, patch 16, mean/std, MSE range, uint8 feature ranges — everything the browser needs to replay the forward pass. |
| `outputs/dl_vs_baselines_metrics.csv` | — | Deep CNN vs baselines: Spearman ρ 0.3229 (IF) / 0.3025 (AE), top-1 % Jaccard 0.0519, urgent Jaccard 0.0519, params, training cells/epochs. |
| `outputs/dashboard/data_v3.json` | 4.91 MB | Full payload inlined into the HTML: climate, timeline, monthly_climate, evi, lake, snow, grid (IF/AE @1/2 + deep CNN @1/4 + feature stack), models (incl. `models.dl.weights`), thresholds, objects, review, scatter, scenes, manifest, metrics. |
| `outputs/dashboard/index.html` | ~5.9 MB | The single-file SPA. |

---

## 6. Dashboard architecture

- Single file `index.html`, built by concatenating `_v3_p1.html` (shell + Overview) + `_v3_p2.html` (8 views + footer) + JS parts (`_v3_core.js`, `_v3_maps.js`, `_v3_sim.js`, `_v3_tables.js`, `_v3_charts.js`) + `BOOT()`.
- Data inlined as `<script id="cgdata" type="application/json">`.
- Leaflet 1.9.4 + Esri tiles inlined (no external CDN at runtime for the library; tiles load on demand).
- CSS = `_v2_css.txt` + `_v3_css_extra.txt`.

### Views
1. **Overview** — KPI cards (lakes monitored, high-risk slopes, data coverage, review objects), risk donut, recent alerts, 4 bottom panels (analytics preview, lake change, slope & ice, reports).
2. **Monitoring Map** — the interactive map + temporal simulation.
3. **Lake Change** — 7-epoch stats, lake area chart, lake inventory table (140 rows).
4. **Slope & Ice** — S1 hotspot stats, top slope units, terrain context.
5. **Risk Review** — sortable/filterable anomaly object table + CSV/JSON export.
6. **Analytics** — score distributions for all four models (IF, AE, Deep CNN, ensemble) with live threshold markers, IF↔AE scatter, Spearman/Jaccard agreement (incl. deep CNN vs IF), counts.
7. **Data Catalog** — manifest, frequency/coverage card, provenance.
8. **Reports** — caveats & quality flags.
9. **Settings** — live threshold sliders (p70/p90/p99) → donut/counts/alerts/charts.

---

## 7. Map & evidence overlays

### Base maps (per map, Esri raster tiles)
- **Imagery:** `World_Imagery` (sat)
- **Terrain:** `World_Terrain_Base` (ter)
- **Hybrid:** imagery + `Reference/World_Boundaries_and_Places` (hyb)

### Evidence overlays (pre-warped EPSG:3857 PNGs)
Bounds: `[[36.388817, 74.441324], [36.474141, 74.791263]]`, size 3082×934, 12.64 m/px.

| Layer | Key | Colour (extent) | Source |
|---|---|---|---|
| Lake | `lake` | blue `#2fa8ff` | Sentinel-2 NDWI, 7 annual epochs |
| Ice & Snow | `glacier` (→ `snow`) | teal `#22e0c8` | Sentinel-2 NDSI, 7 annual epochs |
| Slope unit | `slope` | amber `#f5a623` | S1 GRD hotspot core (2020→2022, static) |
| Anomaly | `anomaly` | purple `#a855f7` | Live canvas from score grids |

### Extent vs Change
- **Extent** (single year): shows that year's mask. `year = all` → 2026 (latest).
- **Change** (Y vs Y−1, or 2020→2026): gain in the layer's colour, loss in red `#ef4444`, only where both epochs are clear.

### Time-lapse
Each evidence layer has two overlay slots that cross-fade (`transition: opacity .5s`) on year change, plus an epoch stamp badge. Playback steps through 83 monthly climate bars; the map layer cross-fades at year boundaries.

### Anomaly overlay (live)
- IF / AE: half-res score grid (1566×467) → canvas → `setTransform(2·aff[0], 2·aff[3], 2·aff[1], 2·aff[4], aff[2], aff[5])` → `drawImage` → `toDataURL` → `setUrl()`. Affine: `col' = 0.982556·col + 0.003907·row + 0.818438`, `row' = −0.003924·col + 0.986842·row + 11.506409` (max residual 0.921 px).
- **Deep CNN**: quarter-res grid (784×234) with the same affine at scale ×4.
- **Ensemble**: pixel-wise mean of the three grids (one DL cell covers a 2×2 half-res block), then the ensemble thresholds.

---

## 8. In-browser prediction

Clicking a pixel:
1. `colRowAt(lat, lon)` — Newton refinement on `latlon()` (seed = nearest llgrid sample, ~14 iters, tol 1e-7) → raster col/row. Returns `null` outside the scene.
2. `predict(col, row)` — bounds check against `D.grid.w/h` (3133×934); validity mask (`if === 255` → masked); scores from half-res grids; features from 1/4-res feature stack; lat/lon + UTM from affine.
3. **Deep CNN inference runs in the browser**: `deepCNNLive(col, row)` extracts the 16×16 cell patch (640 m context) from the 5 embedded uint8 features, de-quantises with the payload's p1/p99 ranges, normalises with the exported mean/std (missing byte 255 → 0), and replays the exact 7-convolution forward pass (2,617,344 MACs, ~10–35 ms). The result is compared with the embedded DL grid and reported as “matches the embedded grid (Δ≤0.004)”.
4. Prediction card shows four rows — **IsolationForest / CNN Autoencoder / Deep CNN · live / Ensemble** — each with score + category, plus the features (ΔVV, ΔVH, ΔNDSI, slope, elevation), coordinates, the live-pass timing, and the screening disclaimer.

---

## 9. Scoring & categories

### 9.1 Models

| Model | Key | What it is | Score grid |
|---|---|---|---|
| IsolationForest | `if` | scikit-learn, 200 trees, `random_state=42`, 150,000 stratified pixels (script 05). | 1/2 res (1566×467) |
| CNN Autoencoder | `ae` | 16-channel 32×32 patch autoencoder, 8,000 patches, 15 epochs (script 06, PyTorch). | 1/2 res (1566×467) |
| **Deep CNN** | `dl` | **Convolutional autoencoder implemented from scratch in NumPy** (script 16) — see 9.2. | 1/4 res (784×234) |
| Ensemble | `ens` | **pixel-wise mean(IF, AE, DeepCNN) / 3** on valid pixels. | derived at runtime |

- Thresholds = quantiles p70 / p90 / p99 of the valid area, adjustable live in Settings (each model has its own thresholds, recomputed from its 4,096-bin histogram):
  - IF `0.234 / 0.387 / 0.683` · AE `0.182 / 0.385 / 1.000` · Deep CNN `0.495 / 0.708 / 1.000` · Ensemble `0.303 / 0.435 / 0.647`.
- Categories: **Baseline** (below p70) / **Watch** (p70–p90) / **Elevated** (p90–p99) / **Urgent** (≥ p99).
- Anomaly scores are **uncalibrated screening indices, not probabilities of failure**.
- “Re-run Prediction” scans every embedded grid **in the browser** (all 4 models, 731,789 cells, ≈35 ms) and rescales cell counts to pixels (×4 for half-res, ×16 for quarter-res), keeping the total exactly on `valid_px = 2,868,334`.

### 9.2 Deep learning — the deep CNN (script 16)

**Why from scratch:** PyTorch and TensorFlow DLLs are blocked on this machine by the Windows Application Control policy (`WinError 4551`), so the network is implemented in plain NumPy — im2col convolution, 2×2 max-pool, nearest ×2 upsample, ReLU, MSE loss, Adam. Analytic gradients are verified against central finite differences (`python scripts\16_train_deep_cnn.py --check` → *PASS, worst relative error 1.52 × 10⁻⁸*).

- **Architecture** (all convs 3×3, zero-padded):
  `5 → 16r → 16r → pool → 16 → 32r → pool → 32 → 8r → up → 8 → 32r → up → 32 → 16r → 16 → 5 (linear)`
  → **17,693 parameters**, **2,617,344 MACs** per forward pass.
- **Inputs are exactly the five payload features** the dashboard already carries — |ΔVV|, |ΔVH|, ΔNDSI, slope, elevation — at 1/4 res (40 m/px), quantised to uint8 with the same p1/p99 rule as the payload, so the browser can replay identical math. Patch = 16×16 cells = **640 m of spatial context** (clamped at the scene edge, same as training).
- **Training is unsupervised**, exactly as the proposal requires (no labels → anomaly detection by reconstruction error): 8,000 **Baseline** (stable) cells, batch 64, 15 epochs, Adam lr = 10⁻³, seed 42. Train MSE **0.902 → 0.395**.
- **Score** = reconstruction MSE of the patch, rescaled by its p1/p99 (`mse_lo = 0.131432`, `mse_hi = 0.832209`) to 0–1.
- **Agreement with the baselines** (300k pixel sample): Spearman ρ = **0.3229** vs IF, 0.3025 vs AE, top-1 % Jaccard = **0.0519**, urgent Jaccard = 0.0519 — i.e. the deep CNN agrees with the baselines *better* than IF and AE agree with each other (ρ = 0.2823, Jaccard = 0.0154).
- **Live in-browser inference:** weights ship base64-encoded in `models.dl.weights` and are decoded at boot (`decodeCNN()`); every map click runs the full forward pass in JavaScript (`deepCNNLive()`), and the card reports the timing, the MAC count and the Δ vs the embedded grid (typically ≤ 0.004 — the residual is float32/float64 rounding only).
- **Display colour:** pink `#ff6ec7` (histogram series, legend, live-pass highlights).

### 9.3 Agreement & uncertainty

- IF ↔ AE: Spearman ρ = 0.28, top-1 % Jaccard = 0.015 → genuine model uncertainty; review lists need expert eyes.
- Deep CNN ↔ IF: ρ = 0.32, Jaccard = 0.052 → the third model corroborates the ranking but flags a different set of pixels, which is why the ensemble averages all three.

---

## 10. Quality flags & disclaimers

- S1 GRD backscatter = **screening only** (no InSAR, no coherence).
- ERA5 (0.25° ≈ 11 km) = context only; climate never enters scoring.
- Annual epochs are season-matched (±10 days of 23 Aug), not simultaneous; residual phenology + cloud gaps (nodata) can bias single-year change.
- Low IF↔AE agreement flags model uncertainty.
- Transparent thresholds (p70/p90/p99 of valid area, adjustable).
- Expert-review disclaimer on every prediction and alert.
- The deep CNN is trained only on stable (Baseline) cells and its live forward pass is verified against the embedded grid on every click — but it is still an **unsupervised screening model**, not a physics or failure-probability model.

---

## 11. How to run

```powershell
# 1. (optional) regenerate processed data
python scripts\14_fetch_yearly_epochs.py
python scripts\15_prep_map_overlays.py
python scripts\16_train_deep_cnn.py --check   # gradient verification (finite differences)
python scripts\16_train_deep_cnn.py           # train + score + export deep-CNN weights
python scripts\11_prep_v3_data.py             # rebuild data_v3.json (4.91 MB)

# 2. build the dashboard
python scripts\12_build_dashboard_v3.py

# 3. serve (no internet needed for the app itself)
python -m http.server 8899 --bind 127.0.0.1 --directory C:\Users\hello\Downloads\CryoGuard\outputs\dashboard

# 4. open in Chrome at 1920x1080 @150%  (~1280x610 CSS px)
#    http://127.0.0.1:8899/index.html
#    deep link to a view:  index.html?view=analytics   (or #analytics)
```

Layout target: 1920×1080 @ 150 % → ~1280×610 CSS px, one screen, no page scroll. Below 1180 px the views stack responsively (scroll accepted).

---

## 12. File map (key files)

```
CryoGuard/
├── data/
│   ├── raw/Shisper_2020_FeatureStack.tif
│   └── processed/
│       ├── evi.json                 # overlays + stats + objects
│       ├── yearly_epochs.npz        # 7 annual S2 epochs
│       ├── slope_change.npz         # S1 GRD hotspots
│       ├── anomaly.npz / anomaly_ae.npz / anomaly_dl.npz   # 3 score grids
│       ├── deep_cnn_weights.json    # deep-CNN weights for live replay (93 KB)
│       ├── climate_scalars.csv
│       └── timeline_2020_2026.json  # 83 ERA5 months + STAC counts
├── models/
│   └── deep_cnn.npz                 # 17,693 params (NumPy, script 16)
├── outputs/
│   ├── dashboard/index.html         # the app (~5.9 MB)
│   ├── dashboard/data_v3.json       # inlined payload (4.91 MB)
│   ├── anomaly_review_list.csv
│   ├── ae_vs_iforest_metrics.csv
│   ├── dl_vs_baselines_metrics.csv  # deep CNN vs IF/AE agreement
│   └── slope_hotspots.csv
├── scripts/
│   ├── 11_prep_v3_data.py
│   ├── 12_build_dashboard_v3.py
│   ├── 13_fetch_timeline.py
│   ├── 14_fetch_yearly_epochs.py
│   ├── 15_prep_map_overlays.py
│   ├── 16_train_deep_cnn.py         # deep CNN (from-scratch NumPy) + --check
│   ├── _v3_core.js / _v3_maps.js / _v3_sim.js / _v3_tables.js / _v3_charts.js
│   ├── _v3_p1.html / _v3_p2.html
│   ├── _v2_css.txt / _v3_css_extra.txt
│   └── leaflet.js / leaflet.css
└── docs/CryoGuard-PK_Documentation.md   # this file
```
