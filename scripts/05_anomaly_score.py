"""
CryoGuard-PK | Step 5: Anomaly Score + Research Risk Categories
----------------------------------------------------------------
Proposal Sec 7.3/7.4 ke mutabiq:
  - "one lightweight conventional baseline"  -> IsolationForest (unsupervised)
  - "anomaly score and evidence-ranked review list, not a calibrated
     failure probability"
  - Four research categories: Baseline / Watch / Elevated / Urgent Review
    ("These labels are not official hazard levels")

Features (multi-evidence, per pixel):
  |dVV|, |dVH|  : radar surface-change magnitude
  dNDSI         : snow/ice cover change
  slope         : terrain steepness (context)
  elevation     : altitude context

Thresholds (documented, transparent): score quantiles of the valid area
  Baseline      : < p70
  Watch         : p70 - p90
  Elevated      : p90 - p99
  Urgent Review : >= p99

Outputs:
  data/processed/anomaly.npz
  outputs/anomaly_review_list.csv
  outputs/maps/anomaly_risk_map.png
"""

from pathlib import Path

import csv
import numpy as np
import rasterio
from scipy import ndimage
from sklearn.ensemble import IsolationForest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------------- Config ----------------
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MAPS = ROOT / "outputs" / "maps"
MAPS.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42           # reproducibility
TRAIN_SAMPLE = 150_000      # IsolationForest training pixels
N_ESTIMATORS = 200
Q_WATCH, Q_ELEV, Q_URGENT = 70, 90, 99      # score quantiles
MIN_OBJECT_PX = 50          # 5000 m2 - review objects

FEATURES = ["abs_dVV", "abs_dVH", "dNDSI", "slope", "elevation"]

CATS = ["Baseline", "Watch", "Elevated", "Urgent Review"]
COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]   # green->red


def load_bands(year: str) -> dict:
    z = np.load(PROC / f"Shisper_{year}_Cube.npz", allow_pickle=True)
    bands = list(z["bands"])
    return {n: z["data"][bands.index(n)] for n in bands}


def main() -> None:
    print("=" * 78)
    print("CRYOGUARD-PK | ANOMALY SCORE + RISK CATEGORIES")
    print(f"Baseline: IsolationForest(n={N_ESTIMATORS}, seed={RANDOM_STATE})")
    print("Output = uncalibrated anomaly SCORE (NOT failure probability)")
    print("=" * 78)

    # ---------------- Features ----------------
    b20, b22 = load_bands("2020"), load_bands("2022")
    sc = np.load(PROC / "slope_change.npz")
    dVV, dVH, dNDSI = sc["dVV"], sc["dVH"], sc["dNDSI"]

    feature_stack = np.stack([
        np.abs(dVV),
        np.abs(dVH),
        dNDSI,
        b20["DEM_Slope"],
        b20["DEM_Elevation"],
    ]).astype("float32")

    valid = np.isfinite(feature_stack).all(axis=0) & sc["valid"]
    X = np.moveaxis(feature_stack[:, valid], 0, 1)   # (n_pixels, n_features)
    print(f"\nValid pixels: {X.shape[0]:,} ({X.shape[0] * 1e-4:.1f} km2) | "
          f"features: {FEATURES}")

    # ---------------- IsolationForest ----------------
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(X.shape[0], size=min(TRAIN_SAMPLE, X.shape[0]), replace=False)
    model = IsolationForest(n_estimators=N_ESTIMATORS, contamination="auto",
                            random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X[idx])

    # score all pixels (chunked to stay memory-friendly)
    raw = np.empty(X.shape[0], dtype="float32")
    for s in range(0, X.shape[0], 500_000):
        raw[s:s + 500_000] = -model.decision_function(X[s:s + 500_000])
    score01 = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)   # 0..1

    # ---------------- Categories (documented quantiles) ----------------
    t1, t2, t3 = np.percentile(score01, [Q_WATCH, Q_ELEV, Q_URGENT])
    cat = np.zeros(valid.shape, dtype="uint8")                    # 0 = outside
    cat[valid] = np.digitize(score01, [t1, t2, t3]) + 1           # 1..4

    print(f"\nThresholds (score quantiles): Watch>={t1:.3f} | "
          f"Elevated>={t2:.3f} | Urgent>={t3:.3f}")
    print("-" * 78)
    for i, name in enumerate(CATS, start=1):
        n = int((cat == i).sum())
        print(f"  {name:14s}: {n * 1e-4:8.2f} km2 ({100 * n / valid.sum():5.1f}%)")
    print("-" * 78)

    # ---------------- Review objects (top ranked areas) ----------------
    score_full = np.full(valid.shape, np.nan, dtype="float32")
    score_full[valid] = score01          # 1D -> full grid mapping
    prio = cat >= 3                                    # Elevated + Urgent
    lab, nobj = ndimage.label(prio)
    with rasterio.open(ROOT / "data" / "raw" / "Shisper_2020_FeatureStack.tif") as ref:
        transform = ref.transform

    rows = []
    if nobj:
        sizes = np.bincount(lab.ravel())
        objs = ndimage.find_objects(lab)
        for oid in np.argsort(sizes[1:])[::-1] + 1:
            sl = objs[oid - 1]
            if sl is None or sizes[oid] < MIN_OBJECT_PX:
                continue
            reg = lab[sl] == oid
            sc_reg = np.where(reg, score_full[sl], np.nan)
            best = np.unravel_index(np.nanargmax(sc_reg), sc_reg.shape)
            e, n_ = rasterio.transform.xy(transform, sl[0].start + best[0],
                                          sl[1].start + best[1])
            cat_max = int(np.nanmax(cat[sl][reg]))
            rows.append({
                "rank": len(rows) + 1,
                "category": CATS[cat_max - 1],
                "area_km2": round(float(sizes[oid] * 1e-4), 3),
                "max_score": round(float(np.nanmax(score_full[sl][reg])), 4),
                "mean_abs_dVV_dB": round(float(np.nanmean(np.abs(dVV[sl][reg]))), 2),
                "mean_dNDSI": round(float(np.nanmean(dNDSI[sl][reg])), 3),
                "mean_slope_deg": round(float(np.nanmean(b20["DEM_Slope"][sl][reg])), 1),
                "mean_elev_m": round(float(np.nanmean(b20["DEM_Elevation"][sl][reg])), 0),
                "easting_m": round(e, 1),
                "northing_m": round(n_, 1),
            })
            if len(rows) >= 40:
                break

    csv_path = ROOT / "outputs" / "anomaly_review_list.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[SAVED] anomaly_review_list.csv ({len(rows)} review objects)")

    np.savez_compressed(PROC / "anomaly.npz",
                        score=score01, valid=valid, category=cat,
                        thresholds=np.array([t1, t2, t3], dtype="float32"))

    # ---------------- Risk map ----------------
    rgb = np.stack([b20["S2_B4"], b20["S2_B3"], b20["S2_B2"]])
    out = np.empty((*rgb.shape[1:], 3), dtype="float32")   # HWC
    for i in range(3):
        b = rgb[i][np.isfinite(rgb[i])]
        lo, hi = np.percentile(b, (2, 98))
        out[..., i] = np.clip((rgb[i] - lo) / (hi - lo + 1e-6), 0, 1)

    step = 3
    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.imshow(out[::step, ::step])
    ov = np.zeros((*cat.shape, 4), dtype="float32")
    for i, col in enumerate(COLORS, start=1):
        c = matplotlib.colors.to_rgb(col)
        m = cat == i
        ov[m] = [c[0], c[1], c[2], 0.85 if i >= 3 else 0.55]
    ax.imshow(ov[::step, ::step])
    ax.set_title("CryoGuard-PK anomaly screening 2020-2022 | "
                 "RESEARCH categories - not official hazard levels | "
                 "IsolationForest anomaly score (uncalibrated)", fontsize=11)
    ax.axis("off")
    ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, CATS)],
              loc="lower right", fontsize=9, framealpha=0.9)
    png = MAPS / "anomaly_risk_map.png"
    fig.tight_layout()
    fig.savefig(png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {png}")

    print("\n" + "=" * 78)
    print("ANOMALY SCREENING DONE - human expert review required (proposal 7.4)")
    print("=" * 78)


if __name__ == "__main__":
    main()
