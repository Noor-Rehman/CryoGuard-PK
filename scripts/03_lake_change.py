"""
CryoGuard-PK | Step 3: Lake Change Detection (Lake Track)
---------------------------------------------------------
Proposal Sec 7.2: "generate lake masks and lake area/shoreline trajectories"

Method (transparent threshold - proposal Sec 7.3):
  water = NDWI > 0  (+ small-object filter to drop speckle)
  pixel area = 10 m x 10 m = 100 m2

Outputs:
  data/processed/lake_masks.npz
  data/processed/lake_objects.csv     (per-lake area + location)
  outputs/maps/lake_change_2020_2022.png
"""

from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- Config ----------------
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
MAPS = OUT / "maps"
MAPS.mkdir(parents=True, exist_ok=True)

NDWI_THRESHOLD = 0.0        # transparent, interpretable rule
NIR_MAX = 800.0             # paani = NIR mein dark (reconstructed B8)
SLOPE_MAX = 15.0            # paani = flat (terrain context)
MIN_LAKE_PX = 5             # 500 m2 - drop speckle/noise
PIXEL_AREA_M2 = 100.0       # 10m x 10m

YEARS = ["2020", "2022"]


def load_bands(year: str) -> dict:
    z = np.load(PROC / f"Shisper_{year}_Cube.npz", allow_pickle=True)
    bands = list(z["bands"])
    return {n: z["data"][bands.index(n)] for n in
            ["S2_NDWI", "S2_NDSI", "S2_B3", "S2_B4", "S2_B2", "S1_VV", "DEM_Slope"]}


def recon_nir(b3: np.ndarray, ndwi: np.ndarray) -> np.ndarray:
    """NDWI = (G-N)/(G+N)  ->  N = G*(1-NDWI)/(1+NDWI)"""
    with np.errstate(divide="ignore", invalid="ignore"):
        return b3 * (1 - ndwi) / (1 + ndwi)


def lake_mask(b: dict) -> np.ndarray:
    """Multi-source water rule (optical + NIR + terrain) + object filter."""
    nir = recon_nir(b["S2_B3"], b["S2_NDWI"])
    mask = (np.isfinite(b["S2_NDWI"]) & (b["S2_NDWI"] > NDWI_THRESHOLD)
            & (nir < NIR_MAX) & (b["DEM_Slope"] < SLOPE_MAX))
    mask = np.nan_to_num(mask.astype(float), nan=0).astype(bool)
    lab, n = ndimage.label(mask)          # connected objects
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= MIN_LAKE_PX
        keep[0] = False                   # background
        mask = keep[lab]
    return mask


def mask_area(mask: np.ndarray) -> float:
    return mask.sum() * PIXEL_AREA_M2 / 1e6   # km2


def objects_to_rows(mask: np.ndarray, year: str, transform, rows: list):
    """Largest connected lakes -> CSV rows."""
    lab, n = ndimage.label(mask)
    if not n:
        return
    sizes = np.bincount(lab.ravel())
    ids = np.argsort(sizes[1:])[::-1][:20] + 1   # top 20 per year
    for oid in ids:
        if sizes[oid] < MIN_LAKE_PX:
            continue
        ys, xs = np.where(lab == oid)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        x, y = rasterio.transform.xy(transform, cy, cx)   # UTM coords
        rows.append({
            "year": year,
            "lake_id": int(oid),
            "area_m2": float(sizes[oid] * PIXEL_AREA_M2),
            "area_km2": round(float(sizes[oid] * PIXEL_AREA_M2 / 1e6), 4),
            "easting_m": round(x, 1),
            "northing_m": round(y, 1),
        })


def stretch(rgb: np.ndarray) -> np.ndarray:
    """Percentile stretch -> 0..1 for display."""
    out = np.empty_like(rgb, dtype="float32")
    for i in range(3):
        b = rgb[i][np.isfinite(rgb[i])]
        lo, hi = np.percentile(b, (2, 98))
        out[i] = np.clip((rgb[i] - lo) / (hi - lo + 1e-6), 0, 1)
    return np.moveaxis(out, 0, -1)      # HWC for imshow


def main() -> None:
    print("=" * 78)
    print("CRYOGUARD-PK | LAKE CHANGE TRACK (multi-source water rule)")
    print(f"Rule: NDWI > {NDWI_THRESHOLD} & NIR < {NIR_MAX} & slope < {SLOPE_MAX}"
          f" | min object = {MIN_LAKE_PX} px ({MIN_LAKE_PX * PIXEL_AREA_M2:.0f} m2)")
    print("=" * 78)

    with rasterio.open(ROOT / "data" / "raw" / "Shisper_2020_FeatureStack.tif") as ref:
        transform = ref.transform

    masks, areas, rgbs = {}, {}, {}
    rows = []
    for y in YEARS:
        b = load_bands(y)
        m = lake_mask(b)
        masks[y] = m
        areas[y] = mask_area(m)
        rgbs[y] = np.stack([b["S2_B4"], b["S2_B3"], b["S2_B2"]])
        objects_to_rows(m, y, transform, rows)
        print(f"\n{y}: water objects = {int(ndimage.label(m)[1])} | "
              f"total water area = {areas[y]:.4f} km2")

    # ----- Change classes -----
    m20, m22 = masks["2020"], masks["2022"]
    gain = m22 & ~m20            # new/expanded water in 2022
    loss = m20 & ~m22            # lost water
    persist = m20 & m22

    delta = areas["2022"] - areas["2020"]
    pct = 100 * delta / areas["2020"] if areas["2020"] else float("nan")

    print("\n" + "-" * 78)
    print(f"Persistent water : {persist.sum() * PIXEL_AREA_M2 / 1e6:.4f} km2")
    print(f"GAIN  (2020->22) : {gain.sum() * PIXEL_AREA_M2 / 1e6:.4f} km2")
    print(f"LOSS  (2020->22) : {loss.sum() * PIXEL_AREA_M2 / 1e6:.4f} km2")
    print(f"Net change       : {delta:+.4f} km2 ({pct:+.1f}%)")
    print("-" * 78)

    # ----- Save masks -----
    np.savez_compressed(PROC / "lake_masks.npz",
                        mask_2020=m20, mask_2022=m22,
                        gain=gain, loss=loss)

    # ----- Save per-lake CSV -----
    import csv
    with open(PROC / "lake_objects.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[SAVED] lake_objects.csv ({len(rows)} objects)")

    # ----- Comparison map -----
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    step = 3                       # display every 3rd pixel
    for ax, y in zip(axes, YEARS):
        ax.imshow(stretch(rgbs[y][:, ::step, ::step]))
        ov = np.zeros((*masks[y].shape, 4), dtype="float32")   # alpha=0 default
        ov[masks[y]] = [0.0, 0.8, 1.0, 0.6]      # water: cyan
        if y == "2022":
            ov[gain] = [1.0, 0.1, 0.1, 0.9]      # gain: red
            ov[loss] = [1.0, 1.0, 0.0, 0.9]      # loss: yellow
        ax.imshow(ov[::step, ::step])
        ax.set_title(f"Shisper AOI {y} | water = {areas[y]:.4f} km2")
        ax.axis("off")
    fig.suptitle(
        f"Lake/water change 2020 -> 2022 | net {delta:+.4f} km2 ({pct:+.1f}%) | "
        f"rule: NDWI>0 & NIR<{NIR_MAX:.0f} & slope<{SLOPE_MAX:.0f}° | "
        f"cyan=water, red=gain, yellow=loss",
        fontsize=11)
    fig.tight_layout()
    png = MAPS / "lake_change_2020_2022.png"
    fig.savefig(png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {png}")

    print("\n" + "=" * 78)
    print("LAKE TRACK DONE")
    print("=" * 78)


if __name__ == "__main__":
    main()
