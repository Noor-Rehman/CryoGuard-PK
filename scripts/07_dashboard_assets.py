"""
CryoGuard-PK | Step 7a: Dashboard assets (real data renders)
------------------------------------------------------------
  assets/map_main.png     - true color + lake + anomaly overlays (hero map)
  assets/thumb_*.png      - 4 evidence review thumbnails (real crops)
"""

from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ASSETS = ROOT / "outputs" / "dashboard" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def load_cube(year):
    z = np.load(PROC / f"Shisper_{year}_Cube.npz", allow_pickle=True)
    bands = list(z["bands"])
    return {n: z["data"][bands.index(n)] for n in bands}


def stretch(rgb):
    out = np.empty((*rgb.shape[1:], 3), dtype="float32")
    for i in range(3):
        b = rgb[i][np.isfinite(rgb[i])]
        lo, hi = np.percentile(b, (2, 98))
        out[..., i] = np.clip((rgb[i] - lo) / (hi - lo + 1e-6), 0, 1)
    return out


def main() -> None:
    b20 = load_cube("2020")
    rgb = stretch(np.stack([b20["S2_B4"], b20["S2_B3"], b20["S2_B2"]]))

    lm = np.load(PROC / "lake_masks.npz")
    water = lm["mask_2022"] | lm["mask_2020"]

    an = np.load(PROC / "anomaly.npz")
    cat = an["category"]
    elevated = (cat >= 3)          # Elevated + Urgent

    # ---------------- Hero map ----------------
    fig, ax = plt.subplots(figsize=(16.5, 6.2), dpi=150)
    ax.imshow(rgb)

    ov = np.zeros((*cat.shape, 4), dtype="float32")
    ov[elevated] = [1.0, 0.58, 0.0, 0.55]          # orange slope unit
    ov[water] = [0.0, 0.9, 1.0, 0.9]               # cyan glacial water
    ax.imshow(ov)

    ax.set_xlim(0, cat.shape[1])
    ax.set_ylim(cat.shape[0], 0)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    out = ASSETS / "map_main.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0, facecolor="black")
    plt.close(fig)
    print(f"[SAVED] {out.name}")

    # ---------------- Thumbnails (real crops) ----------------
    def crop_around(mask, name, size=(260, 190)):
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return
        cy, cx = int(np.median(ys)), int(np.median(xs))
        h, w = size[1] // 2, size[0] // 2
        cy = np.clip(cy, h, cat.shape[0] - h)
        cx = np.clip(cx, w, cat.shape[1] - w)
        fig, ax = plt.subplots(figsize=(size[0] / 100, size[1] / 100), dpi=100)
        ax.imshow(rgb[cy - h:cy + h, cx - w:cx + w])
        ax.axis("off")
        fig.subplots_adjust(0, 0, 1, 1)
        p = ASSETS / f"thumb_{name}.png"
        fig.savefig(p, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        print(f"[SAVED] thumb_{name}.png")

    # Baseline: stable glacier interior (low anomaly, high elevation)
    score = np.load(PROC / "anomaly.npz")["score"]
    elev = b20["DEM_Elevation"]
    stable = (cat == 1) & (elev > np.nanpercentile(elev, 75))
    crop_around(stable, "baseline")

    # Lake: water mask
    crop_around(water, "lake")

    # Slope: S1 core hotspots
    sc = np.load(PROC / "slope_change.npz")
    crop_around(sc["hotspot_core"], "slope")

    # Urgent: highest anomaly category
    crop_around(cat == 4, "urgent")

    print("\nDONE - dashboard assets ready")


if __name__ == "__main__":
    main()
