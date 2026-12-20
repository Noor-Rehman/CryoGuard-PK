"""Zoom check: kya rule glacier terminus ka asli lake pakadta hai?"""
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

# Center crop around glacier terminus / valley floor
Y0, Y1, X0, X1 = 250, 700, 900, 2400


def stretch(rgb):
    out = np.empty_like(rgb, dtype="float32")
    for i in range(3):
        b = rgb[i][np.isfinite(rgb[i])]
        lo, hi = np.percentile(b, (2, 98))
        out[i] = np.clip((rgb[i] - lo) / (hi - lo + 1e-6), 0, 1)
    return np.moveaxis(out, 0, -1)


def get(year):
    z = np.load(PROC / f"Shisper_{year}_Cube.npz", allow_pickle=True)
    b = {n: z["data"][i] for i, n in enumerate(z["bands"])}
    ndwi, green = b["S2_NDWI"], b["S2_B3"]
    with np.errstate(divide="ignore", invalid="ignore"):
        b8 = green * (1 - ndwi) / (1 + ndwi)
    rgb = np.stack([b["S2_B4"], b["S2_B3"], b["S2_B2"]])
    slope = b["DEM_Slope"]
    rules = {
        "B: NDWI>0 & B8<800": np.nan_to_num(((ndwi > 0) & (b8 < 800)).astype(float), nan=0).astype(bool),
        "C: B + slope<15": np.nan_to_num(((ndwi > 0) & (b8 < 800) & (slope < 15)).astype(float), nan=0).astype(bool),
    }
    return rgb, rules


fig, axes = plt.subplots(2, 3, figsize=(17, 8))
for row, year in enumerate(["2020", "2022"]):
    rgb, rules = get(year)
    img = stretch(rgb[:, Y0:Y1:2, X0:X1:2])
    axes[row, 0].imshow(img)
    axes[row, 0].set_title(f"{year} RGB zoom")
    for col, (label, m) in enumerate(rules.items(), start=1):
        axes[row, col].imshow(img)
        ov = np.zeros(m.shape, dtype="float32")
        ov[m] = 1.0
        axes[row, col].imshow(ov[Y0:Y1:2, X0:X1:2], cmap="winter", alpha=0.55)
        area = m.sum() * 1e-4
        axes[row, col].set_title(f"{year} | {label} | {area:.3f} km2")
    for ax in axes[row]:
        ax.axis("off")

fig.suptitle("Zoom check: glacier terminus + valley floor (cyan = water rule)")
fig.tight_layout()
out = ROOT / "outputs" / "maps" / "water_rule_zoom.png"
fig.savefig(out, dpi=120, bbox_inches="tight")
print("saved:", out)
