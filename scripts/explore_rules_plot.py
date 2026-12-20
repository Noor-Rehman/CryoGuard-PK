"""Visual comparison of candidate water rules (2020 & 2022)."""
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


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
    return ndwi, b8, b["DEM_Slope"], b["S1_VV"], rgb


RULES = {
    "A: NDWI>0 (old)": lambda n, e, s, v: n > 0,
    "B: NDWI>0 & B8<800": lambda n, e, s, v: (n > 0) & (e < 800),
    "C: B + slope<15": lambda n, e, s, v: (n > 0) & (e < 800) & (s < 15),
    "D: C + VV<-15dB": lambda n, e, s, v: (n > 0) & (e < 800) & (s < 15) & (v < -15),
}

fig, axes = plt.subplots(len(RULES), 2, figsize=(16, 4 * len(RULES)))
for col, year in enumerate(["2020", "2022"]):
    ndwi, b8, slope, vv, rgb = get(year)
    img = stretch(rgb[:, ::3, ::3])
    for row, (label, fn) in enumerate(RULES.items()):
        m = np.nan_to_num(fn(ndwi, b8, slope, vv).astype(float), nan=0).astype(bool)
        area = m.sum() * 0.01   # km2 (100 m2 / 1e6)
        ax = axes[row, col]
        ax.imshow(img)
        ov = np.zeros((*m.shape, 4), dtype="float32")
        ov[m] = [0, 1, 1, 0.8]
        ax.imshow(ov[::3, ::3])
        ax.set_title(f"{label} | {year} | {area:.3f} km2", fontsize=10)
        ax.axis("off")

fig.tight_layout()
out = ROOT / "outputs" / "maps" / "water_rule_comparison.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
print("saved:", out)
