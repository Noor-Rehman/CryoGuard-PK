"""CryoGuard-PK | Pakistan inset map (dark UI style) from GeoJSON."""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ASSETS = Path(__file__).resolve().parents[1] / "outputs" / "dashboard" / "assets"

with open(ASSETS / "pak.geo.json", encoding="utf-8") as fh:
    gj = json.load(fh)

geom = gj["features"][0]["geometry"]
polys = geom["coordinates"] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]

fig, ax = plt.subplots(figsize=(3.2, 3.6), dpi=200)
fig.patch.set_facecolor("#0a1628")
ax.set_facecolor("#0a1628")

for ring in polys:
    arr = np.array(ring)
    ax.add_patch(Polygon(arr, closed=True, facecolor="#1d3b5e",
                         edgecolor="#4a7fb5", linewidth=1.0, zorder=2))

# Shisper pilot marker (northern Pakistan)
ax.plot(74.616, 36.432, marker="o", ms=7, color="#22e07a",
        markeredgecolor="white", markeredgewidth=1.2, zorder=4)
# glow
ax.plot(74.616, 36.432, marker="o", ms=16, color="#22e07a", alpha=0.25, zorder=3)

ax.set_xlim(60.5, 78.5)
ax.set_ylim(22.5, 38.5)
ax.set_aspect(1.15)
ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)

out = ASSETS / "pakistan_inset.png"
fig.savefig(out, facecolor="#0a1628", bbox_inches="tight", pad_inches=0.02)
print(f"[SAVED] {out}")
