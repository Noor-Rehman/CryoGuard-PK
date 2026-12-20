"""Quick exploration: NDWI>0 pixels ko samajhna (water vs snow/ice/shadow)."""
import numpy as np
from pathlib import Path
from scipy import ndimage

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"

for year in ["2020", "2022"]:
    z = np.load(PROC / f"Shisper_{year}_Cube.npz", allow_pickle=True)
    b = {n: z["data"][i] for i, n in enumerate(z["bands"])}

    ndwi, ndsi, green = b["S2_NDWI"], b["S2_NDSI"], b["S2_B3"]
    vv, slope = b["S1_VV"], b["DEM_Slope"]

    # B8 reconstruct: NDWI = (G-N)/(G+N)  ->  N = G*(1-NDWI)/(1+NDWI)
    with np.errstate(divide="ignore", invalid="ignore"):
        b8 = green * (1 - ndwi) / (1 + ndwi)

    water_like = np.isfinite(ndwi) & (ndwi > 0)
    tot = water_like.sum()
    px_km2 = 100 / 1e6

    print(f"\n===== {year} | NDWI>0 pixels = {tot * px_km2:.1f} km2 =====")
    for name, arr in [("B8(recon)", b8), ("NDSI", ndsi), ("VV(dB)", vv), ("slope", slope)]:
        v = arr[water_like & np.isfinite(arr)]
        q = np.percentile(v, [5, 25, 50, 75, 95])
        print(f"  {name:10s} p5={q[0]:8.1f} p25={q[1]:8.1f} p50={q[2]:8.1f} "
              f"p75={q[3]:8.1f} p95={q[4]:8.1f}")

    # Candidate rules -> area
    rules = {
        "NDWI>0                    ": water_like,
        "NDWI>0 & B8<800           ": water_like & (b8 < 800),
        "NDWI>0 & B8<800 & slope<15": water_like & (b8 < 800) & (slope < 15),
        "NDWI>0 & B8<500 & slope<15": water_like & (b8 < 500) & (slope < 15),
        "NDWI>0.2 & B8<800 & sl<15 ": (ndwi > 0.2) & (b8 < 800) & (slope < 15),
    }
    print("  --- candidate rules ---")
    for label, m in rules.items():
        m = np.nan_to_num(m.astype(float), nan=0).astype(bool)
        n_obj = ndimage.label(m)[1] if m.any() else 0
        print(f"  {label} -> {m.sum() * px_km2:8.3f} km2 | objects={n_obj}")
