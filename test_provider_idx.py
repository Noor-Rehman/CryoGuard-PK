"""Which index did the provider call NDWI?  (FeatureStack-only, no network)"""
import numpy as np
import rasterio

R = r"C:\Users\hello\Downloads\CryoGuard\data\raw"
out = {}
for y in ("2020", "2022"):
    with rasterio.open(R + rf"\Shisper_{y}_FeatureStack.tif") as ds:
        b = ds.read().astype("float32")
    B4, B3, B2, NDWI, NDSI = b
    cands = {
        "(B3-B4)/(B3+B4)": (B3 - B4) / (B3 + B4),
        "(B3-B2)/(B3+B2)": (B3 - B2) / (B3 + B2),
        "(B2-B4)/(B2+B4)": (B2 - B4) / (B2 + B4),
        "(B3-B4)/(B3+B4) clipped": np.clip((B3 - B4) / (B3 + B4), -1, 1),
    }
    print("=" * 60)
    print(y, "provider NDWI stats",
          round(float(np.nanmin(NDWI)), 3), round(float(np.nanmax(NDWI)), 3),
          "mean", round(float(np.nanmean(NDWI)), 4))
    for k, v in cands.items():
        ok = np.isfinite(v) & np.isfinite(NDWI)
        r = np.corrcoef(v[ok], NDWI[ok])[0, 1]
        mad = np.mean(np.abs(v[ok] - NDWI[ok]))
        agr = np.mean((v[ok] > 0) == (NDWI[ok] > 0))
        print(f"  {k:26s} r={r:.4f} mad={mad:.4f} agree>0={agr*100:.2f}%")
    # provider NDSI vs (B3-B4) based? (SWIR missing - just report stats)
    print("  provider NDSI stats", round(float(np.nanmin(NDSI)), 3),
          round(float(np.nanmax(NDSI)), 3),
          "mean", round(float(np.nanmean(NDSI)), 4),
          "pct>=0.45", round(float(np.mean(NDSI >= 0.45)) * 100, 2))
