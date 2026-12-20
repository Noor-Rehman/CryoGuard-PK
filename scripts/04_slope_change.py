"""
CryoGuard-PK | Step 4: Slope Track - S1 Surface-Change Screening
-----------------------------------------------------------------
Proposal Sec 6/7.2 ke mutabiq (important framing!):
  "Sentinel-1 GRD: Amplitude and surface-change screening;
   NOT a substitute for phase-based displacement."
  "Treat backscatter change as an observable with limits,
   not a direct deformation measurement."

Yeh script:
  - dB change nikaalti hai (2022 - 2020) VV/VH mein
  - transparent threshold: |dVV| > 3 dB = surface change hotspot
  - paani mask (Step 3) exclude - taake lake change slope track na kharab kare
  - snow/ice change (dNDSI) alag se context
  - hotspot "review list" CSV (proposal Sec 7.4: evidence-ranked review)

Outputs:
  data/processed/slope_change.npz
  outputs/slope_hotspots.csv
  outputs/maps/slope_change_2020_2022.png
"""

from pathlib import Path

import csv
import numpy as np
import rasterio
from scipy import ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- Config ----------------
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MAPS = ROOT / "outputs" / "maps"
MAPS.mkdir(parents=True, exist_ok=True)

DB_THRESHOLD = 3.0        # dB - transparent change rule (annual composite diff)
MIN_HOTSPOT_PX = 10       # 1000 m2
PIXEL_AREA_M2 = 100.0
YEARS = ["2020", "2022"]


def load_bands(year: str) -> dict:
    z = np.load(PROC / f"Shisper_{year}_Cube.npz", allow_pickle=True)
    bands = list(z["bands"])
    return {n: z["data"][bands.index(n)] for n in bands}


def stretch_rgb(rgb: np.ndarray) -> np.ndarray:
    out = np.empty_like(rgb, dtype="float32")
    for i in range(3):
        b = rgb[i][np.isfinite(rgb[i])]
        lo, hi = np.percentile(b, (2, 98))
        out[i] = np.clip((rgb[i] - lo) / (hi - lo + 1e-6), 0, 1)
    return np.moveaxis(out, 0, -1)


def main() -> None:
    print("=" * 78)
    print("CRYOGUARD-PK | SLOPE TRACK (S1 GRD backscatter change screening)")
    print(f"Rule: |dVV| > {DB_THRESHOLD} dB | min hotspot = {MIN_HOTSPOT_PX} px")
    print("NOTE: screening observable - NOT displacement (proposal Sec 6)")
    print("=" * 78)

    b20, b22 = load_bands("2020"), load_bands("2022")

    # ----- dB difference (2022 - 2020) -----
    dVV = b22["S1_VV"] - b20["S1_VV"]
    dVH = b22["S1_VH"] - b20["S1_VH"]
    dNDSI = b22["S2_NDSI"] - b20["S2_NDSI"]
    slope = b20["DEM_Slope"]

    # water mask (Step 3) - lake/river change ko slope track se exclude
    lm = np.load(PROC / "lake_masks.npz")
    water = lm["mask_2020"] | lm["mask_2022"]

    valid = np.isfinite(dVV) & np.isfinite(dVH) & ~water
    hot = valid & (np.abs(dVV) > DB_THRESHOLD)

    # object filter (speckle drop)
    lab, n = ndimage.label(hot)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= MIN_HOTSPOT_PX
        keep[0] = False
        hot = keep[lab] & valid

    # ----- Quality flag: seasonal snow change vs slope-track candidates -----
    # (scene dates: Aug'20 vs Jul'22 - snow-cover difference bahut hai)
    snow_chg = np.nan_to_num(np.abs(dNDSI) > 0.25, nan=0).astype(bool)
    hot_snow = hot & snow_chg        # seasonal snow artifact (excluded)
    hot_core = hot & ~snow_chg       # rocky/ice-slope surface change candidates

    # re-object-filter core hotspots
    labc, nc = ndimage.label(hot_core)
    if nc:
        sizes = np.bincount(labc.ravel())
        keep = sizes >= MIN_HOTSPOT_PX
        keep[0] = False
        hot_core = keep[labc] & valid
        hot_snow = hot_snow & ~hot_core

    print(f"\nValid pixels (non-water, finite) : {valid.sum() * 1e-4:.2f} km2")
    print(f"All |dVV|>{DB_THRESHOLD} dB       : {hot.sum() * 1e-4:.3f} km2 "
          f"({100 * hot.sum() / valid.sum():.1f}% of valid)")
    print(f"  - seasonal snow-change (flagged): {hot_snow.sum() * 1e-4:.3f} km2 "
          f"({100 * hot_snow.sum() / valid.sum():.1f}%)  <-- quality flag, EXCLUDED")
    print(f"  - SLOPE TRACK candidates        : {hot_core.sum() * 1e-4:.3f} km2 "
          f"({100 * hot_core.sum() / valid.sum():.1f}%)  <-- review list")
    print(f"  dVV stats: mean={np.nanmean(dVV[valid]):+.2f} dB, "
          f"p5={np.nanpercentile(dVV[valid], 5):+.2f}, "
          f"p95={np.nanpercentile(dVV[valid], 95):+.2f}")
    print(f"  dNDSI snow-change: mean={np.nanmean(dNDSI[valid]):+.3f}, "
          f"({100 * (dNDSI[valid] > 0.2).mean():.1f}% snow gain, "
          f"{100 * (dNDSI[valid] < -0.2).mean():.1f}% snow loss)")

    # ----- Hotspot review list (top objects) -----
    with rasterio.open(ROOT / "data" / "raw" / "Shisper_2020_FeatureStack.tif") as ref:
        transform = ref.transform

    rows = []
    if nc:
        objs = ndimage.find_objects(labc)
        order = np.argsort(np.bincount(labc.ravel())[1:])[::-1] + 1
        for oid in order[:25]:
            sl = objs[oid - 1]
            if sl is None or (labc[sl] == oid).sum() < MIN_HOTSPOT_PX:
                continue
            region = labc[sl] == oid
            d = dVV[sl][region]
            rows.append({
                "rank": len(rows) + 1,
                "area_m2": float(region.sum() * PIXEL_AREA_M2),
                "mean_dVV_dB": round(float(np.nanmean(d)), 2),
                "max_abs_dVV_dB": round(float(np.nanmax(np.abs(d))), 2),
                "mean_slope_deg": round(float(np.nanmean(slope[sl][region])), 1),
                "mean_dNDSI": round(float(np.nanmean(dNDSI[sl][region])), 3),
                "easting_m": round(rasterio.transform.xy(transform, sl[0].start + region.shape[0] // 2,
                                                         sl[1].start + region.shape[1] // 2)[0], 1),
                "northing_m": round(rasterio.transform.xy(transform, sl[0].start + region.shape[0] // 2,
                                                          sl[1].start + region.shape[1] // 2)[1], 1),
            })
    csv_path = ROOT / "outputs" / "slope_hotspots.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[SAVED] {csv_path.name} ({len(rows)} hotspots - review list)")

    # ----- Save arrays -----
    np.savez_compressed(PROC / "slope_change.npz",
                        dVV=dVV, dVH=dVH, dNDSI=dNDSI, hotspot=hot,
                        hotspot_snow=hot_snow, hotspot_core=hot_core,
                        valid=valid)

    # ----- Map -----
    rgb = stretch_rgb(np.stack([b20["S2_B4"], b20["S2_B3"], b20["S2_B2"]])[:, ::3, ::3])
    step = 3
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    ax = axes[0]
    ax.imshow(rgb)
    im = ax.imshow(np.clip(dVV[::step, ::step], -15, 15), cmap="RdBu_r",
                   vmin=-15, vmax=15, alpha=0.75)
    fig.colorbar(im, ax=ax, shrink=0.7, label="dVV 2022-2020 (dB)")
    ax.set_title("S1 VV change (red = brighter 2022, blue = darker 2022) | "
                 "screening observable, NOT displacement")
    ax.axis("off")

    ax = axes[1]
    ax.imshow(rgb)
    ov = np.zeros((*hot.shape, 4), dtype="float32")
    ov[hot_snow] = [1.0, 0.65, 0.0, 0.70]   # orange = seasonal snow artifact
    ov[hot_core] = [1.0, 0.15, 0.15, 0.90]  # red = slope-track candidates
    ax.imshow(ov[::step, ::step])
    ax.set_title(f"Surface change: RED = slope candidates {hot_core.sum() * 1e-4:.3f} km2 | "
                 f"ORANGE = seasonal-snow flagged {hot_snow.sum() * 1e-4:.3f} km2 "
                 f"(|dVV|>{DB_THRESHOLD} dB, water excluded)")
    ax.axis("off")

    fig.tight_layout()
    png = MAPS / "slope_change_2020_2022.png"
    fig.savefig(png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {png}")

    print("\n" + "=" * 78)
    print("SLOPE TRACK (screening) DONE - InSAR/displacement = later phase")
    print("=" * 78)


if __name__ == "__main__":
    main()
