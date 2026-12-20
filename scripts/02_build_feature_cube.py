"""
CryoGuard-PK | Step 2: Alignment + Feature Cube
-------------------------------------------------
Proposal Sec 6-7 ke mutabiq: saare rasters ko EK common grid pe
harmonise karta hai (UTM 43N, 10m - FeatureStack wali grid) aur
per-year DL-ready feature cube banata hai.

Common grid  : FeatureStack 2020 ki grid (reference)
Resampling   : bilinear (continuous), nearest (aspect - circular value)
Climate      : raster nahi - scalars (context feature, proposal: "anomaly features")

Outputs:
  data/processed/Shisper_2020_Cube.npz   (10 bands)
  data/processed/Shisper_2022_Cube.npz   (10 bands)
  data/processed/climate_scalars.csv     (context features)
"""

import csv
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

# ---------------- Config ----------------
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(exist_ok=True)

REFERENCE = RAW / "Shisper_2020_FeatureStack.tif"  # target grid

# file -> (label, resampling)
INPUTS = [
    ("Shisper_{y}_FeatureStack.tif", "S2", Resampling.bilinear),
    ("Shisper_{y}_S1_Radar.tif",     "S1", Resampling.bilinear),
    ("Shisper_DEM_Terrain.tif",      "DEM", Resampling.bilinear),
    # Aspect: circular (0/360 wrap) - nearest safer
]
ASPECT_RESAMPLING = Resampling.nearest

YEARS = ["2020", "2022"]


# ---------------- Helpers ----------------
def load(path: Path):
    """Return (bands float32 array CxHxW, profile)."""
    with rasterio.open(path) as ds:
        arr = ds.read().astype("float32")
        profile = ds.profile.copy()
    return arr, profile


def warp(bands: np.ndarray, src_profile: dict, dst_profile: dict,
         resampling: Resampling) -> np.ndarray:
    """Reproject every band onto the reference grid."""
    out = np.zeros((bands.shape[0], dst_profile["height"], dst_profile["width"]),
                   dtype="float32")
    for i in range(bands.shape[0]):
        reproject(
            source=bands[i],
            destination=out[i],
            src_transform=src_profile["transform"],
            src_crs=src_profile["crs"],
            dst_transform=dst_profile["transform"],
            dst_crs=dst_profile["crs"],
            resampling=resampling,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
    return out


def qc(name: str, band_names, arr: np.ndarray) -> None:
    """Print per-band stats + NaN%% (data quality flags)."""
    for b, nm in enumerate(band_names):
        d = arr[b]
        valid = np.isfinite(d)
        pct = 100 * (~valid).sum() / d.size
        if valid.any():
            print(f"  {name:6s} {nm:14s} min={np.nanmin(d):10.3f} "
                  f"max={np.nanmax(d):10.3f} mean={np.nanmean(d):10.3f} "
                  f"nan%={pct:5.1f}")
        else:
            print(f"  {name:6s} {nm:14s} ALL NaN! ({pct:.0f}%)")


def read_climate_scalars() -> dict:
    """ERA5 raster (4 px) -> 4 scalar context features."""
    path = RAW / "Shisper_ERA5_Climate.tif"
    with rasterio.open(path) as ds:
        names = ds.descriptions
        arr = ds.read().astype("float32")
    out = {}
    for nm, band in zip(names, arr):
        val = float(np.nanmean(band))
        if nm.startswith("Temp"):
            val = val - 273.15  # Kelvin -> Celsius
            nm = nm + "_C"
        elif nm.startswith("Precip"):
            val = val * 1000.0  # m -> mm
            nm = nm + "_mm"
        out[nm] = round(val, 3)
    return out


# ---------------- Main ----------------
def main() -> None:
    with rasterio.open(REFERENCE) as ref:
        dst_profile = ref.profile.copy()
        ref_names = [
            d if d else f"band_{i+1}" for i, d in enumerate(ref.descriptions)
        ]

    print("=" * 78)
    print("CRYOGUARD-PK | ALIGNMENT + FEATURE CUBE")
    print(f"Target grid: {dst_profile['width']}x{dst_profile['height']} px | "
          f"{dst_profile['crs'].to_string().split(' ')[0]} | "
          f"res={abs(dst_profile['transform'].a):.1f} m")
    print("=" * 78)

    climate = read_climate_scalars()

    for year in YEARS:
        cube_parts, cube_names = [], []

        for pattern, label, resampling in INPUTS:
            path = RAW / pattern.format(y=year)
            if not path.exists():
                print(f"[SKIP] {path.name} not found")
                continue

            arr, prof = load(path)
            names = [
                d if d else f"band_{i+1}"
                for i, d in enumerate(rasterio.open(path).descriptions)
            ]

            if label == "DEM":
                # GEE ke exported Slope/Aspect NaN the (GLO30 mosaic
                # projection issue) - elevation se Python mein compute karte hain
                # (standard method: gradient of DEM, spacing = grid resolution)
                dx = abs(dst_profile["transform"].a)
                dy = abs(dst_profile["transform"].e)
                elev = warp(arr[0:1], prof, dst_profile, resampling)[0]
                dz_dy, dz_dx = np.gradient(elev, dy, dx)
                slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
                aspect = (np.degrees(np.arctan2(-dz_dx, dz_dy)) + 360) % 360
                arr = np.stack([elev, slope, aspect]).astype("float32")
                names = ["Elevation", "Slope", "Aspect"]
            else:
                arr = warp(arr, prof, dst_profile, resampling)

            qc(year, names, arr)

            cube_parts.append(arr)
            cube_names.extend(f"{label}_{n}" for n in names)

        cube = np.concatenate(cube_parts, axis=0)
        out = PROC / f"Shisper_{year}_Cube.npz"
        np.savez_compressed(out, data=cube, bands=np.array(cube_names))
        print(f"\n[SAVED] {out.name} | shape={cube.shape} "
              f"({cube.shape[0]} bands) | {out.stat().st_size/1e6:.1f} MB")

    # ----- Climate scalars (context features) -----
    csv_path = PROC / "climate_scalars.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(climate))
        w.writeheader()
        w.writerow(climate)
    print(f"\n[SAVED] climate_scalars.csv -> {climate}")

    print("\n" + "=" * 78)
    print("DONE | Feature cubes ready for preprocessing")
    print("=" * 78)


if __name__ == "__main__":
    main()
