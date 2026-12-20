"""
CryoGuard-PK | Step 1: Data Inspection & Manifest
-------------------------------------------------
Saari exported GeoTIFFs ko load karta hai, unka metadata verify karta hai,
aur proposal Section 6 ke mutabiq data manifest (catalogue) banata hai.

Output:
  outputs/data_manifest.csv  -- provenance catalogue for the report
"""

import csv
from pathlib import Path

import rasterio

# ----- Paths -----
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Expected files (name -> role in the proposal)
EXPECTED = {
    "Shisper_2020_FeatureStack.tif": "Optical feature stack (B4,B3,B2,NDWI,NDSI) - lake track",
    "Shisper_2022_FeatureStack.tif": "Optical feature stack (B4,B3,B2,NDWI,NDSI) - lake track",
    "Shisper_2020_S1_Radar.tif": "Sentinel-1 GRD backscatter (VV,VH) - slope track",
    "Shisper_2022_S1_Radar.tif": "Sentinel-1 GRD backscatter (VV,VH) - slope track",
    "Shisper_DEM_Terrain.tif": "Terrain (Elevation, Slope, Aspect) - terrain context",
    "Shisper_ERA5_Climate.tif": "ERA5 climate (Temp, Precip 2020/2022) - climate context",
    "Shisper_2020_TrueColor.tif": "True color (visualization only)",
    "Shisper_2022_TrueColor.tif": "True color (visualization only)",
}


def inspect(path: Path) -> dict:
    """Read one GeoTIFF and return its manifest row."""
    with rasterio.open(path) as ds:
        return {
            "file": path.name,
            "role": EXPECTED.get(path.name, "unknown"),
            "bands": ds.count,
            "band_descriptions": ", ".join(
                d if d else f"band_{i+1}" for i, d in enumerate(ds.descriptions)
            ),
            "width_px": ds.width,
            "height_px": ds.height,
            "crs": str(ds.crs),
            "resolution_m": round(abs(ds.res[0]), 2),
            "dtype": ds.dtypes[0],
            "size_mb": round(path.stat().st_size / 1e6, 2),
            "status": "OK",
        }


def main() -> None:
    files = sorted(RAW_DIR.glob("*.tif"))

    if not files:
        raise SystemExit(f"No GeoTIFFs found in {RAW_DIR}")

    rows, problems = [], []
    print("=" * 78)
    print("CRYOGUARD-PK | DATA INSPECTION")
    print("=" * 78)

    for path in files:
        try:
            row = inspect(path)
            rows.append(row)
            print(f"\n[OK] {row['file']}")
            print(f"     bands={row['bands']} ({row['band_descriptions']})")
            print(f"     size={row['width_px']}x{row['height_px']} px | "
                  f"res={row['resolution_m']} m | crs={row['crs']} | dtype={row['dtype']}")
        except Exception as exc:  # noqa: BLE001
            problems.append((path.name, str(exc)))
            print(f"\n[FAIL] {path.name}: {exc}")

    # ----- Missing / unexpected files -----
    found = {p.name for p in files}
    missing = sorted(set(EXPECTED) - found)
    if missing:
        print("\n[WARN] Missing expected files:")
        for name in missing:
            print(f"       - {name}")

    # ----- Save manifest (proposal Section 6: data catalogue) -----
    manifest = OUT_DIR / "data_manifest.csv"
    if rows:
        with open(manifest, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nManifest saved -> {manifest}")

    print("\n" + "=" * 78)
    print(f"Summary: {len(rows)} OK, {len(problems)} failed, {len(missing)} missing")
    print("=" * 78)


if __name__ == "__main__":
    main()
