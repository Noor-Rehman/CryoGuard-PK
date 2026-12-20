"""
CryoGuard-PK | Step 10b: Map layers for interactive dashboard
=============================================================
outputs/dashboard/assets/
  map_base_sat.jpg / map_base_ter.jpg / map_base_hyb.jpg  - clean warped bases
  ov_glacier.png / ov_lake.png / ov_slope.png             - warped RGBA overlays
outputs/dashboard/geo.json  - homography + AOI quad + affine for JS engine

Same perspective warp as script 10 (reference oblique angle).
Overlays are SEPARATE so the browser can toggle them live.
"""

import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
ASSETS = ROOT / "outputs" / "dashboard" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

OUT_W, OUT_H = 1680, 606
MARGIN = 0.18
CORNERS = [("TL", 74.4423, 36.4722), ("TR", 74.7816, 36.4685),
           ("BR", 74.7908, 36.3907), ("BL", 74.4520, 36.3904)]
DST_QUAD = [(270, 110), (1400, 74), (1610, 516), (76, 566)]


def solve_h(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.asarray(A, float), np.asarray(b, float))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


def pil_coeffs(H):
    Mi = np.linalg.inv(H)
    Mi = Mi / Mi[2, 2]
    return (Mi[0, 0], Mi[0, 1], Mi[0, 2],
            Mi[1, 0], Mi[1, 1], Mi[1, 2],
            Mi[2, 0], Mi[2, 1])


def warp(img, coeffs, size, fill=(4, 16, 31)):
    return img.transform(size, Image.PERSPECTIVE, coeffs,
                         resample=Image.BICUBIC, fillcolor=fill)


def stretch(rgb):
    out = np.empty((*rgb.shape[1:], 3), dtype="float32")
    for i in range(3):
        b = rgb[i][np.isfinite(rgb[i])]
        lo, hi = np.percentile(b, (2, 98))
        out[..., i] = np.clip((rgb[i] - lo) / (hi - lo + 1e-6), 0, 1)
    return (out * 255).astype("uint8")


def hillshade(dem):
    z = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    gy, gx = np.gradient(z, 10.0)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(gy, -gx)
    az, alt = np.radians(315.0), np.radians(45.0)
    hs = (np.sin(alt) * np.cos(slope)
          + np.cos(alt) * np.sin(slope) * np.cos(az - aspect))
    return np.clip((hs - 0.15) / 0.75, 0, 1)


def colorize_hs(t):
    return np.stack([6 + 26 * t, 20 + 74 * t, 44 + 140 * t], -1).astype("uint8")


def blend(base, mask, color, alpha):
    m = mask.astype(np.float32)[..., None] * alpha
    return (base.astype(np.float32) * (1 - m)
            + np.asarray(color, np.float32) * m).astype("uint8")


def main():
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
    with rasterio.open(RAW / "Shisper_2022_TrueColor.tif") as ds:
        px = []
        for k, lon, lat in CORNERS:
            x, y = tr.transform(lon, lat)
            col, row = (~ds.transform) * (x, y)
            px.append((col, row))
        rgb16 = ds.read().astype("float32")
        affine = list(ds.transform)[:6]
        W, H = ds.width, ds.height

    rgb = stretch(rgb16)
    cols = [p[0] for p in px]; rows = [p[1] for p in px]
    mx = MARGIN * (max(cols) - min(cols)); my = MARGIN * (max(rows) - min(rows))
    c0 = int(max(0, min(cols) - mx)); c1 = int(min(W, max(cols) + mx))
    r0 = int(max(0, min(rows) - my)); r1 = int(min(H, max(rows) + my))

    src = rgb[r0:r1, c0:c1]
    src_pts = [(c - c0, r - r0) for c, r in px]

    lm = np.load(PROC / "lake_masks.npz")
    lake = (lm["mask_2020"] | lm["mask_2022"])[r0:r1, c0:c1]
    sc = np.load(PROC / "slope_change.npz")
    slope = sc["hotspot_core"][r0:r1, c0:c1]
    cube = np.load(PROC / "Shisper_2022_Cube.npz", allow_pickle=True)
    bands = list(cube["bands"])
    ndsi = cube["data"][bands.index("S2_NDSI")][r0:r1, c0:c1]
    dem = cube["data"][bands.index("DEM_Elevation")][r0:r1, c0:c1]
    glacier = np.isfinite(ndsi) & (ndsi >= 0.45)
    hs = hillshade(dem)

    Hm = solve_h(src_pts, DST_QUAD)
    coeffs = pil_coeffs(Hm)
    Hi = np.linalg.inv(Hm)
    Hi = Hi / Hi[2, 2]
    size = (OUT_W, OUT_H)

    base_sat = warp(Image.fromarray(src), coeffs, size)
    base_sat.save(ASSETS / "map_base_sat.jpg", "JPEG", quality=88, optimize=True)

    hs_w = np.asarray(warp(Image.fromarray((hs * 255).astype("uint8")),
                           coeffs, size, fill=0))
    base_ter = colorize_hs(hs_w.astype(np.float32) / 255.0)
    Image.fromarray(base_ter).save(ASSETS / "map_base_ter.jpg", "JPEG",
                                   quality=88, optimize=True)

    base_hyb = blend(np.asarray(base_sat), hs_w > 110, (40, 92, 170), 0.30)
    Image.fromarray(base_hyb).save(ASSETS / "map_base_hyb.jpg", "JPEG",
                                   quality=88, optimize=True)

    # ---- RGBA overlay layers ----
    def overlay(mask_src, color, alpha, name):
        m = np.asarray(warp(Image.fromarray((mask_src * 255).astype("uint8")),
                            coeffs, size, fill=0))
        a = np.where(m > 110, int(255 * alpha), 0).astype("uint8")
        rgba = np.zeros((OUT_H, OUT_W, 4), dtype="uint8")
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = color
        rgba[..., 3] = a
        Image.fromarray(rgba, "RGBA").save(ASSETS / name, "PNG", optimize=True)

    overlay(glacier, (34, 224, 200), 0.42, "ov_glacier.png")
    overlay(lake, (47, 168, 255), 0.92, "ov_lake.png")
    overlay(slope, (245, 166, 35), 0.55, "ov_slope.png")

    geo = {
        "out_w": OUT_W, "out_h": OUT_H,
        "crop": [c0, r0, c1, r1],
        "affine": affine,
        "H": Hm.tolist(),          # src(crop px) -> dst(image px)
        "Hinv": Hi.tolist(),       # dst -> src
        "dst_quad": DST_QUAD,
        "corners": [{"name": k, "lon": lon, "lat": lat} for k, lon, lat in CORNERS],
    }
    (ROOT / "outputs" / "dashboard" / "geo.json").write_text(
        json.dumps(geo, indent=1), encoding="utf-8")
    print("[SAVED] bases + overlays + geo.json")
    print(f"[GEO] crop=({c0},{r0},{c1},{r1}) affine={affine}")


if __name__ == "__main__":
    main()
