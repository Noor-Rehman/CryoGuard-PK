"""
CryoGuard-PK | Step 10: Hero map (real Sentinel-2, oblique reference angle)
===========================================================================
outputs/dashboard/assets/map_hero_sat.png   satellite + real overlays
outputs/dashboard/assets/map_hero_ter.png   terrain hillshade
outputs/dashboard/assets/map_hero_hyb.png   satellite + hillshade blend

- Real data: Shisper_2022_TrueColor.tif (S2 L2A, 10 m, UTM 43N)
- Overlays: glacier = S2 NDSI >= 0.45, lake = lake_masks (2020|2022),
  slope unit = S1 GRD hotspot_core (script 04)
- AOI box plotted from the exact corner coordinates (WGS84 -> UTM -> pixel)
  through the same perspective homography as the imagery:
    Top-Left     36.4722 N, 74.4423 E
    Top-Right    36.4685 N, 74.7816 E
    Bottom-Left  36.3904 N, 74.4520 E
    Bottom-Right 36.3907 N, 74.7908 E
- Perspective warp mimics the reference mockup's oblique valley view.
"""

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

TC = RAW / "Shisper_2022_TrueColor.tif"
OUT_W, OUT_H = 1680, 606           # matches map panel aspect at 1280x610
MARGIN = 0.18                       # crop margin around AOI (fraction)

# exact study-area corners (lon, lat)
CORNERS = [
    ("TL", 74.4423, 36.4722),
    ("TR", 74.7816, 36.4685),
    ("BR", 74.7908, 36.3907),
    ("BL", 74.4520, 36.3904),
]

# destination quad (oblique view: far edge narrower, slight roll like reference)
DST_QUAD = [(270, 110), (1400, 74), (1610, 516), (76, 566)]   # TL, TR, BR, BL


def solve_h(src, dst):
    """Homography src->dst from 4 point pairs (8x8 solve)."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.asarray(A, float), np.asarray(b, float))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


def pil_coeffs(H):
    """PIL wants output->input coefficients (inverse of H)."""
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
    gy, gx = np.gradient(z, 10.0)                 # per metre (10 m pixels)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(gy, -gx)                  # from north, clockwise-ish
    az, alt = np.radians(315.0), np.radians(45.0)
    hs = (np.sin(alt) * np.cos(slope)
          + np.cos(alt) * np.sin(slope) * np.cos(az - aspect))
    return np.clip((hs - 0.15) / 0.75, 0, 1)


def colorize_hs(t):
    """Deep navy -> blue relief ramp."""
    r = 6 + 26 * t
    g = 20 + 74 * t
    b = 44 + 140 * t
    return np.stack([r, g, b], -1).astype("uint8")


def blend(base, mask, color, alpha):
    m = mask.astype(np.float32)[..., None] * alpha
    col = np.asarray(color, dtype=np.float32)
    return (base.astype(np.float32) * (1 - m) + col * m).astype("uint8")


def font(size):
    for p in (r"C:\Windows\Fonts\segoeuib.ttf",
              r"C:\Windows\Fonts\arialbd.ttf",
              r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_box(img, dst_pts):
    """Glowing AOI polygon + corner dots + coordinate pills (inside corners)."""
    labels = [f"{k}  {lat:.4f}\u00b0N  {lon:.4f}\u00b0E"
              for (k, lon, lat) in CORNERS]
    f = font(24)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.polygon(dst_pts, fill=(34, 224, 200, 16))
    ring = dst_pts + [dst_pts[0]]
    d.line(ring, fill=(80, 200, 255, 110), width=15, joint="curve")
    ov = ov.filter(ImageFilter.GaussianBlur(5))
    img = Image.alpha_composite(img.convert("RGBA"), ov)

    d = ImageDraw.Draw(img)
    d.line(ring, fill=(255, 255, 255, 250), width=5, joint="curve")

    W, H = img.size
    for (px, py), txt in zip(dst_pts, labels):
        # corner dot
        d.ellipse([px - 9, py - 9, px + 9, py + 9],
                  fill=(255, 255, 255, 255), outline=(7, 19, 39, 255), width=3)
        tw = d.textlength(txt, font=f)
        th = 34
        # place pill just inside the box near this corner
        cx = np.mean([p[0] for p in dst_pts])
        cy = np.mean([p[1] for p in dst_pts])
        sx = 1 if px < cx else -1
        sy = 1 if py < cy else -1
        x0 = px + sx * 26 - (0 if sx > 0 else tw + 24)
        y0 = py + sy * 26 - (0 if sy > 0 else th + 12)
        x0 = float(np.clip(x0, 8, W - tw - 34))
        y0 = float(np.clip(y0, 44, H - th - 12))     # keep clear of cover-crop
        d.rounded_rectangle([x0, y0, x0 + tw + 24, y0 + th],
                            radius=9, fill=(7, 19, 39, 235),
                            outline=(96, 158, 255, 130), width=2)
        d.text((x0 + 12, y0 + 4), txt, font=f, fill=(240, 248, 255, 255))
    return img


def main():
    # ---------- georeference ----------
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
    with rasterio.open(TC) as ds:
        px = []
        for k, lon, lat in CORNERS:
            x, y = tr.transform(lon, lat)
            col, row = (~ds.transform) * (x, y)
            px.append((col, row))
            print(f"[AOI] {k}: UTM=({x:.0f},{y:.0f}) pixel=({col:.0f},{row:.0f})")
        rgb16 = ds.read().astype("float32")
        transform = ds.transform
        W, H = ds.width, ds.height

    rgb = stretch(rgb16)

    # ---------- crop around AOI ----------
    cols = [p[0] for p in px]
    rows = [p[1] for p in px]
    mx = MARGIN * (max(cols) - min(cols))
    my = MARGIN * (max(rows) - min(rows))
    c0 = int(max(0, min(cols) - mx)); c1 = int(min(W, max(cols) + mx))
    r0 = int(max(0, min(rows) - my)); r1 = int(min(H, max(rows) + my))
    print(f"[CROP] cols {c0}:{c1} rows {r0}:{r1}  ({c1-c0}x{r1-r0})")

    src = rgb[r0:r1, c0:c1]
    src_pts = [(c - c0, r - r0) for c, r in px]      # TL, TR, BR, BL local

    # ---------- masks (same grid, same crop) ----------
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

    # ---------- homography & warp ----------
    Hm = solve_h(src_pts, DST_QUAD)
    coeffs = pil_coeffs(Hm)
    size = (OUT_W, OUT_H)

    base = warp(Image.fromarray(src), coeffs, size)
    base = np.asarray(base)

    gm = np.asarray(warp(Image.fromarray((glacier * 255).astype("uint8")),
                         coeffs, size, fill=0))
    lm_ = np.asarray(warp(Image.fromarray((lake * 255).astype("uint8")),
                          coeffs, size, fill=0))
    sm = np.asarray(warp(Image.fromarray((slope * 255).astype("uint8")),
                         coeffs, size, fill=0))
    hm = np.asarray(warp(Image.fromarray((hs * 255).astype("uint8")),
                         coeffs, size, fill=0))

    def thr(a, v=110):
        return a > v

    # ---------- three map modes ----------
    sat = blend(base, thr(gm), (34, 224, 200), 0.38)
    sat = blend(sat, thr(sm), (245, 166, 35), 0.55)
    sat = blend(sat, thr(lm_), (47, 168, 255), 0.90)

    ter = colorize_hs(hm.astype(np.float32) / 255.0)
    ter = blend(ter, thr(sm), (245, 166, 35), 0.50)
    ter = blend(ter, thr(lm_), (47, 168, 255), 0.85)

    hyb = blend(base, thr(hm / 255.0), (40, 92, 170), 0.30)
    hyb = blend(hyb, thr(gm), (34, 224, 200), 0.42)
    hyb = blend(hyb, thr(sm), (245, 166, 35), 0.55)
    hyb = blend(hyb, thr(lm_), (47, 168, 255), 0.90)

    for name, arr in [("map_hero_sat", sat), ("map_hero_ter", ter),
                      ("map_hero_hyb", hyb)]:
        img = draw_box(Image.fromarray(arr), DST_QUAD)
        out = ASSETS / f"{name}.jpg"
        img.convert("RGB").save(out, "JPEG", quality=88, optimize=True)
        print(f"[SAVED] {out.name}  {out.stat().st_size/1e6:.2f} MB")

    print("DONE - hero maps ready")


if __name__ == "__main__":
    main()
