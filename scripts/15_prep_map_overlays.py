"""
CryoGuard-PK | Step 15: evidence overlays for the real (Leaflet) map
=====================================================================
data/processed/evi.json

The yearly lake / snow masks live on the 10 m UTM 43N reference grid, while
Leaflet places images in EPSG:3857 (Web Mercator).  Every mask is pre-warped
ONCE to a georectified 3857 PNG whose corner bounds are exact, so the browser
only stretches an image between two lat/lon corners: no runtime reprojection,
no distortion (the rotation of the UTM grid is absorbed by the warp).

  layers.lake.2020..2026      extent PNG (blue #2fa8ff)
  layers.snow.2020..2026      extent PNG (teal #22e0c8)
  layers.slope                S1 GRD slope-change core (2-epoch, static)
  change.lake / change.snow   .all (2020->2026) + .2021..2026 (Y vs Y-1)
                              gain in the layer's own colour (#2fa8ff lake /
                              #22e0c8 ice & snow) / loss red #ef4444,
                              only where BOTH epochs are clear (else no-data)
  aff                         least-squares grid(px) -> 3857 px, used to place
                              the live anomaly overlay (canvas -> setTransform)
  bounds / size               exact Leaflet imageOverlay placement
  stats                       per-year + year-over-year facts for the UI
  objects                     7 x 20 lake objects (table inventory)
  hunza                       label position (old oblique-image anchor)

Inputs: data/processed/yearly_epochs.npz (scripts/14) and slope_change.npz
(scripts/04).  No dummy data.
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import Affine, array_bounds
from rasterio.warp import Resampling, reproject
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

REF = RAW / "Shisper_2020_FeatureStack.tif"
YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]

# PROJ_LIB points at pyproj's proj.db (layout v3) which rasterio's PROJ rejects;
# a proj4 string needs no database lookup.
MERC = ("+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 "
        "+k=1 +units=m +nadgrids=@null +wktext +no_defs")

LAKE_C = (47, 168, 255, 205)        # #2fa8ff  (extent: lake)
SNOW_C = (34, 224, 200, 205)        # #22e0c8  (extent: ice & snow)
SLOPE_C = (245, 166, 35, 205)       # #f5a623
GAIN_LAKE = (47, 168, 255, 215)     # #2fa8ff  (change: lake gain)
GAIN_SNOW = (34, 224, 200, 215)     # #22e0c8  (change: snow gain)
LOSS_C = (239, 68, 68, 215)         # #ef4444  (change: loss, both layers)

PX_M2 = 100.0                       # 10 m x 10 m reference pixel


def b64_png(rgba: np.ndarray) -> str:
    """Palette PNG (<= 4 entries + per-index alpha).

    These masks are solid colours on transparency, so an indexed PNG with a
    tRNS alpha table renders identically to RGBA at ~40% of the size - which
    matters when 29 of them are inlined into one HTML file.
    """
    h, w, _ = rgba.shape
    alpha = rgba[..., 3]
    rgbkey = ((rgba[..., 0].astype(np.int32) << 16) |
              (rgba[..., 1].astype(np.int32) << 8) |
              rgba[..., 2].astype(np.int32))
    key = np.where(alpha > 0, rgbkey + 1, 0)          # 0 = transparent
    flat = key.ravel()
    fa = alpha.ravel()
    vals, inv = np.unique(flat, return_inverse=True)
    assert len(vals) <= 4, f"too many colours: {len(vals)}"
    pal, trns = [], []
    for v in vals:
        i = int(np.argmax(flat == v))
        if v == 0:
            pal += [0, 0, 0]
            trns.append(0)
        else:
            k = int(v) - 1
            pal += [(k >> 16) & 255, (k >> 8) & 255, k & 255]
            trns.append(int(fa[i]))
    im = Image.fromarray(inv.reshape(h, w).astype(np.uint8), "P")
    im.putpalette(pal + [0, 0, 0] * (256 - len(vals)))
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True,
            bits=1 if len(vals) <= 2 else 2, transparency=bytes(trns))
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    print("=" * 78)
    print("CRYOGUARD-PK | STEP 15 - EPSG:3857 evidence overlays (Leaflet)")
    print("=" * 78)

    with rasterio.open(REF) as ds:
        T = ds.transform
        W, H = ds.width, ds.height
        src_crs = ds.crs
    merc = CRS.from_string(MERC)

    # ---------------- destination grid (Web Mercator envelope) ---------------
    tf = Transformer.from_crs(src_crs.to_wkt(), "EPSG:3857", always_xy=True)
    xs, ys = [], []
    for c, r in ((0, 0), (W, 0), (0, H), (W, H)):
        x, y = T * (c, r)
        X, Y = tf.transform(x, y)
        xs.append(X)
        ys.append(Y)
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    res = max((maxx - minx) / W, (maxy - miny) / H)
    dst_w = int(np.ceil((maxx - minx) / res))
    dst_h = int(np.ceil((maxy - miny) / res))
    dst_t = Affine(res, 0.0, minx, 0.0, -res, maxy)
    print(f"[DST ] {dst_w}x{dst_h} @ {res:.3f} m/px  3857 "
          f"{minx:.1f} {miny:.1f} {minx + dst_w * res:.1f} {maxy - dst_h * res:.1f}")

    # exact image footprint -> WGS84 corner bounds for L.imageOverlay
    bw, bs, be, bn = array_bounds(dst_h, dst_w, dst_t)
    inv = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    lon_w, _ = inv.transform(bw, 0.0)
    lon_e, _ = inv.transform(be, 0.0)
    _, lat_s = inv.transform(0.0, bs)
    _, lat_n = inv.transform(0.0, bn)
    bounds = [[round(lat_s, 6), round(lon_w, 6)], [round(lat_n, 6), round(lon_e, 6)]]
    print(f"[BND ] {bounds}")

    # ---------------- grid(px) -> 3857 px affine (least squares) ------------
    pts, dst_px = [], []
    for cc in np.linspace(0, W, 17):
        for rr in np.linspace(0, H, 17):
            x, y = T * (cc, rr)
            X, Y = tf.transform(x, y)
            pts.append([cc, rr, 1.0])
            dst_px.append([(X - minx) / res, (maxy - Y) / res])
    coef, *_ = np.linalg.lstsq(np.array(pts), np.array(dst_px), rcond=None)
    resid = np.abs(np.array(pts) @ coef - np.array(dst_px))
    aff = [round(float(v), 6) for v in coef.T.ravel()]
    print(f"[AFF ] col' = {aff[0]}*col + {aff[1]}*row + {aff[2]}")
    print(f"       row' = {aff[3]}*col + {aff[4]}*row + {aff[5]}   "
          f"max {resid.max():.3f} px / mean {resid.mean():.3f} px")

    # ---------------- masks --------------------------------------------------
    ep = np.load(PROC / "yearly_epochs.npz", allow_pickle=True)
    meta = json.loads(str(ep["meta"]))
    lakes = {y: ep[f"lake_{y}"].astype(bool) for y in YEARS}
    snows = {y: ep[f"snow_{y}"].astype(bool) for y in YEARS}
    clears = {y: ep[f"clear_{y}"].astype(bool) for y in YEARS}
    scz = np.load(PROC / "slope_change.npz", allow_pickle=True)
    print(f"[IN  ] lakes {sum(int(lakes[y].sum()) for y in YEARS)} px, "
          f"snow {sum(int(snows[y].sum()) for y in YEARS)} px, "
          f"slope-core {int(scz['hotspot_core'].sum())} px")

    def warp(mask: np.ndarray) -> np.ndarray:
        out = np.zeros((dst_h, dst_w), np.uint8)
        reproject(source=mask.astype(np.uint8), destination=out,
                  src_transform=T, src_crs=src_crs,
                  dst_transform=dst_t, dst_crs=merc,
                  resampling=Resampling.nearest)
        return out

    def paint(layers) -> str:
        """layers: list of (mask, rgba color) painted in order."""
        rgba = np.zeros((dst_h, dst_w, 4), np.uint8)
        for mask, color in layers:
            w = warp(mask)
            rgba[w > 0] = color
        return b64_png(rgba)

    # ---------------- extent layers (per year) ------------------------------
    extent = {"lake": {}, "snow": {}}
    for y in YEARS:
        extent["lake"][str(y)] = paint([(lakes[y], LAKE_C)])
        extent["snow"][str(y)] = paint([(snows[y], SNOW_C)])
        print(f"[EXT ] {y}  lake {lakes[y].sum() * 1e-4:7.4f} km2   "
              f"snow {snows[y].sum() * 1e-4:7.3f} km2")
    extent["slope"] = paint([(scz["hotspot_core"], SLOPE_C)])
    print(f"[EXT ] slope-core {scz['hotspot_core'].sum() * 1e-4:.2f} km2 (static)")

    # ---------------- change layers (Y vs Y-1, and 2020 -> 2026) -----------
    change = {"lake": {}, "snow": {}}
    yoy = {}
    pairs = [(str(y), y, y - 1) for y in YEARS if y > 2020] + [("all", 2026, 2020)]

    def stats(a: np.ndarray, b: np.ndarray, ca: np.ndarray, cb: np.ndarray) -> dict:
        both = ca & cb
        gain = float((a & ~b & both).sum()) * 1e-4
        loss = float((b & ~a & both).sum()) * 1e-4
        return {"gain_km2": round(gain, 4), "loss_km2": round(loss, 4),
                "net_km2": round(gain - loss, 4),
                "nodata_km2": round(float((~both).sum()) * 1e-4, 1)}

    for key, ya, yb in pairs:
        ca, cb = clears[ya], clears[yb]
        both = ca & cb
        for kind, A, B in (("lake", lakes[ya], lakes[yb]),
                           ("snow", snows[ya], snows[yb])):
            gain, loss = A & ~B & both, B & ~A & both
            gain_c = GAIN_LAKE if kind == "lake" else GAIN_SNOW
            change[kind][key] = paint([(gain, gain_c), (loss, LOSS_C)])
            yoy.setdefault(key, {})[kind] = stats(A, B, ca, cb)
        print(f"[CHG ] {key:>3}  lake net {yoy[key]['lake']['net_km2']:+.4f} km2   "
              f"snow net {yoy[key]['snow']['net_km2']:+.4f} km2   "
              f"no-data {yoy[key]['lake']['nodata_km2']} km2")

    # ---------------- per-year stats ----------------------------------------
    years = {}
    for y in YEARS:
        m = dict(meta[str(y)])
        m["px_lake"] = int(lakes[y].sum())
        m["px_snow"] = int(snows[y].sum())
        years[str(y)] = m

    # ---------------- lake object inventory (top 20 per year) ---------------
    objs = ep["objects"] if "objects" in ep.files else np.zeros((0, 4))
    t2 = Transformer.from_crs(src_crs.to_wkt(), "EPSG:4326", always_xy=True)
    recs = []
    for y in YEARS:
        rows = [o for o in objs if int(o[0]) == y]
        rows.sort(key=lambda o: -o[1])
        month = int(years[str(y)]["date"][5:7])
        mn = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][month - 1]
        for i, o in enumerate(rows, 1):
            col, row = float(o[2]), float(o[3])
            x, y2 = T * (col + 0.5, row + 0.5)
            lon, lat = t2.transform(x, y2)
            recs.append({
                "year": y, "lake_id": f"{y}-{i:02d}",
                "area_km2": round(o[1] / 1e6, 4),
                "area_m2": round(float(o[1]), 1),
                "easting_m": round(x, 1), "northing_m": round(y2, 1),
                "lat": round(lat, 5), "lon": round(lon, 5),
                "col": int(col), "row": int(row),
                "month": month, "month_name": mn,
            })
    print(f"[OBJ ] {len(recs)} lake objects ({len(recs) // 7} per year)")

    # ---------------- Hunza label (old oblique-image anchor 47% / 56%) ------
    x, y2 = T * (0.47 * W, 0.56 * H)
    hlon, hlat = t2.transform(x, y2)

    out = {
        "bounds": bounds,
        "size": [dst_w, dst_h],
        "aff": aff,
        "res": round(res, 3),
        "layers": extent,
        "change": change,
        "stats": {"years": years, "yoy": yoy},
        "objects": recs,
        "hunza": [round(hlat, 5), round(hlon, 5)],
    }
    path = PROC / "evi.json"
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    n_png = (len(extent["lake"]) + len(extent["snow"]) + 1 +
             len(change["lake"]) + len(change["snow"]))
    print(f"[SAVED] {path}  {path.stat().st_size / 1e6:.2f} MB  ({n_png} PNGs)")


if __name__ == "__main__":
    main()
