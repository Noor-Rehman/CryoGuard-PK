"""
CryoGuard-PK | Step 14: yearly Sentinel-2 epochs 2020 -> 2026
=============================================================
Proposal Sec 7.2 ("lake masks and lake area/shoreline trajectories") extended
across the whole 2020-2026 monitoring window.

One melt-season Sentinel-2 L2A scene per year (tile T43SDA), season-matched:
closest day-of-year to the reference epoch 2020-08-23 among Jul-Sep scenes
with tile cloud <= 12%, so the 7 epochs are comparable year over year.

Radiometric consistency (the reason this script exists):
  processing baseline < 04.00 stores  DN = rho * 10000
  processing baseline >= 04.00 stores DN = rho * 10000 + BOA_ADD_OFFSET
  (offset is -1000)  ->  without removing it every post-2022 NIR test fails
  and the lake mask collapses to zero.  We read BOA_ADD_OFFSET out of each
  scene's MTD_MSIL2A.xml and work in DN' = DN + offset, which is exactly the
  scale the provider's 2020/2022 FeatureStack is already on.

Clouds (SCL, 20 m): clear = SCL in {2,4,5,6,7,11}; excluded = {0,1,3,8,9,10}
  (class 2 "dark area" is shadowed snow here, not cloud - it stays clear).
  Both the lake and the snow mask require clear sky, and year-over-year
  change is only computed where BOTH epochs are clear (else transparent
  no-data).

Rules (identical thresholds to scripts/03_lake_change.py - proposal 7.3):
  lake : NDWI > 0  &  recon-NIR < 800  &  DEM_Slope < 15 deg  &  >= 5 px
  snow : NDSI >= 0.45  &  clear sky

Outputs:
  data/processed/yearly_epochs.npz
    lake_2020 .. lake_2026   bool (934, 3133)
    snow_2020 .. snow_2026   bool (934, 3133)
    clear_2020 .. clear_2026 bool (934, 3133)
    objects                  (n, 4) -> year, area_m2, col, row   (top 20 / year)
    meta / dates             json strings
  data/processed/_s2cache/   raw grid-aligned DN (int16) - re-runs are offline
"""

import datetime
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine, array_bounds
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
CACHE = PROC / "_s2cache"
CACHE.mkdir(exist_ok=True)

REF = RAW / "Shisper_2020_FeatureStack.tif"
TILE = "T43SDA"
AOI = (74.4423, 36.3904, 74.7908, 36.4722)          # W, S, E, N
UA = {"User-Agent": "CryoGuard-PK/1.0"}

NDWI_THRESHOLD = 0.0
NIR_MAX = 800.0
SLOPE_MAX = 15.0
MIN_LAKE_PX = 5
PIXEL_AREA_M2 = 100.0
NDSI_SNOW = 0.45
# SCL classes that count as clear sky.  0 no-data, 1 saturated, 3 cloud shadow,
# 8 cloud, 9 cirrus, 10 thin cirrus are excluded.  Class 2 ("dark area") is
# shadowed snow in this AOI (B03 median 2609, NDSI median 0.635) - NOT cloud -
# so it stays clear; excluding it wrongly removed 14-20% of the AOI.
CLEAR_SCL = (2, 4, 5, 6, 7, 11)

YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
TARGET_DOY = 235          # day-of-year of the reference epoch 2020-08-23


# ----------------------------------------------------------------- networking
def _http(url, data=None, timeout=60, hdrs=None):
    h = dict(UA)
    if hdrs:
        h.update(hdrs)
    with urllib.request.urlopen(
            urllib.request.Request(url, data=data, headers=h), timeout=timeout) as r:
        return r.read()


def stac_search(d0, d1, tries=3):
    body = {"collections": ["sentinel-2-l2a"], "bbox": list(AOI),
            "datetime": f"{d0}T00:00:00Z/{d1}T23:59:59Z", "limit": 200}
    last = None
    for _ in range(tries):
        try:
            feats = json.loads(_http(
                "https://planetarycomputer.microsoft.com/api/stac/v1/search",
                json.dumps(body).encode(), 90,
                {"Content-Type": "application/json"}))["features"]
            return [f for f in feats if TILE in f["assets"].get("B03", {}).get("href", "")]
        except Exception as e:                                    # noqa: BLE001
            last = e
            time.sleep(3)
    raise RuntimeError(f"STAC search failed: {last!r}")


def sign(href, tries=3):
    u = ("https://planetarycomputer.microsoft.com/api/sas/v1/sign?href="
         + urllib.parse.quote(href, safe=""))
    last = None
    for _ in range(tries):
        try:
            return json.loads(_http(u, timeout=40))["href"]
        except Exception as e:                                    # noqa: BLE001
            last = e
            time.sleep(2)
    raise RuntimeError(f"sign failed: {last!r}")


# ------------------------------------------------------------- grid alignment
with rasterio.open(REF) as _ref:
    REF_T = _ref.transform
    REF_W, REF_H = _ref.width, _ref.height
    REF_CRS = _ref.crs
RB = array_bounds(REF_H, REF_W, REF_T)          # w, s, e, n  (UTM 43N)
MERC = ("+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 "
        "+k=1 +units=m +nadgrids=@null +wktext +no_defs")


def scene_offsets(item):
    """BOA_ADD_OFFSET per band name from the scene's MTD_MSIL2A.xml (cached)."""
    meta_path = CACHE / (re.sub(r"[^A-Za-z0-9]+", "_", item["id"]) + "_mta.json")
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    href = (item["assets"].get("product-metadata", {}).get("href")
            or item["assets"]["B03"]["href"].split(".SAFE")[0] + ".SAFE/MTD_MSIL2A.xml")
    out = {"offsets": {}, "quant": 10000.0, "baseline": None, "rcf": None}
    try:
        txt = _http(sign(href), timeout=40).decode("utf-8", "replace")
        bl = re.findall(r"<PROCESSING_BASELINE>([^<]+)<", txt)
        rc = re.findall(r"<Reflectance_Conversion>\s*<U>([^<]+)</U>", txt, re.S)
        out["baseline"] = bl[0] if bl else None
        out["rcf"] = float(rc[0]) if rc else None
        q = re.findall(r"<BOA_QUANTIFICATION_VALUE[^>]*>([^<]+)<", txt)
        if q:
            out["quant"] = float(q[0])
        # band_id order in the L2A MTD: 0=B01 1=B02 2=B03 3=B04 ... 7=B08 11=B11
        names = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08",
                 "B8A", "B09", "B10", "B11", "B12"]
        for bid, val in re.findall(
                r'<BOA_ADD_OFFSET band_id="(\d+)">(-?\d+)</BOA_ADD_OFFSET>', txt):
            i = int(bid)
            if i < len(names):
                out["offsets"][names[i]] = int(val)
    except Exception as e:                                        # noqa: BLE001
        out["error"] = repr(e)[:160]
    meta_path.write_text(json.dumps(out), encoding="utf-8")
    return out


def read_band(item, band, resample):
    """Grid-aligned raw DN (int16) for one S2 band - cached on disk."""
    key = re.sub(r"[^A-Za-z0-9]+", "_", item["id"]) + f"_{band}.npy"
    p = CACHE / key
    if p.exists():
        return np.load(p)
    signed = sign(item["assets"][band]["href"])
    last = None
    for _ in range(2):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                              CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
                with rasterio.open("/vsicurl/" + signed) as ds:
                    win = from_bounds(*RB, ds.transform)
                    c0 = int(np.floor(win.col_off)) - 1
                    r0 = int(np.floor(win.row_off)) - 1
                    c1 = int(np.ceil(win.col_off + win.width)) + 1
                    r1 = int(np.ceil(win.row_off + win.height)) + 1
                    c0, r0 = max(0, c0), max(0, r0)
                    c1, r1 = min(ds.width, c1), min(ds.height, r1)
                    arr = ds.read(1, window=((r0, r1), (c0, c1)))
                    src_t = ds.transform * Affine.translation(c0, r0)
                    nod = ds.nodata
                    res = ds.res[0]
            a = arr.astype("float32")
            if nod is not None:
                a[a == nod] = 0
            a[a < 0] = 0
            out = np.zeros((REF_H, REF_W), dtype="float32")
            if abs(res - 10.0) < 0.01:
                # 10 m bands land exactly on the reference grid (integer window)
                dc = (RB[0] - src_t.c) / 10.0          # col = (dst_left - src_left)/px
                dr = (src_t.f - RB[3]) / 10.0          # row = (src_top  - dst_top )/px
                ci, ri = int(round(dc)), int(round(dr))
                assert abs(dc - ci) < 0.05 and abs(dr - ri) < 0.05, (dc, dr)
                patch = a[ri:ri + REF_H, ci:ci + REF_W]
                assert patch.shape == (REF_H, REF_W), patch.shape
                out[:] = patch
            else:
                reproject(source=a, destination=out,
                          src_transform=src_t, src_crs=REF_CRS,
                          dst_transform=REF_T, dst_crs=REF_CRS,
                          resampling=resample)
            out[out <= 0] = 0                 # fill / no-data
            np.save(p, out.astype("int16"))
            return out.astype("int16")
        except Exception as e:                                    # noqa: BLE001
            last = e
            time.sleep(3)
    raise RuntimeError(f"{band} read failed: {last!r}")


def _doy(dt):
    return datetime.date(int(dt[0:4]), int(dt[5:7]), int(dt[8:10])).timetuple().tm_yday


def pick_scene(year):
    """Season-matched pick: closest day-of-year to the 2020-08-23 reference
    among Jul-Sep scenes with tile cloud <= 12%; else least cloudy Jul-Sep
    scene; else least cloudy scene of the widened window."""
    cands = stac_search(f"{year}-07-01", f"{year}-09-30")
    if not cands:
        cands = stac_search(f"{year}-05-01", f"{year}-10-31")
    if not cands:
        raise RuntimeError(f"no S2 scene for {year}")

    def cloud(f):
        c = f["properties"].get("eo:cloud_cover")
        return 999.0 if c is None else float(c)

    jul_sep = [f for f in cands
               if f["properties"].get("datetime", "")[5:7] in ("07", "08", "09")]
    pool = jul_sep or cands
    ok = [f for f in pool if cloud(f) <= 12.0]
    if ok:
        best = min(ok, key=lambda f: abs(_doy(f["properties"]["datetime"]) - TARGET_DOY))
    else:
        best = min(pool, key=cloud)
        if cloud(best) > 40:
            best = min(cands, key=cloud)
    return best, len(cands)


# ------------------------------------------------------------------ the masks
def ratios(g, o):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (g - o) / (g + o)
    r[~np.isfinite(r)] = np.nan
    return r


def lake_mask(ndwi, nir, slope):
    m = (np.isfinite(ndwi) & (ndwi > NDWI_THRESHOLD) & (nir < NIR_MAX)
         & (slope < SLOPE_MAX) & (nir > 0))
    lab, n = ndimage.label(m)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= MIN_LAKE_PX
        keep[0] = False
        m = keep[lab]
    return m


def objects(mask, year, rows):
    lab, n = ndimage.label(mask)
    if not n:
        return
    sizes = np.bincount(lab.ravel())
    ids = np.argsort(sizes[1:])[::-1][:20] + 1
    for oid in ids:
        if sizes[oid] < MIN_LAKE_PX:
            continue
        ys, xs = np.where(lab == oid)
        rows.append((year, float(sizes[oid] * PIXEL_AREA_M2),
                     float(np.median(xs)), float(np.median(ys))))


def main():
    print("=" * 78)
    print("CRYOGUARD-PK | STEP 14 - yearly S2 epochs 2020..2026 (lake + snow)")
    print(f"grid {REF_W}x{REF_H} @10m | NDWI>0 & NIR<{NIR_MAX} & slope<{SLOPE_MAX}"
          f" & >= {MIN_LAKE_PX}px | NDSI>={NDSI_SNOW} & clear sky")
    print("=" * 78)

    cube = np.load(PROC / "Shisper_2020_Cube.npz", allow_pickle=True)
    cb = list(cube["bands"])
    slope = cube["data"][cb.index("DEM_Slope")]

    lakes, snows, clears, meta, objs = {}, {}, {}, {}, []
    dates = {}

    for year in YEARS:
        t0 = time.time()
        item, n_cand = pick_scene(year)
        dt = item["properties"]["datetime"][:10]
        cloud = item["properties"].get("eo:cloud_cover")
        mta = scene_offsets(item)
        off = mta.get("offsets", {})
        dates[year] = dt

        g = read_band(item, "B03", Resampling.bilinear).astype("float32")
        nir = read_band(item, "B08", Resampling.bilinear).astype("float32")
        sw = read_band(item, "B11", Resampling.bilinear).astype("float32")
        scl = read_band(item, "SCL", Resampling.nearest)

        # DN = rho*10000 (+ BOA_ADD_OFFSET since PB 04.00)  ->  strip the offset
        for arr, key in ((g, "B03"), (nir, "B08"), (sw, "B11")):
            arr[arr <= 0] = np.nan            # fill / no-data
            arr += off.get(key, 0)            # PB<04 has no offset -> +0

        ndwi, ndsi = ratios(g, nir), ratios(g, sw)
        clear = np.isin(scl, CLEAR_SCL)

        lk = lake_mask(ndwi, nir, slope) & clear
        sn = np.isfinite(ndsi) & (ndsi >= NDSI_SNOW) & clear

        lakes[year], snows[year], clears[year] = lk, sn, clear
        objects(lk, year, objs)

        aoi_cloud = float(np.mean(~clear)) * 100
        meta[str(year)] = {
            "date": dt, "cloud_tile": cloud, "cloud_aoi": round(aoi_cloud, 2),
            "baseline": mta.get("baseline"), "offset": off.get("B03", 0),
            "candidates": n_cand, "source": "S2-L2A " + TILE,
            "lake_km2": round(float(lk.sum()) * 1e-4, 4),
            "snow_km2": round(float(sn.sum()) * 1e-4, 3),
            "clear_pct": round(float(clear.mean()) * 100, 1),
            "n_lakes": int(ndimage.label(lk)[1]),
        }
        print(f"[{year}] {dt} bl={mta.get('baseline')} off={off.get('B03', 0):+d} "
              f"tile-cld {cloud:5.2f}% aoi-cld {aoi_cloud:4.1f}% | "
              f"lake {lk.sum()*1e-4:7.4f} km2 ({int(lk.sum()):5d}px, "
              f"{meta[str(year)]['n_lakes']:3d} obj) | "
              f"snow {sn.sum()*1e-4:7.3f} km2 | {time.time()-t0:5.1f}s")

    out = {f"lake_{y}": lakes[y].astype(bool) for y in YEARS}
    out.update({f"snow_{y}": snows[y].astype(bool) for y in YEARS})
    out.update({f"clear_{y}": clears[y].astype(bool) for y in YEARS})
    out["meta"] = json.dumps(meta, separators=(",", ":"))
    out["dates"] = json.dumps(dates, separators=(",", ":"))
    out["objects"] = np.array(objs, dtype="float64") if objs else np.zeros((0, 4))
    path = PROC / "yearly_epochs.npz"
    np.savez_compressed(path, **out)
    print(f"[SAVED] {path}  {path.stat().st_size/1e6:.2f} MB")

    print("-" * 78)
    print("  year-over-year lake change (both epochs required clear for change)")
    prev = None
    for y in YEARS:
        a, c = lakes[y], clears[y]
        if prev is not None:
            both = c & pc
            gain = float((a & ~prev & both).sum()) * 1e-4
            loss = float((prev & ~a & both).sum()) * 1e-4
            print(f"    {y}: gain {gain:+.4f}  loss {loss:+.4f}  "
                  f"net {gain - loss:+.4f} km2   (no-data "
                  f"{(~both).sum()*1e-4:5.1f} km2)")
        prev, pc = a, c


if __name__ == "__main__":
    main()
