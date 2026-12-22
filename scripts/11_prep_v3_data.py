"""
CryoGuard-PK | Step 11: Prediction payload for the functional dashboard
=======================================================================
outputs/dashboard/data_v3.json

Real model outputs embedded for in-browser prediction:
  - IF + AE (1/2 res) + deep-CNN (1/4 res) score grids (uint8 PNG, base64)
    255 = invalid; the deep CNN also ships its weights so the browser can
    replay the forward pass live on every click (step 16)
  - 5 input features (1/4 res, uint8 PNG, base64) with lo/hi decode ranges
  - score histograms (4096 bins) for IF / AE / deep-CNN / ensemble  -> live
    threshold slider recomputes category counts client-side
  - exact thresholds + exact category counts
  - 728 review objects (lon/lat via pyproj)  -> list view + map markers
  - 1500-point scatter sample (seed 42)       -> scatter chart
  - climate / scenes / manifest / metrics / lake+slope facts (JSON)
  - lat/lon grid for fast pixel -> WGS84 lookup (bilinear)

No dummy data: every number comes from the pipeline outputs.
"""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from pyproj import Transformer
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
DASH = ROOT / "outputs" / "dashboard"
BINS = 4096
SEED = 42


def b64_png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def hist_counts(hist: np.ndarray, ts: list[float]) -> list[int]:
    """Category counts [c1,c2,c3,c4] from a (0..1) histogram at thresholds ts.

    Bin containing t is included (floor rule) so a threshold sitting at the
    very top of the range (AE p99) never returns a zero Urgent count.
    """
    cum = np.concatenate([[0], np.cumsum(hist[::-1])])[::-1]   # cum[i] = # >= bin i

    def ge(t):
        i = min(int(np.floor(t * BINS)), BINS - 1)
        return int(cum[i])

    c4 = ge(ts[2])
    c3 = ge(ts[1]) - c4
    c2 = ge(ts[0]) - c3 - c4
    c1 = int(hist.sum()) - c2 - c3 - c4
    return [c1, c2, c3, c4]


def main() -> None:
    payload: dict = {}

    # ---------------- georeference ----------------
    geo = json.loads((DASH / "geo.json").read_text(encoding="utf-8"))
    payload["geo"] = geo

    # lat/lon grid (bilinear lookup from raster row/col)
    with rasterio.open(RAW / "Shisper_2022_TrueColor.tif") as ds:
        affine = ds.transform
        W, H = ds.width, ds.height
    tr = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    step = 64
    cols = list(range(0, W, step)) + [W - 1]
    rows = list(range(0, H, step)) + [H - 1]
    lons = np.zeros((len(rows), len(cols)))
    lats = np.zeros((len(rows), len(cols)))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            x, y = affine * (c + 0.5, r + 0.5)
            lo, la = tr.transform(x, y)
            lons[i, j], lats[i, j] = lo, la
    payload["llgrid"] = {
        "cols": cols, "rows": rows,
        "lons": np.round(lons, 6).tolist(),
        "lats": np.round(lats, 6).tolist(),
    }

    # ---------------- anomaly grids ----------------
    an = np.load(PROC / "anomaly.npz", allow_pickle=True)
    ae = np.load(PROC / "anomaly_ae.npz", allow_pickle=True)
    dlz = np.load(PROC / "anomaly_dl.npz", allow_pickle=True)   # step 16 (deep CNN)
    unz = np.load(PROC / "anomaly_un.npz", allow_pickle=True)   # step 17 (ResU-Net)
    val = an["valid"]
    thr_if = [round(float(v), 6) for v in an["thresholds"]]

    if2d = np.full(val.shape, 255, np.uint8)
    if2d[val] = np.clip(np.round(an["score"] * 254), 0, 254).astype(np.uint8)
    ae2d = np.full(val.shape, 255, np.uint8)
    ae2d[val] = np.clip(np.round(ae["score"][val] * 254), 0, 254).astype(np.uint8)

    # deep CNN score lives at 1/4 res (234x784 cells), 255 = not scored
    dl_cell = dlz["score"]
    dl8 = np.full(dl_cell.shape, 255, np.uint8)
    ok = ~np.isnan(dl_cell)
    dl8[ok] = np.clip(np.round(dl_cell[ok] * 254), 0, 254).astype(np.uint8)

    # Residual U-Net (step 17) shares the same 1/4-res cell grid
    un_cell = unz["score"]
    un8 = np.full(un_cell.shape, 255, np.uint8)
    oku = ~np.isnan(un_cell)
    un8[oku] = np.clip(np.round(un_cell[oku] * 254), 0, 254).astype(np.uint8)

    h2 = (slice(None, None, 2), slice(None, None, 2))
    payload["grid"] = {
        "w": int(if2d.shape[1]), "h": int(if2d.shape[0]),
        "sw": int(if2d.shape[1] // 2), "sh": int(if2d.shape[0] // 2),
        "dw": int(dl_cell.shape[1]), "dh": int(dl_cell.shape[0]),
        "if": b64_png(if2d[h2]),
        "ae": b64_png(ae2d[h2]),
        "dl": b64_png(dl8),
        "un": b64_png(un8),
    }

    # deep CNN + ResU-Net scores on the full-res valid basis (cell -> pixels)
    FSTEP = 4
    dl_full = np.repeat(np.repeat(dl_cell, FSTEP, 0), FSTEP, 1
                        )[:val.shape[0], :val.shape[1]]
    flat_dl = dl_full[val].astype(np.float32)
    assert not np.isnan(flat_dl).any(), "valid px without a deep-CNN cell"
    un_full = np.repeat(np.repeat(un_cell, FSTEP, 0), FSTEP, 1
                        )[:val.shape[0], :val.shape[1]]
    flat_un = un_full[val].astype(np.float32)
    assert not np.isnan(flat_un).any(), "valid px without a ResU-Net cell"

    # exact category counts (defaults)
    cat_if = an["category"]
    cat_ae = ae["category"]
    counts_if = [int((cat_if == c).sum()) for c in range(1, 5)]
    counts_ae = [int((cat_ae == c).sum()) for c in range(1, 5)]

    # deep CNN: thresholds / histogram / counts on the pixel basis
    thr_dl = [round(float(v), 6) for v in np.percentile(flat_dl, [70, 90, 99])]
    hist_dl, _ = np.histogram(flat_dl, bins=BINS, range=(0, 1))
    cat_dl = np.digitize(flat_dl, thr_dl) + 1
    counts_dl = [int((cat_dl == c).sum()) for c in range(1, 5)]

    # Residual U-Net: thresholds / histogram / counts (same pixel basis)
    thr_un = [round(float(v), 6) for v in np.percentile(flat_un, [70, 90, 99])]
    hist_un, _ = np.histogram(flat_un, bins=BINS, range=(0, 1))
    cat_un = np.digitize(flat_un, thr_un) + 1
    counts_un = [int((cat_un == c).sum()) for c in range(1, 5)]

    # ensemble (pixel-wise mean of IF + AE + deep-CNN + ResU-Net scores)
    ens = np.zeros(int(val.sum()), np.float32)
    ens[:] = (an["score"] + ae["score"][val] + flat_dl + flat_un) / 4
    thr_ae = [round(float(v), 6) for v in np.percentile(ae["score"][val], [70, 90, 99])]
    thr_ens = [round(float(v), 6) for v in np.percentile(ens, [70, 90, 99])]

    hist_if, _ = np.histogram(an["score"], bins=BINS, range=(0, 1))
    hist_ae, _ = np.histogram(ae["score"][val], bins=BINS, range=(0, 1))
    hist_ens, _ = np.histogram(ens, bins=BINS, range=(0, 1))
    cat_ens = np.digitize(ens, thr_ens) + 1
    counts_ens = [int((cat_ens == c).sum()) for c in range(1, 5)]

    wjson = json.loads(
        (PROC / "deep_cnn_weights.json").read_text(encoding="utf-8"))
    unwjson = json.loads(
        (PROC / "resunet_weights.json").read_text(encoding="utf-8"))

    payload["models"] = {
        "if": {
            "name": "IsolationForest",
            "params": "n_estimators=200, contamination=auto, random_state=42",
            "train_px": 150000,
            "thresholds": thr_if,
            "counts": counts_if,
            "hist": hist_if.astype(int).tolist(),
        },
        "ae": {
            "name": "CNN Autoencoder",
            "params": "16ch, 32x32 patches, 8000 patches, 15 epochs, MSE score",
            "params_n": 97592,
            "train_patches": 8000,
            "epochs": 15,
            "thresholds": thr_ae,
            "counts": counts_ae,
            "hist": hist_ae.astype(int).tolist(),
        },
        "dl": {
            "name": "Deep CNN (live)",
            "params": "5ch, 16x16 cells (640 m), 8000 cells, 15 epochs, "
                      "MSE score, forward pass replayed in-browser",
            "params_n": int(wjson["params_n"]),
            "train_cells": 8000,
            "epochs": 15,
            "patch": int(wjson["patch"]),
            "thresholds": thr_dl,
            "counts": counts_dl,
            "hist": hist_dl.astype(int).tolist(),
            "weights": wjson,
        },
        "un": {
            "name": "Residual U-Net (live)",
            "params": "residual U-Net AE, 16x16 cells (640 m), BatchNorm + "
                      "skip connections + dropout, AdamW, 25 epochs, "
                      "MSE score, forward pass replayed in-browser",
            "params_n": int(unwjson["params_n"]),
            "train_cells": 8000,
            "epochs": 25,
            "patch": int(unwjson["patch"]),
            "macs": int(unwjson["macs"]),
            "thresholds": thr_un,
            "counts": counts_un,
            "hist": hist_un.astype(int).tolist(),
            "weights": unwjson,
        },
        "ens": {
            "name": "Ensemble (mean)",
            "params": "pixel-wise mean of IF, AE, deep-CNN and ResU-Net scores",
            "thresholds": thr_ens,
            "counts": counts_ens,
            "hist": hist_ens.astype(int).tolist(),
        },
        "bins": BINS,
        "valid_px": int(val.sum()),
    }

    # ---------------- features (1/4 res) ----------------
    scz = np.load(PROC / "slope_change.npz", allow_pickle=True)
    cube = np.load(PROC / "Shisper_2022_Cube.npz", allow_pickle=True)
    bl = list(cube["bands"])
    feats = [
        ("abs_dVV", np.abs(scz["dVV"]), "dB"),
        ("abs_dVH", np.abs(scz["dVH"]), "dB"),
        ("dNDSI", scz["dNDSI"], ""),
        ("slope", cube["data"][bl.index("DEM_Slope")], "deg"),
        ("elev", cube["data"][bl.index("DEM_Elevation")], "m"),
    ]
    fstep = 4
    fnames, franges, fpngs = [], [], []
    for name, arr, unit in feats:
        small = arr[::fstep, ::fstep]
        fin = np.isfinite(small)
        lo, hi = np.nanpercentile(small, [1, 99])
        enc = np.full(small.shape, 255, np.uint8)
        enc[fin] = np.clip(np.round((small[fin] - lo) / (hi - lo + 1e-9) * 254),
                           0, 254).astype(np.uint8)
        fnames.append(name)
        franges.append({"lo": round(float(lo), 4), "hi": round(float(hi), 4),
                        "unit": unit})
        fpngs.append(b64_png(enc))
    payload["feat"] = {
        "step": fstep,
        "shape": [int(feats[0][1][::fstep, ::fstep].shape[0]),
                  int(feats[0][1][::fstep, ::fstep].shape[1])],
        "names": fnames, "ranges": franges, "png": fpngs,
    }

    # ---------------- review objects (728) ----------------
    lab, nobj = ndimage.label(cat_if >= 3)
    sizes = np.bincount(lab.ravel())
    objs = ndimage.find_objects(lab)
    # per-object stats from full-res IF score map
    score2d = np.zeros(val.shape, np.float32)
    score2d[val] = an["score"]
    mx = ndimage.maximum(score2d, lab, index=np.arange(1, nobj + 1))
    cen = ndimage.center_of_mass(np.ones_like(lab), lab, np.arange(1, nobj + 1))
    # mean evidence per object (reuse slope_change / cube at stride for speed)
    dVVm = np.where(np.isfinite(scz["dVV"]), scz["dVV"], 0)
    dNDSIm = np.where(np.isfinite(scz["dNDSI"]), scz["dNDSI"], 0)
    m_dvv = ndimage.mean(dVVm, lab, index=np.arange(1, nobj + 1))
    m_dnsi = ndimage.mean(dNDSIm, lab, index=np.arange(1, nobj + 1))

    rows_out = []
    order = np.argsort(sizes[1:])[::-1] + 1
    for oid in order:
        sz = int(sizes[oid])
        if sz < 50:
            break
        r, c = cen[oid - 1]
        x, y = affine * (c + 0.5, r + 0.5)
        lo, la = tr.transform(x, y)
        rows_out.append({
            "rank": len(rows_out) + 1,
            "cat": 3 if mx[oid - 1] < thr_if[2] else 4,
            "area": round(sz * 1e-4, 4),
            "score": round(float(mx[oid - 1]), 4),
            "dvv": round(float(m_dvv[oid - 1]), 2),
            "dnsi": round(float(m_dnsi[oid - 1]), 3),
            "lat": round(la, 5), "lon": round(lo, 5),
            "row": int(r), "col": int(c),
        })
    payload["objects"] = {
        "total": len(rows_out),
        "area": round(sum(o["area"] for o in rows_out), 2),
        "top40": round(sum(o["area"] for o in rows_out[:40]), 2),
        "rows": rows_out,
    }

    # ---------------- scatter sample ----------------
    rng = np.random.default_rng(SEED)
    flat_if = an["score"]
    flat_ae = ae["score"][val]
    flat_en = ens
    flat_cat = cat_if[val]
    idx = rng.choice(val.sum(), 1500, replace=False)
    payload["scatter"] = {
        "if": np.round(flat_if[idx], 4).tolist(),
        "ae": np.round(flat_ae[idx], 4).tolist(),
        "dl": np.round(flat_dl[idx], 4).tolist(),
        "un": np.round(flat_un[idx], 4).tolist(),
        "ens": np.round(flat_en[idx], 4).tolist(),
        "cat": flat_cat[idx].astype(int).tolist(),
    }

    # ---------------- context tables (real outputs) ----------------
    clim = pd.read_csv(PROC / "climate_scalars.csv").iloc[0]
    payload["climate"] = {
        "t20": float(clim["Temp_2020_C"]), "p20": float(clim["Precip_2020_mm"]),
        "t22": float(clim["Temp_2022_C"]), "p22": float(clim["Precip_2022_mm"]),
    }
    scenes = pd.read_csv(OUT / "scene_dates.csv")
    payload["scenes"] = scenes.to_dict(orient="records")
    man = pd.read_csv(OUT / "data_manifest.csv")
    payload["manifest"] = man.to_dict(orient="records")
    met = pd.read_csv(OUT / "ae_vs_iforest_metrics.csv")
    payload["metrics"] = {str(r.metric): float(r.value) for r in met.itertuples()}
    dlm = pd.read_csv(OUT / "dl_vs_baselines_metrics.csv")
    payload["metrics"].update({
        "dl_" + str(r.metric): float(r.value)
        for r in dlm.itertuples()
        if str(r.metric) in ("spearman_dl_if", "spearman_dl_ae",
                             "top1pct_jaccard_dl_if", "urgent_jaccard_dl_if")})
    unm = pd.read_csv(OUT / "un_vs_baselines_metrics.csv")
    payload["metrics"].update({
        "un_" + str(r.metric): float(r.value)
        for r in unm.itertuples()
        if str(r.metric) in ("spearman_un_if", "spearman_un_ae",
                             "top1pct_jaccard_un_if", "urgent_jaccard_un_if")})
    # parallel & distributed computing benchmark results (step 18)
    perf_file = OUT / "perf" / "perf_summary.json"
    if perf_file.exists():
        payload["perf"] = json.loads(perf_file.read_text(encoding="utf-8"))
    t2 = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    rev = pd.read_csv(OUT / "anomaly_review_list.csv")
    recs = json.loads(rev.to_json(orient="records"))
    lo, la = t2.transform(rev["easting_m"].values, rev["northing_m"].values)
    for i, r in enumerate(recs):
        r["lon"] = round(float(lo[i]), 5)
        r["lat"] = round(float(la[i]), 5)
    payload["review"] = recs
    hot = pd.read_csv(OUT / "slope_hotspots.csv")
    # easting/northing -> lon/lat
    t2 = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    lo, la = t2.transform(hot["easting_m"].values, hot["northing_m"].values)
    recs = json.loads(hot.to_json(orient="records"))
    for i, r in enumerate(recs):
        r["lon"] = round(float(lo[i]), 5)
        r["lat"] = round(float(la[i]), 5)
    payload["hotspots"] = recs

    # ---------------- evidence overlays + 7-year lake/snow epochs -----------
    evi_path = PROC / "evi.json"
    if evi_path.exists():
        evi = json.loads(evi_path.read_text(encoding="utf-8"))
        payload["evi"] = evi
        yrs = evi["stats"]["years"]
        payload["lake"] = {
            "series": [{"y": int(y), "km2": yrs[y]["lake_km2"],
                        "date": yrs[y]["date"], "cloud": yrs[y]["cloud_aoi"],
                        "n": yrs[y]["n_lakes"], "px": yrs[y]["px_lake"]}
                       for y in sorted(yrs, key=int)],
            "yoy": evi["stats"]["yoy"],
            "objects": len(evi["objects"]),
        }
        payload["snow"] = {
            "series": [{"y": int(y), "km2": yrs[y]["snow_km2"],
                        "date": yrs[y]["date"], "clear": yrs[y]["clear_pct"],
                        "px": yrs[y]["px_snow"]}
                       for y in sorted(yrs, key=int)],
            "yoy": evi["stats"]["yoy"],
        }
        payload["lake_objects"] = evi["objects"]
        s = payload["lake"]["series"]
        payload["lake"]["km20"] = s[0]["km2"]
        payload["lake"]["km22"] = s[1]["km2"]
        payload["lake"]["km_first"] = s[0]["km2"]
        payload["lake"]["km_last"] = s[-1]["km2"]
        payload["lake"]["delta_pct"] = round(
            (s[-1]["km2"] - s[0]["km2"]) / s[0]["km2"] * 100, 1)
        allc = evi["stats"]["yoy"].get("all", {}).get("lake", {})
        payload["lake"]["gain"] = int(round(allc.get("gain_km2", 0) * 1e4))
        payload["lake"]["loss"] = int(round(allc.get("loss_km2", 0) * 1e4))
        print(f"[EVI ] {len(evi['layers']['lake'])} years x 2 layers + "
              f"{len(evi['change']['lake'])} change frames, bounds {evi['bounds']}")
        print(f"[LAKE] " + "  ".join(f"{p['y']}:{p['km2']:.3f}" for p in s))
    else:
        payload["lake"] = {"series": [], "km20": 0.0, "km22": 0.0,
                           "gain": 0, "loss": 0, "delta_pct": 0.0, "yoy": {}}
        payload["snow"] = {"series": [], "yoy": {}}
        payload["lake_objects"] = []
        print("[EVI ] WARNING data/processed/evi.json missing - run scripts/15 first")
    payload["slope"] = {
        "core_px": int(scz["hotspot_core"].sum()),
        "core_km2": round(float(scz["hotspot_core"].sum()) * 1e-4, 2),
        "hot_px": int(scz["hotspot"].sum()),
        "snow_px": int(scz["hotspot_snow"].sum()),
        "dvvmu": round(float(np.nanmean(scz["dVV"][scz["hotspot_core"]])), 2)
        if scz["hotspot_core"].any() else 0.0,
    }

    # ---------------- continuous 2020 -> 2026 timeline (real, fetched once) ----
    tl_path = OUT / "timeline_2020_2026.json"
    if tl_path.exists():
        tl = json.loads(tl_path.read_text(encoding="utf-8"))
        payload["timeline"] = {"meta": tl["meta"], "years": tl["years"]}
        payload["monthly_climate"] = tl["months"]      # 83 real months 2020-01..2026-11
        # lake objects already carry their true acquisition month (per epoch, from evi.json)
        m = tl["meta"]
        print(f"[TL ] {m['range']} ({len(tl['months'])} months, {m['n_days']} ERA5 days, "
              f"S2 {m['s2_n']} / S1 {m['s1_n']} scenes)")
    else:
        print("[TL ] WARNING outputs/timeline_2020_2026.json missing - "
              "run scripts/13_fetch_timeline.py first")

    out = DASH / "data_v3.json"
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"[SAVED] {out}  {out.stat().st_size/1e6:.2f} MB")
    print(f"[IF ] thresholds {thr_if} counts {counts_if}")
    print(f"[AE ] thresholds {thr_ae} counts {counts_ae}")
    print(f"[DL ] thresholds {thr_dl} counts {counts_dl}")
    print(f"[UN ] thresholds {thr_un} counts {counts_un}")
    print(f"[ENS] thresholds {thr_ens} counts {payload['models']['ens']['counts']}")
    print(f"[OBJ] {len(rows_out)} objects, top40={payload['objects']['top40']} km2")


if __name__ == "__main__":
    main()
