"""
CryoGuard-PK | Step 12: Functional Dashboard v3 (multi-view SPA)
================================================================
outputs/dashboard/index.html   single self-contained offline file

  - every sidebar tab + navbar pill opens a real view
  - notification bell -> real evidence alerts
  - settings: live threshold sliders -> donut / counts / alerts / charts
  - in-browser prediction: embedded IF + AE score grids, click a pixel
    on the map -> score, category, features, lat/lon (homography inverse)
  - sortable / filterable tables + CSV / JSON export (Blob)
  - charts drawn as SVG in the application theme, all series real

Layout target: 1920x1080 @150% -> ~1280x610 CSS px, one screen, no scroll.
"""

import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "outputs" / "dashboard"
ASSETS = DASH / "assets"
PROC = ROOT / "data" / "processed"
OUTS = ROOT / "outputs"
S = ROOT / "scripts"


# ---------------------------------------------------------------- icons
ICONS = {
    "home": '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h5v-6h4v6h5V10"/>',
    "pin": '<path d="M12 21s-7-5.7-7-11a7 7 0 1114 0c0 5.3-7 11-7 11z"/><circle cx="12" cy="10" r="2.4"/>',
    "bars": '<path d="M5 20v-6M10 20V5M15 20v-9M20 20V8"/>',
    "doc": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v5h4"/><path d="M9 13h6M9 17h6"/>',
    "gear": '<circle cx="12" cy="12" r="3.2"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M18.7 5.3l-2.1 2.1M7.4 16.6l-2.1 2.1"/>',
    "map": '<path d="M9 4L3 6v14l6-2 6 2 6-2V4l-6 2-6-2z"/><path d="M9 4v14M15 6v14"/>',
    "waves": '<path d="M2 7q3-3 6 0t6 0t6 0"/><path d="M2 12q3-3 6 0t6 0t6 0"/><path d="M2 17q3-3 6 0t6 0t6 0"/>',
    "mountain": '<path d="M2 19L9 7l4.5 7L16 10l6 9z"/>',
    "star": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5l1.7 3.4 3.8.5-2.8 2.7.7 3.8-3.4-1.8-3.4 1.8.7-3.8-2.8-2.7 3.8-.5z"/>',
    "db": '<ellipse cx="12" cy="6" rx="7.5" ry="2.8"/><path d="M4.5 6v12c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8V6"/><path d="M4.5 12c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8"/>',
    "bell": '<path d="M18 16v-5a6 6 0 10-12 0v5l-1.5 2.5h15z"/><path d="M10 21.5h4"/>',
    "sat": '<path d="M4.5 9.5l5-5 4 4-5 5z"/><path d="M13.5 13.5l5.5 5.5"/><path d="M9.5 4.5l3-2 4 4-2 3"/><circle cx="17.5" cy="6.5" r="1.6"/>',
    "cloud": '<path d="M7.5 18.5a4.5 4.5 0 01.4-9A6.2 6.2 0 0119.3 11a3.8 3.8 0 01-.8 7.5z"/>',
    "shield": '<path d="M12 3l7.5 2.8v5.7c0 4.6-3.2 7.9-7.5 8.7-4.3-.8-7.5-4.1-7.5-8.7V5.8z"/><path d="M8.8 12l2.3 2.3 4.2-4.5"/>',
    "warn": '<path d="M12 3.5L22 20.5H2z"/><path d="M12 10v4.5"/><circle cx="12" cy="17.4" r=".7" fill="currentColor" stroke="none"/>',
    "info": '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5.5"/><circle cx="12" cy="8" r=".8" fill="currentColor" stroke="none"/>',
    "check": '<circle cx="12" cy="12" r="8.5"/><path d="M8.4 12.2l2.5 2.5 4.7-5.2"/>',
    "target": '<circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="3"/><path d="M12 1.5v3.5M12 19v3.5M1.5 12H5M19 12h3.5"/>',
    "refresh": '<path d="M20 12a8 8 0 11-2.4-5.7"/><path d="M20.5 3.5V9H15"/>',
    "grid": '<rect x="3.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.5"/>',
    "flash": '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>',
    "play": '<path d="M8 5.5l10 6.5-10 6.5z"/>',
    "down": '<path d="M12 3.5v11M7.5 10L12 14.5 16.5 10"/><path d="M4.5 19.5h15"/>',
    "arr": '<path d="M5 12h13M13 6.5L18.5 12 13 17.5"/>',
    "exp": '<path d="M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7"/>',
    "loc": '<circle cx="12" cy="12" r="4"/><path d="M12 2v3.5M12 18.5V22M2 12h3.5M18.5 12H22"/>',
}


def icon(name: str, size: int = 16, color: str = "currentColor", sw: float = 1.9) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round" '
        f'stroke-linejoin="round">{ICONS[name]}</svg>'
    )


# ---------------------------------------------------------------- images
def b64_img(path: Path, width: int = 1600, quality: int = 84) -> str:
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def b64_png(path: Path, width: int = 512) -> str:
    im = Image.open(path)
    if im.width > width:
        h = round(im.height * width / im.width)
        im = im.resize((width, h), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- data
def load_values() -> dict:
    import json

    v = {}
    evi = json.loads((PROC / "evi.json").read_text(encoding="utf-8"))
    yrs = evi["stats"]["years"]
    v["lakes"] = sum(1 for o in evi["objects"] if o["year"] == 2026)     # top-20 inventory
    a20, a26 = yrs["2020"]["lake_km2"], yrs["2026"]["lake_km2"]
    v["lakedelta"] = f"{(a26 - a20) / a20 * 100:+.1f}%"

    sh = pd.read_csv(OUTS / "slope_hotspots.csv")
    sc = np.load(PROC / "slope_change.npz")
    v["slopes"] = int(len(sh))
    v["slopearea"] = f"{float(sc['hotspot_core'].sum()) * 100 / 1e6:.1f} km\u00b2"

    sd = pd.read_csv(OUTS / "scene_dates.csv")
    v["cover"] = f"{100 - sd['cloud_pct'].mean():.1f}"

    ae = pd.read_csv(OUTS / "ae_vs_iforest_metrics.csv").set_index("metric")["value"]
    dl = pd.read_csv(OUTS / "dl_vs_baselines_metrics.csv").set_index("metric")["value"]
    un = pd.read_csv(OUTS / "un_vs_baselines_metrics.csv").set_index("metric")["value"]
    v["spear"] = f"{ae['spearman_rho']:.2f}"
    v["jacc"] = f"{ae['top1pct_jaccard']:.3f}"
    v["dlspear"] = f"{dl['spearman_dl_if']:.4f}"
    v["dljacc"] = f"{dl['top1pct_jaccard_dl_if']:.4f}"
    v["unspear"] = f"{un['spearman_un_if']:.4f}"
    v["unjacc"] = f"{un['top1pct_jaccard_un_if']:.4f}"
    # three deep nets: dense CNN AE (step 6) + deep CNN (step 16) + ResU-Net (17)
    v["params"] = f"{(ae['params'] + dl['params'] + un['params']) / 1000:.1f}K"
    ab = pd.read_csv(OUTS / "ablation_resunet.csv").sort_values("best_val_mse")
    v["abl"] = " &rarr; ".join(
        f"{str(r.variant).split(' (')[0]} {float(r.best_val_mse):.5f}"
        for r in ab.itertuples())
    v["review"] = str(len(pd.read_csv(OUTS / "anomaly_review_list.csv")))
    return v


# ---------------------------------------------------------------- main
def main() -> None:
    v = load_values()
    print("[DATA]", v)

    css = (S / "_v2_css.txt").read_text(encoding="utf-8") + "\n" + \
          (S / "_v3_css_extra.txt").read_text(encoding="utf-8")
    body = (S / "_v3_p1.html").read_text(encoding="utf-8")
    views = (S / "_v3_p2.html").read_text(encoding="utf-8")
    body = body.replace("<!--__VIEWS__-->", views)

    js = "\n".join((S / name).read_text(encoding="utf-8") for name in
                   ("_v3_core.js", "_v3_maps.js", "_v3_sim.js", "_v3_tables.js", "_v3_charts.js"))
    js += "\nBOOT();\n"

    data = (DASH / "data_v3.json").read_text(encoding="utf-8")

    print("[IMG] encoding assets...")
    repl = {
        "__IMG_LOGO__": b64_png(ASSETS / "side_bar_peaks_mountains_logo.png", 560),
        "__IMG_SIDE__": b64_img(ASSETS / "sidebar_peaks.jpg", 520, 80),
        "__IMG_NAV__": b64_img(ASSETS / "mountains_header_final.jpg", 900, 78),
        "__IMG_FOOT__": b64_img(ASSETS / "card4b.jpg", 700, 78),
        "__IMG_K1__": b64_img(ASSETS / "card1.jpg", 640, 78),
        "__IMG_K2__": b64_img(ASSETS / "card2.jpg", 640, 78),
        "__IMG_K3__": b64_img(ASSETS / "card3.jpg", 640, 78),
        "__IMG_K4__": b64_img(ASSETS / "card4.jpg", 640, 78),
        "__LEAFLET_CSS__": (S / "leaflet.css").read_text(encoding="utf-8"),
        "__LEAFLET_JS__": (S / "leaflet.js").read_text(encoding="utf-8"),
        "__CSS__": css,
        "__DATA__": data,
        "__APP_JS__": js,
    }
    for key, token in [
        ("home", "__I_HOME__"), ("pin", "__I_PIN__"), ("bars", "__I_BARS__"),
        ("doc", "__I_DOC__"), ("gear", "__I_GEAR__"), ("map", "__I_MAP__"),
        ("waves", "__I_WAVES__"), ("mountain", "__I_MT__"), ("star", "__I_STAR__"),
        ("db", "__I_DB__"), ("bell", "__I_BELL__"), ("sat", "__I_SAT__"),
        ("cloud", "__I_CLOUD__"), ("shield", "__I_SHIELD__"), ("warn", "__I_WARN__"),
        ("info", "__I_INFO__"), ("check", "__I_CHECK__"), ("target", "__I_TARGET__"),
        ("refresh", "__I_REFRESH__"), ("grid", "__I_GRID__"), ("flash", "__I_FLASH__"),
        ("play", "__I_PLAY__"), ("down", "__I_DOWN__"), ("arr", "__I_ARR__"),
        ("exp", "__I_EXP__"), ("loc", "__I_LOC__"),
    ]:
        sz = 14 if token in ("__I_ARR__", "__I_PLAY__", "__I_DOWN__") else 16
        repl[token] = icon(key, size=sz)

    repl.update({
        "__V_LAKES__": str(v["lakes"]),
        "__V_LAKEDELTA__": v["lakedelta"],
        "__V_SLOPES__": str(v["slopes"]),
        "__V_SLOPEAREA__": v["slopearea"],
        "__V_COVER__": v["cover"],
        "__V_SPEAR__": v["spear"],
        "__V_JACC__": v["jacc"],
        "__V_DLSPEAR__": v["dlspear"],
        "__V_DLJACC__": v["dljacc"],
        "__V_UNSPEAR__": v["unspear"],
        "__V_UNJACC__": v["unjacc"],
        "__V_ABL__": v["abl"],
        "__V_PARAMS__": v["params"],
        "__V_REVIEW__": v["review"],
    })

    html = body
    for token, val in repl.items():
        html = html.replace(token, val)

    left = [t for t in ("__I_", "__V_", "__IMG_", "__LEAFLET_",
                        "__CSS__", "__DATA__", "__APP_JS__") if t in html]
    out = DASH / "index.html"
    out.write_text(html, encoding="utf-8")
    size = out.stat().st_size / 1e6
    print(f"[SAVED] {out} ({size:.1f} MB)  unresolved-token-check: {left or 'CLEAN'}")
    print("DONE - open index.html in Chrome (1920x1080 @150%)")


if __name__ == "__main__":
    main()
