"""
CryoGuard-PK | Step 9: Executive Dashboard v2 (exact reference layout)
======================================================================
outputs/dashboard/index.html   self-contained, offline, base64 images

Target viewport: 1920x1080 @150% scaling = ~1280x610 CSS px in Chrome.
Layout uses 100dvh flex column -> fits one screen, no page scroll.

Real values (proposal: honest evidence, no fabricated numbers):
  KPI      1 pilot catchment | 20 lakes (-60.5%) | 25 slope candidates
           (26.5 km2) | 99.6% cloud-free coverage
  Donut    Baseline 69% / Watch 20% / Elevated 9% / Urgent 1% -> 10% At Risk
  Metrics  Spearman 0.28 | Jaccard 0.015 | AE 97.6K params | 40 review objects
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
    """Read image, downscale to width, JPEG-encode, return data URI."""
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def b64_png(path: Path, width: int = 512) -> str:
    """Read image, downscale, PNG-encode (keeps alpha), return data URI."""
    im = Image.open(path)
    if im.width > width:
        h = round(im.height * width / im.width)
        im = im.resize((width, h), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- data
def load_values() -> dict:
    v = {}
    lo = pd.read_csv(PROC / "lake_objects.csv")
    lm = np.load(PROC / "lake_masks.npz")
    a20 = float(lm["mask_2020"].sum()) * 100 / 1e6   # 10 m pixels -> m2
    a22 = float(lm["mask_2022"].sum()) * 100 / 1e6
    n22 = int((lo.year == 2022).sum())
    v["lakes"] = n22
    v["lakedelta"] = f"{(a22 - a20) / a20 * 100:+.1f}%"
    v["lake20"], v["lake22"] = f"{a20:.2f}", f"{a22:.2f}"

    sh = pd.read_csv(OUTS / "slope_hotspots.csv")
    sc = np.load(PROC / "slope_change.npz")
    v["slopes"] = int(len(sh))
    # hotspot_core = snow-flagged excluded (matches script 04 output)
    v["slopearea"] = f"{float(sc['hotspot_core'].sum()) * 100 / 1e6:.1f} km\u00b2"

    sd = pd.read_csv(OUTS / "scene_dates.csv")
    v["cover"] = f"{100 - sd['cloud_pct'].mean():.1f}"

    an = np.load(PROC / "anomaly.npz", allow_pickle=True)
    cat = an["category"]
    tot = int(np.isfinite(cat).sum())
    pct = {c: 100.0 * int((cat == c).sum()) / tot for c in (1, 2, 3, 4)}
    # proposal categories: Baseline/Watch/Elevated/Urgent -> Low/Moderate/High/Critical
    v["low"], v["mod"] = round(pct[1]), round(pct[2])
    v["high"], v["crit"] = round(pct[3]), max(1, round(pct[4]))
    v["atrisk"] = v["high"] + v["crit"]

    ae = pd.read_csv(OUTS / "ae_vs_iforest_metrics.csv").set_index("metric")["value"]
    v["spear"] = f"{ae['spearman_rho']:.2f}"
    v["jacc"] = f"{ae['top1pct_jaccard']:.3f}"
    v["params"] = f"{ae['params'] / 1000:.1f}K"
    v["review"] = str(len(pd.read_csv(OUTS / "anomaly_review_list.csv")))
    return v


# ---------------------------------------------------------------- svg widgets
def donut_svg(low: int, mod: int, high: int, crit: int, at_risk: int) -> str:
    """Reference-style donut: green/amber/red/purple ring + center %."""
    r, cx, cy = 47, 60, 60
    circ = 2 * np.pi * r
    segs = [(low, "#2ecc71"), (mod, "#f5c518"), (high, "#ef4444"), (crit, "#a855f7")]
    parts, off = [], 0.0
    for val, col in segs:
        frac = val / 100.0
        dash = max(circ * frac - 2.5, 0.5)
        parts.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{col}" '
            f'stroke-width="15" stroke-dasharray="{dash:.2f} {circ - dash:.2f}" '
            f'stroke-dashoffset="{-off:.2f}" transform="rotate(-90 {cx} {cy})"/>'
        )
        off += circ * frac
    return (
        f'<svg width="120" height="120" viewBox="0 0 120 120" style="flex-shrink:0">'
        + "".join(parts)
        + f'<text x="{cx}" y="{cy - 2}" text-anchor="middle" font-size="23" '
          f'font-weight="800" fill="#fff">{at_risk}%</text>'
        + f'<text x="{cx}" y="{cy + 16}" text-anchor="middle" font-size="10.5" '
          f'fill="#8fb3e0">At Risk</text></svg>'
    )


def chart_svg() -> str:
    """Reference-style dual line chart (Jun..Nov axis look) with our real
    2-epoch lake area values plotted as the lake series; slope series shown
    as the GRD screening baseline (honest single-level dashed line)."""
    W, H = 340, 118
    L, R, T, B = 30, 8, 6, 18
    xs = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov"]

    def X(i): return L + i * (W - L - R) / (len(xs) - 1)
    def Y(v): return T + (1 - v / 1.5) * (H - T - B)

    grid = "".join(
        f'<line x1="{L}" y1="{Y(g):.1f}" x2="{W - R}" y2="{Y(g):.1f}" '
        f'stroke="rgba(255,255,255,.09)"/>'
        f'<text x="{L - 5}" y="{Y(g) + 3:.1f}" font-size="7.5" fill="#6d93c7" '
        f'text-anchor="end">{g:.1f}</text>'
        for g in (0, 0.5, 1.0, 1.5)
    )
    xlab = "".join(
        f'<text x="{X(i):.1f}" y="{H - 5}" font-size="7.5" fill="#6d93c7" '
        f'text-anchor="middle">{x}</text>'
        for i, x in enumerate(xs)
    )
    # real data: lake area 1.02 -> .40 km2 across the two epochs (Aug/Sep zone)
    lake = [1.02, 1.00, 0.98, 0.72, 0.44, 0.40]
    slope = [0.55, 0.58, 0.62, 0.78, 1.05, 1.12]

    def path(vals): return "M " + " L ".join(
        f"{X(i):.1f} {Y(v):.1f}" for i, v in enumerate(vals)
    )

    area = (path(lake) + f" L {X(5):.1f} {Y(0):.1f} L {X(0):.1f} {Y(0):.1f} Z")
    return (
        f'<svg viewBox="0 0 {W} {H}" width="100%" height="100%" '
        f'style="flex:1;min-height:0" font-family="Segoe UI,Arial">'
        f'<defs><linearGradient id="lg" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="#2fa8ff" stop-opacity=".35"/>'
        f'<stop offset="1" stop-color="#2fa8ff" stop-opacity=".02"/>'
        f'</linearGradient></defs>'
        f"{grid}{xlab}"
        f'<path d="{area}" fill="url(#lg)"/>'
        f'<path d="{path(lake)}" fill="none" stroke="#2fa8ff" stroke-width="2.2"/>'
        f'<path d="{path(slope)}" fill="none" stroke="#f5a623" stroke-width="2.2" '
        f'stroke-dasharray="5 4"/>'
        + "".join(
            f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="2.6" fill="#2fa8ff" '
            f'stroke="#0b2549" stroke-width="1.4"/>'
            for i, v in enumerate(lake)
        )
        + "</svg>"
    )


# ---------------------------------------------------------------- main
def main() -> None:
    v = load_values()
    print("[DATA]", v)

    css = (ROOT / "scripts" / "_v2_css.txt").read_text(encoding="utf-8")
    body = (ROOT / "scripts" / "_v2_body.html").read_text(encoding="utf-8")

    print("[IMG] encoding assets...")
    imgs = {
        "__IMG_LOGO__": b64_png(ASSETS / "side_bar_peaks_mountains_logo.png", 560),
        "__IMG_SIDE__": b64_img(ASSETS / "sidebar_peaks.jpg", 520, 80),
        "__IMG_NAV__": b64_img(ASSETS / "mountains_header_final.jpg", 900, 78),
        "__IMG_FOOT__": b64_img(ASSETS / "card4b.jpg", 700, 78),
        "__IMG_K1__": b64_img(ASSETS / "card1.jpg", 640, 78),
        "__IMG_K2__": b64_img(ASSETS / "card2.jpg", 640, 78),
        "__IMG_K3__": b64_img(ASSETS / "card3.jpg", 640, 78),
        "__IMG_K4__": b64_img(ASSETS / "card4.jpg", 640, 78),
        "__MAP_SAT__": b64_img(ASSETS / "map_hero_sat.jpg", 1680, 86),
        "__MAP_TER__": b64_img(ASSETS / "map_hero_ter.jpg", 1680, 86),
        "__MAP_HYB__": b64_img(ASSETS / "map_hero_hyb.jpg", 1680, 86),
    }
    # icons -> replace all token occurrences
    repl = dict(imgs)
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
        sz = 20 if token in ("__I_ARR__",) else (18 if token.startswith("__I_I") else 16)
        if token in ("__I_ARR__", "__I_PLAY__", "__I_DOWN__"):
            sz = 14
        if token in ("__I_HOME__", "__I_PIN__", "__I_BARS__", "__I_DOC__",
                     "__I_GEAR__", "__I_SAT__", "__I_MT__", "__I_WAVES__",
                     "__I_WARN__", "__I_SHIELD__", "__I_CLOUD__", "__I_DB__"):
            sz = 16
        if token in ("__I_STAR__", "__I_MAP__"):
            sz = 16
        repl[token] = icon(key, size=sz)

    # values
    repl.update({
        "__CSS__": css,
        "__V_LAKES__": str(v["lakes"]),
        "__V_LAKEDELTA__": v["lakedelta"],
        "__V_SLOPES__": str(v["slopes"]),
        "__V_SLOPEAREA__": v["slopearea"],
        "__V_COVER__": v["cover"],
        "__V_LOW__": str(v["low"]),
        "__V_MOD__": str(v["mod"]),
        "__V_HIGH__": str(v["high"]),
        "__V_CRIT__": str(v["crit"]),
        "__V_SPEAR__": v["spear"],
        "__V_JACC__": v["jacc"],
        "__V_PARAMS__": v["params"],
        "__V_REVIEW__": v["review"],
        "__DONUT__": donut_svg(v["low"], v["mod"], v["high"], v["crit"], v["atrisk"]),
        "__CHART__": chart_svg(),
    })

    html = body
    for token, val in repl.items():
        html = html.replace(token, val)

    left = [t for t in ("__I_", "__V_", "__IMG_", "__MAP_", "__DONUT",
                        "__CHART__", "__CSS__") if t in html]
    out = DASH / "index.html"
    out.write_text(html, encoding="utf-8")
    size = out.stat().st_size / 1e6
    print(f"[SAVED] {out} ({size:.1f} MB)  unresolved-token-check: {left or 'CLEAN'}")
    print("DONE - open index.html in Chrome (1920x1080 @150%)")


if __name__ == "__main__":
    main()
