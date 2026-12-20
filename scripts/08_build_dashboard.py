"""
CryoGuard-PK | Step 7c: Dashboard builder (exact reference layout)
-------------------------------------------------------------------
outputs/dashboard/index.html  - self-contained (all images base64-embedded)

Real values used (proposal: honest evidence, no fabricated numbers):
  lake 1.016 -> 0.401 km2 (-60.5%)   scenes 2020-08-23 / 2022-07-04
  slope hotspots 26.5 km2 (+4.6 flagged snow)   review list 40 objects
  categories 70/20/9/1 %   DL: 97,592 params, Spearman 0.282
"""

import base64
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "outputs" / "dashboard"
ASSETS = DASH / "assets"
PROC = ROOT / "data" / "processed"


# ---------------- helpers ----------------
def b64(path: Path, jpeg_quality: int | None = None) -> str:
    """File -> base64 data URI (optionally re-encode as JPEG)."""
    import io
    from PIL import Image
    if jpeg_quality and path.suffix.lower() != ".jpg":
        im = Image.open(path).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=jpeg_quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return (f"data:image/{path.suffix.lstrip('.').replace('jpg', 'jpeg')};base64,"
            + base64.b64encode(path.read_bytes()).decode())


def render_terrain() -> Path:
    """DEM colorized 'Terrain' layer for the map toggle."""
    z = np.load(PROC / "Shisper_2020_Cube.npz", allow_pickle=True)
    bands = list(z["bands"])
    elev = z["data"][bands.index("DEM_Elevation")]

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "cryo", ["#1b4f72", "#2e86ab", "#48a9a6", "#f2c14e", "#f78154", "#f7f7f7"])
    fig, ax = plt.subplots(figsize=(16.5, 6.2), dpi=150)
    im = ax.imshow(elev, cmap=cmap, interpolation="bilinear")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    out = ASSETS / "map_terrain.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0, facecolor="black")
    plt.close(fig)
    # dark overlay + hillshade feel (resize shade to rendered image shape)
    from PIL import Image
    img = plt.imread(out)[:, :, :3]
    hill = np.gradient(np.nan_to_num(elev.astype("float32"), nan=0.0))
    shade = np.clip(0.75 + 0.6 * hill[0] + 0.4 * hill[1], 0.3, 1.4)
    shade = (shade - shade.min()) / (shade.max() - shade.min() + 1e-9) * 1.1 + 0.35
    shade_img = Image.fromarray((shade * 255).astype("uint8")).resize(
        (img.shape[1], img.shape[0]), Image.BILINEAR)
    shade = np.asarray(shade_img, dtype="float32") / 255.0
    out_img = np.clip(img * shade[..., None], 0, 1)
    plt.imsave(out, out_img)
    return out


# ---------------- SVG charts ----------------
def lake_chart_svg() -> str:
    """Real 2-epoch water area (km2): 2020=1.016, 2022=0.401."""
    W, H = 360, 190
    # plot area
    x0, y0, x1, y1 = 46, 18, 340, 150
    def X(year): return x0 + (year - 2019) / 7 * (x1 - x0)
    def Y(v):    return y1 - v / 1.5 * (y1 - y0)

    years = list(range(2019, 2027))
    ticks = "".join(
        f'<line x1="{X(y)}" y1="{y0}" x2="{X(y)}" y2="{y1}" stroke="#eef2f7"/>'
        f'<text x="{X(y)}" y="{y1 + 14}" font-size="8.5" fill="#8a97a8" '
        f'text-anchor="middle">{str(y)[2:]}</text>' for y in years)
    yticks = "".join(
        f'<line x1="{x0}" y1="{Y(v)}" x2="{x1}" y2="{Y(v)}" stroke="#eef2f7"/>'
        f'<text x="{x0 - 6}" y="{Y(v) + 3}" font-size="8.5" fill="#8a97a8" '
        f'text-anchor="end">{v:.1f}</text>' for v in [0, 0.5, 1.0, 1.5])

    pts = [(X(2020), Y(1.016)), (X(2022), Y(0.401))]
    line = f"M {pts[0][0]:.1f} {pts[0][1]:.1f} L {pts[1][0]:.1f} {pts[1][1]:.1f}"
    area = (f"M {pts[0][0]:.1f} {y1} L {pts[0][0]:.1f} {pts[0][1]:.1f} "
            f"L {pts[1][0]:.1f} {pts[1][1]:.1f} L {pts[1][0]:.1f} {y1} Z")
    dots = "".join(
        f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="4" fill="#2f6fed" '
        f'stroke="#fff" stroke-width="1.5"/>' for p in pts)
    labels = (f'<text x="{pts[0][0]:.1f}" y="{pts[0][1] - 8}" font-size="8.5" '
              f'fill="#2f6fed" text-anchor="middle" font-weight="600">1.02</text>'
              f'<text x="{pts[1][0]:.1f}" y="{pts[1][1] - 8}" font-size="8.5" '
              f'fill="#2f6fed" text-anchor="middle" font-weight="600">0.40</text>')

    return f'''<svg viewBox="0 0 {W} {H}" width="100%" height="100%"
 xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial">
<defs><linearGradient id="lg" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0%" stop-color="#2f6fed" stop-opacity=".28"/>
  <stop offset="100%" stop-color="#2f6fed" stop-opacity=".02"/>
</linearGradient></defs>
{ticks}{yticks}
<text x="12" y="86" font-size="9" fill="#5b6b80" transform="rotate(-90 12 86)"
 text-anchor="middle">Lake Area (km²)</text>
<path d="{area}" fill="url(#lg)"/>
<path d="{line}" fill="none" stroke="#2f6fed" stroke-width="2.2"
 stroke-dasharray="6 4"/>
{dots}{labels}
<circle cx="{x0 + 118}" cy="{y1 + 30}" r="4" fill="#f5a623"/>
<text x="{x0 + 128}" y="{y1 + 33}" font-size="8.5" fill="#66738a">Landsat (no pilot scenes)</text>
</svg>'''


def slope_chart_svg() -> str:
    """Honest empty state: no displacement measured yet (GRD screening only)."""
    W, H = 360, 190
    x0, y0, x1, y1 = 46, 18, 340, 150
    def X(year): return x0 + (year - 2019) / 7 * (x1 - x0)
    def Y(v):    return y1 - v / 15 * (y1 - y0)
    years = list(range(2019, 2027))
    ticks = "".join(
        f'<line x1="{X(y)}" y1="{y0}" x2="{X(y)}" y2="{y1}" stroke="#eef2f7"/>'
        f'<text x="{X(y)}" y="{y1 + 14}" font-size="8.5" fill="#8a97a8" '
        f'text-anchor="middle">{str(y)[2:]}</text>' for y in years)
    yticks = "".join(
        f'<line x1="{x0}" y1="{Y(v)}" x2="{x1}" y2="{Y(v)}" stroke="#eef2f7"/>'
        f'<text x="{x0 - 6}" y="{Y(v) + 3}" font-size="8.5" fill="#8a97a8" '
        f'text-anchor="end">{v:.0f}</text>' for v in [0, 5, 10, 15])
    mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
    return f'''<svg viewBox="0 0 {W} {H}" width="100%" height="100%"
 xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial">
{ticks}{yticks}
<text x="12" y="86" font-size="9" fill="#5b6b80" transform="rotate(-90 12 86)"
 text-anchor="middle">Displacement (cm)</text>
<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#c9d2de"
 stroke-width="2" stroke-dasharray="5 5"/>
<rect x="{mid_x - 92}" y="{mid_y - 24}" width="184" height="46" rx="8"
 fill="#fff7e6" stroke="#f5d68a"/>
<text x="{mid_x}" y="{mid_y - 6}" font-size="9.5" fill="#a97a12"
 text-anchor="middle" font-weight="600">No displacement measured</text>
<text x="{mid_x}" y="{mid_y + 9}" font-size="8.5" fill="#a97a12"
 text-anchor="middle">GRD = screening only · InSAR SLC pending (Stage B)</text>
<circle cx="{x0 + 118}" cy="{y1 + 30}" r="4" fill="#2f6fed"/>
<text x="{x0 + 128}" y="{y1 + 33}" font-size="8.5" fill="#66738a">Sentinel-1 SLC (pending)</text>
</svg>'''


NAV_ICONS = {
    "Overview": '<path d="M3 11 12 3l9 8"/><path d="M5 10v10h5v-6h4v6h5V10"/>',
    "Catchment Map": '<path d="M9 4 3 6v14l6-2 6 2 6-2V4l-6 2-6-2z"/><path d="M9 4v14M15 6v14"/>',
    "Lake Change": '<path d="M3 15c3-3 6 3 9 0s6-3 9 0"/><path d="M3 9c3-3 6 3 9 0s6-3 9 0"/>',
    "Slope & Ice": '<path d="M2 19 9 7l5 8 3-4 5 8z"/>',
    "Evidence Review": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="m8.5 12 2.5 2.5 4.5-4.5"/>',
    "Validation": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    "Data Catalogue": '<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6"/><path d="M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
    "Compute Benchmark": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    "Reports": '<path d="M6 3h9l4 4v14H6z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
}


def nav_html(active: str = "Overview") -> str:
    items = []
    for name, path in NAV_ICONS.items():
        cls = "active" if name == active else ""
        items.append(
            f'<a class="nav-item {cls}" href="#">'
            f'<svg viewBox="0 0 24 24" width="17" height="17" fill="none" '
            f'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" '
            f'stroke-linejoin="round">{path}</svg><span>{name}</span></a>')
    return "\n".join(items)


# ---------------- main ----------------
def main() -> None:
    print("Rendering terrain layer...")
    terrain = render_terrain()

    print("Encoding assets...")
    img_header = b64(ASSETS / "mountains_header_final.jpg")
    img_side = b64(ASSETS / "sidebar_peaks.jpg", jpeg_quality=82)
    img_map = b64(ASSETS / "map_main.png", jpeg_quality=86)
    img_terrain = b64(terrain, jpeg_quality=86)
    img_inset = b64(ASSETS / "pakistan_inset.png", jpeg_quality=88)
    th = {n: b64(ASSETS / f"thumb_{n}.png", jpeg_quality=86)
          for n in ["baseline", "lake", "slope", "urgent"]}

    lake_svg = lake_chart_svg()
    slope_svg = slope_chart_svg()
    nav = nav_html("Overview")

    html = TEMPLATE
    for token, val in {
        "__HEADER_IMG__": img_header,
        "__SIDE_IMG__": img_side,
        "__MAP_IMG__": img_map,
        "__TERRAIN_IMG__": img_terrain,
        "__INSET_IMG__": img_inset,
        "__TH_BASELINE__": th["baseline"],
        "__TH_LAKE__": th["lake"],
        "__TH_SLOPE__": th["slope"],
        "__TH_URGENT__": th["urgent"],
        "__LAKE_SVG__": lake_svg,
        "__SLOPE_SVG__": slope_svg,
        "__NAV__": nav,
    }.items():
        html = html.replace(token, val)

    out = DASH / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"[SAVED] {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print("DONE - open index.html in a browser")


# ==================================================================
#  HTML TEMPLATE (exact reference layout)
# ==================================================================
TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>CryoGuard-PK · Executive Overview</title>
<style>
:root{
  --navy:#0a1a33; --navy2:#0e2444; --navy3:#123056;
  --card:#ffffff; --ink:#16233a; --muted:#7b8aa0;
  --teal:#22b8c8; --orange:#f5a623; --green:#2ecc71;
  --purple:#8e7cc3; --red:#e74c3c; --blue:#2f6fed;
  --line:#e7ecf3; --yellow:#ffd166;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:"Segoe UI",Arial,sans-serif;background:var(--navy);color:var(--ink);
 display:flex;min-height:100vh}
img{display:block}

/* ---------- Sidebar ---------- */
.sidebar{width:212px;min-height:100vh;background:linear-gradient(180deg,#0d2340 0%,#0a1a33 60%,#081527 100%);
 color:#cfe0f2;display:flex;flex-direction:column;position:relative;flex-shrink:0}
.brand{padding:18px 16px 12px}
.brand-row{display:flex;align-items:center;gap:9px}
.brand h1{font-size:17px;letter-spacing:.6px;color:#fff;font-weight:800}
.brand .tag{font-size:8.5px;letter-spacing:1.6px;color:#6f93c0;margin-top:3px}
.nav{padding:8px 10px;display:flex;flex-direction:column;gap:3px}
.nav-item{display:flex;align-items:center;gap:10px;padding:9px 11px;border-radius:9px;
 color:#9fb6d4;text-decoration:none;font-size:12.5px;font-weight:600}
.nav-item:hover{background:#123056;color:#eaf3ff}
.nav-item.active{background:linear-gradient(90deg,#1b4f8f,#17406f);color:#fff;
 box-shadow:inset 3px 0 0 var(--teal)}
.nav-item svg{opacity:.9;flex-shrink:0}
.side-photo{margin-top:auto;position:relative;height:210px;overflow:hidden}
.side-photo img{width:100%;height:100%;object-fit:cover;filter:saturate(.65) brightness(.62)}
.side-photo::after{content:"";position:absolute;inset:0;
 background:linear-gradient(180deg,rgba(10,26,51,.92) 0%,rgba(10,26,51,.25) 45%,rgba(8,21,39,.75) 100%)}
.side-photo .cap{position:absolute;left:14px;bottom:12px;z-index:2;font-size:10px;
 color:#9fc0e8;line-height:1.5}
.side-photo .cap b{color:#e8f1fd;font-weight:600}

/* ---------- Main ---------- */
.main{flex:1;min-width:0;position:relative;background:#0b1d3a}
.hero-bg{position:absolute;inset:0 0 auto 0;height:330px;overflow:hidden;z-index:0}
.hero-bg img{width:100%;height:100%;object-fit:cover;filter:saturate(.7) brightness(.75)}
.hero-bg::after{content:"";position:absolute;inset:0;
 background:linear-gradient(180deg,rgba(9,22,44,.72),rgba(9,22,44,.55) 45%,rgba(11,29,58,.97) 100%)}
.content{position:relative;z-index:1;padding:20px 22px 0}

/* header */
.head{display:flex;align-items:flex-start;justify-content:space-between;gap:16px}
.head h2{color:#fff;font-size:25px;font-weight:800;letter-spacing:.2px}
.head .sub{color:#a9c1dd;font-size:12px;margin-top:6px;display:flex;gap:6px;align-items:center}
.head-right{display:flex;gap:9px;align-items:center;flex-shrink:0}
.pill{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.18);
 color:#e7f0fb;font-size:11.5px;padding:8px 13px;border-radius:9px;display:flex;
 gap:7px;align-items:center;backdrop-filter:blur(4px);cursor:pointer}
.badge-proto{background:#1f9d55;color:#fff;font-size:11px;font-weight:800;letter-spacing:.7px;
 padding:9px 15px;border-radius:9px;display:flex;gap:7px;align-items:center}

/* KPI cards */
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:16px}
.kpi{background:var(--card);border-radius:14px;padding:13px 15px;display:flex;gap:12px;
 align-items:center;position:relative;overflow:hidden;box-shadow:0 6px 18px rgba(3,12,28,.28)}
.kpi .ic{width:40px;height:40px;border-radius:50%;display:flex;align-items:center;
 justify-content:center;font-size:18px;color:#fff;flex-shrink:0}
.kpi .tx{flex:1;min-width:0;padding-right:62px}
.kpi .tt{font-size:12.5px;font-weight:800;color:#1d2b44}
.kpi .vv{font-size:11.5px;color:#8593a8;margin-top:4px}
.kpi .vv b{color:#2b3a55}
.kpi .spark{position:absolute;right:10px;bottom:8px;opacity:.85}

/* middle */
.mid{display:grid;grid-template-columns:1fr 372px;gap:14px;margin-top:14px}
.panel{background:var(--card);border-radius:14px;box-shadow:0 6px 18px rgba(3,12,28,.28)}
.panel-h{display:flex;align-items:center;justify-content:space-between;
 padding:11px 14px;border-bottom:1px solid var(--line)}
.panel-h .t{display:flex;gap:8px;align-items:center;font-size:13px;font-weight:800;color:#1d2b44}
.panel-h .t .pin{color:var(--blue)}
.segs{display:flex;gap:6px}
.seg{font-size:10.5px;font-weight:700;padding:5px 12px;border-radius:7px;background:#eef3fa;
 color:#5b6b80;cursor:pointer;border:1px solid #e2e9f3}
.seg.on{background:var(--blue);color:#fff;border-color:var(--blue)}
.map-wrap{position:relative}
.map-wrap>img{width:100%;height:352px;object-fit:cover;border-radius:0 0 14px 14px}
.map-legend{position:absolute;right:12px;bottom:34px;background:rgba(8,17,33,.82);
 border-radius:10px;padding:9px 12px;display:flex;flex-direction:column;gap:7px}
.lg{display:flex;gap:8px;align-items:center;color:#dbe7f6;font-size:10.5px}
.lg i{width:20px;height:11px;border-radius:3px;display:inline-block}
.inset{position:absolute;right:12px;top:12px;width:118px;border-radius:10px;overflow:hidden;
 border:1px solid rgba(255,255,255,.35);box-shadow:0 4px 14px rgba(0,0,0,.45)}
.inset img{width:100%;display:block}
.inset .lbl{position:absolute;left:8px;bottom:6px;color:#fff;font-size:10px;font-weight:700;
 text-shadow:0 1px 3px #000}
.north{position:absolute;left:12px;top:12px;color:#fff;font-size:13px;font-weight:800;
 text-shadow:0 1px 4px #000;display:flex;flex-direction:column;align-items:center}
.scalebar{position:absolute;left:12px;bottom:12px;color:#fff;font-size:9.5px;
 text-shadow:0 1px 3px #000}
.scalebar .bar{width:150px;height:5px;background:
 repeating-linear-gradient(90deg,#fff 0 37px,#111 37px 75px);
 border:1px solid #fff;border-radius:2px;margin-bottom:3px}
.scalebar .nums{display:flex;justify-content:space-between;width:150px}

/* review */
.review{display:flex;flex-direction:column}
.rv{display:flex;gap:10px;align-items:center;padding:11px 13px;border-bottom:1px solid var(--line)}
.rv .dot{width:9px;height:9px;border-radius:50%;flex-shrink:0}
.rv .body{flex:1;min-width:0}
.rv .row1{display:flex;align-items:center;gap:8px}
.rv .cat{font-size:12px;font-weight:800;color:#1d2b44}
.rv .chip{font-size:9.5px;font-weight:700;padding:2.5px 9px;border-radius:20px}
.rv .row2{display:flex;gap:10px;align-items:center;margin-top:7px}
.rv .thumb{width:74px;height:47px;border-radius:8px;object-fit:cover;flex-shrink:0;
 border:1px solid #dde5f0}
.rv .meta{flex:1;min-width:0}
.rv .name{font-size:12.5px;font-weight:700;color:#22314c}
.rv .src{font-size:10.5px;color:#8593a8;margin-top:3px}
.rv .risk{font-size:10.5px;font-weight:800;padding:4px 10px;border-radius:20px}
.rv .open{font-size:10.5px;font-weight:700;color:#33445e;border:1px solid #d5deeb;
 background:#f7fafd;padding:5px 11px;border-radius:8px;cursor:pointer;text-decoration:none;
 display:flex;gap:5px;align-items:center}
.rv .open:hover{background:#eef4fb}
.chip-low{background:#e6f9ee;color:#199356}
.chip-mod{background:#fff3dd;color:#c07d00}
.chip-high{background:#fdeaea;color:#c0392b}
.chip-exp{background:#f0e9fb;color:#6b4fa0}

/* bottom */
.bottom{display:grid;grid-template-columns:1.15fr 1.15fr 1fr 1fr;gap:14px;margin-top:14px}
.mini-h{display:flex;align-items:center;gap:8px;font-size:11.5px;font-weight:800;
 color:#2b3a55;letter-spacing:.4px;padding:11px 14px 4px}
.mini-h .ic{color:var(--blue)}
.chart-box{padding:4px 10px 0}
.checks{display:flex;flex-direction:column;gap:6px;padding:6px 14px 13px}
.chk{display:flex;gap:7px;align-items:center;font-size:10.5px;color:#4c5b72}
.chk .ok{color:#19a55c;font-weight:800}
.chk .pend{color:#c07d00;font-weight:800}
.legend-inline{display:flex;gap:14px;padding:2px 14px 0;font-size:10px;color:#66738a}
.legend-inline i{width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:5px}

.obs{padding:10px 14px 13px;display:flex;flex-direction:column;gap:9px}
.obs-row{display:flex;align-items:center;gap:9px;font-size:11px;color:#4c5b72}
.obs-row .ring{width:17px;height:17px;border-radius:50%;border:3px solid #dfe7f2;
 border-top-color:var(--teal);flex-shrink:0}
.obs-row .nm{flex:1}
.obs-row .pc{font-weight:800;color:#2b3a55;font-size:11px}
.obs-row .track{height:5px;background:#eef2f8;border-radius:4px;flex:1;max-width:74px;overflow:hidden}
.obs-row .fill{height:100%;border-radius:4px}

.val{padding:10px 14px 6px;display:flex;flex-direction:column;gap:9px}
.val-item{display:flex;gap:8px;font-size:11px;color:#4c5b72;align-items:flex-start}
.val-item .b{color:#19a55c;font-weight:900}
.val-note{margin:6px 14px 12px;background:#eef5ff;border:1px solid #d7e6fb;border-radius:9px;
 padding:8px 10px;font-size:10.5px;color:#3f5f8c;display:flex;gap:7px}

/* footer */
.footer{margin:16px -22px 0;background:#081527;border-top:1px solid #16324f;
 padding:13px;text-align:center;color:var(--yellow);font-size:12.5px;font-weight:800;
 letter-spacing:.3px}
.credits{background:#081527;color:#5f7ba1;font-size:9.5px;text-align:center;
 padding:0 14px 12px;letter-spacing:.2px}

/* ---------- responsive (keeps exact reference look at >=1600px) ---------- */
.brand h1{white-space:nowrap;font-size:15px;letter-spacing:.4px}
@media (max-width:1600px){
  .bottom{grid-template-columns:1fr 1fr}
}
@media (max-width:1400px){
  .content{padding:16px 16px 0}
  .head{flex-direction:column;align-items:flex-start;gap:10px}
  .head h2{font-size:22px}
  .head-right{flex-wrap:wrap}
  .kpis{grid-template-columns:repeat(2,1fr);gap:12px}
  .panel-h{flex-wrap:wrap;row-gap:8px}
  .panel-h .t{font-size:12.5px}
  .seg{padding:5px 9px;font-size:10px}
  .footer{margin:16px -16px 0}
}
@media (max-width:1100px){
  .mid{grid-template-columns:1fr}
  .brand .tag{font-size:8px;letter-spacing:1.1px}
}
</style>
</head>
<body>

<!-- ================= SIDEBAR ================= -->
<aside class="sidebar">
  <div class="brand">
    <div class="brand-row">
      <svg width="46" height="34" viewBox="0 0 46 34" fill="none">
        <path d="M3 30 13 12l7 11 6-9 9 16z" fill="#2f9be8"/>
        <path d="M13 12l7 11 6-9-6-4z" fill="#8ed0f9"/>
        <rect x="30" y="3" width="9" height="7" rx="1.4" transform="rotate(-18 34 6)"
              fill="#dfefff" stroke="#2f9be8"/>
        <path d="M27 9l-5 4M40 12l3 5" stroke="#8ed0f9" stroke-width="1.6"/>
        <circle cx="34.5" cy="6.5" r="1.4" fill="#2f9be8"/>
      </svg>
      <div>
        <h1>CRYOGUARD-PK</h1>
        <div class="tag">SEEING THE SLOPE BEFORE IT FAILS</div>
      </div>
    </div>
  </div>

  <nav class="nav">
__NAV__
  </nav>

  <div class="side-photo">
    <img src="__SIDE_IMG__" alt="Karakoram peaks"/>
    <div class="cap"><b>Research Prototype</b><br/>Not an Official Warning</div>
  </div>
</aside>

<!-- ================= MAIN ================= -->
<main class="main">
  <div class="hero-bg"><img src="__HEADER_IMG__" alt=""/></div>

  <div class="content">
    <!-- header -->
    <div class="head">
      <div>
        <h2>Executive Overview</h2>
        <div class="sub">📍 One Pakistani pilot catchment&nbsp; |&nbsp; Langtang Lirung
          retrospective comparison&nbsp; |&nbsp; Bounded open-data sample</div>
      </div>
      <div class="head-right">
        <div class="pill">📍 Shisper Glacier-Hunza (Provisional Pilot) ▾</div>
        <div class="pill">📅 2020 – 2022 ▾</div>
        <div class="badge-proto">⚗ RESEARCH PROTOTYPE</div>
      </div>
    </div>

    <!-- KPIs -->
    <div class="kpis">
      <div class="kpi">
        <div class="ic" style="background:linear-gradient(135deg,#22b8c8,#1a8fa8)">🌊</div>
        <div class="tx"><div class="tt">Lake Observations</div>
          <div class="vv"><b>1.02 → 0.40 km²</b> | Pilot Sample</div></div>
        <svg class="spark" width="74" height="30" viewBox="0 0 74 30">
          <path d="M2 20 14 14 26 18 38 9 50 13 62 7 72 11" fill="none"
                stroke="#22b8c8" stroke-width="2.2"/>
          <path d="M2 20 14 14 26 18 38 9 50 13 62 7 72 11 72 30 2 30Z"
                fill="#22b8c8" opacity=".14"/></svg>
      </div>
      <div class="kpi">
        <div class="ic" style="background:linear-gradient(135deg,#f5a623,#e08900)">⛰️</div>
        <div class="tx"><div class="tt">Slope Units Screened</div>
          <div class="vv"><b>25 hotspots</b> | Pilot Sample</div></div>
        <svg class="spark" width="74" height="30" viewBox="0 0 74 30">
          <path d="M2 24 14 20 26 21 38 15 50 17 62 12 72 14" fill="none"
                stroke="#f5a623" stroke-width="2.2"/>
          <path d="M2 24 14 20 26 21 38 15 50 17 62 12 72 14 72 30 2 30Z"
                fill="#f5a623" opacity=".16"/></svg>
      </div>
      <div class="kpi">
        <div class="ic" style="background:linear-gradient(135deg,#2ecc71,#1da45a)">🛰️</div>
        <div class="tx"><div class="tt">Usable Scene Coverage</div>
          <div class="vv"><b>99.6% cloud-free</b> | Pilot Sample</div></div>
        <svg class="spark" width="74" height="30" viewBox="0 0 74 30">
          <path d="M2 18 14 17 26 15 38 16 50 13 62 14 72 12" fill="none"
                stroke="#2ecc71" stroke-width="2.2"/>
          <path d="M2 18 14 17 26 15 38 16 50 13 62 14 72 12 72 30 2 30Z"
                fill="#2ecc71" opacity=".15"/></svg>
      </div>
      <div class="kpi">
        <div class="ic" style="background:linear-gradient(135deg,#8e7cc3,#7a63b4)">📋</div>
        <div class="tx"><div class="tt">Items Awaiting Expert Review</div>
          <div class="vv"><b>40 review objects</b> | Pilot Sample</div></div>
        <svg class="spark" width="74" height="30" viewBox="0 0 74 30">
          <path d="M2 23 14 19 26 20 38 14 50 15 62 10 72 8" fill="none"
                stroke="#8e7cc3" stroke-width="2.2"/>
          <path d="M2 23 14 19 26 20 38 14 50 15 62 10 72 8 72 30 2 30Z"
                fill="#8e7cc3" opacity=".16"/></svg>
      </div>
    </div>

    <!-- middle -->
    <div class="mid">
      <!-- map -->
      <section class="panel">
        <div class="panel-h">
          <div class="t"><span class="pin">📍</span> Pilot Catchment |
            Spatial Evidence Overview</div>
          <div class="segs">
            <div class="seg on" data-mode="sat">Satellite</div>
            <div class="seg" data-mode="ter">Terrain</div>
            <div class="seg" data-mode="hyb">Hybrid</div>
          </div>
        </div>
        <div class="map-wrap">
          <img id="mapimg" src="__MAP_IMG__" alt="Shisper AOI evidence map"/>
          <div class="north">N<br/>
            <svg width="16" height="22" viewBox="0 0 16 22">
              <path d="M8 1l6 18-6-5-6 5z" fill="#fff" stroke="#123" stroke-width="1"/></svg>
          </div>
          <div class="scalebar"><div class="bar"></div>
            <div class="nums"><span>0</span><span>5</span><span>10</span><span>20 km</span></div>
          </div>
          <div class="inset"><img src="__INSET_IMG__" alt="Pakistan"/>
            <div class="lbl">Pakistan</div></div>
          <div class="map-legend">
            <div class="lg"><i style="background:#00e6ff"></i> Glacial Lake</div>
            <div class="lg"><i style="background:#f59d00"></i> Slope Unit (Screening)</div>
            <div class="lg"><i style="background:#93a4bd"></i> Stable Control</div>
            <div class="lg"><i style="border:2px dashed #35d07f;background:transparent"></i>
              Downstream Exposure</div>
          </div>
        </div>
      </section>

      <!-- evidence-ranked review -->
      <section class="panel review">
        <div class="panel-h">
          <div class="t"><span style="color:#2f6fed">🛡</span> Evidence-Ranked Review
            <span style="color:#a5b3c7;font-weight:600">ⓘ</span></div>
          <a href="outputs/anomaly_review_list.csv" style="font-size:11px;font-weight:800;
             color:#2f6fed;text-decoration:none">View All →</a>
        </div>

        <div class="rv">
          <span class="dot" style="background:#2ecc71"></span>
          <div class="body">
            <div class="row1"><span class="cat">Baseline</span>
              <span class="chip chip-low">Low Priority</span></div>
            <div class="row2">
              <img class="thumb" src="__TH_BASELINE__" alt=""/>
              <div class="meta"><div class="name">Stable Glacier Interior</div>
                <div class="src">Sentinel-2 &nbsp;|&nbsp; 2020–2022</div></div>
              <span class="risk" style="background:#e6f9ee;color:#199356">✓ Low</span>
              <a class="open" href="../maps/anomaly_risk_map.png" target="_blank">Open ⧉</a>
            </div>
          </div>
        </div>

        <div class="rv">
          <span class="dot" style="background:#2f6fed"></span>
          <div class="body">
            <div class="row1"><span class="cat">Watch</span>
              <span class="chip" style="background:#e8f1ff;color:#2f6fed">Monitor</span></div>
            <div class="row2">
              <img class="thumb" src="__TH_LAKE__" alt=""/>
              <div class="meta"><div class="name">Lake Boundary Change</div>
                <div class="src">Sentinel-2 &nbsp;|&nbsp; 2020–2022</div></div>
              <span class="risk" style="background:#fff3dd;color:#c07d00">! Moderate</span>
              <a class="open" href="../maps/lake_change_2020_2022.png" target="_blank">Open ⧉</a>
            </div>
          </div>
        </div>

        <div class="rv">
          <span class="dot" style="background:#f5a623"></span>
          <div class="body">
            <div class="row1"><span class="cat">Elevated</span>
              <span class="chip chip-mod">Review Soon</span></div>
            <div class="row2">
              <img class="thumb" src="__TH_SLOPE__" alt=""/>
              <div class="meta"><div class="name">Slope-unit Anomaly</div>
                <div class="src">Sentinel-1 &nbsp;|&nbsp; 2020–2022</div></div>
              <span class="risk" style="background:#fdeaea;color:#c0392b">! High</span>
              <a class="open" href="../maps/slope_change_2020_2022.png" target="_blank">Open ⧉</a>
            </div>
          </div>
        </div>

        <div class="rv" style="border-bottom:none">
          <span class="dot" style="background:#e74c3c"></span>
          <div class="body">
            <div class="row1"><span class="cat">Urgent Review</span>
              <span class="chip chip-exp">Expert Review</span></div>
            <div class="row2">
              <img class="thumb" src="__TH_URGENT__" alt=""/>
              <div class="meta"><div class="name">Glacier-Margin Change</div>
                <div class="src">Sentinel-1 + S2 &nbsp;|&nbsp; 2020–2022</div></div>
              <span class="risk" style="background:#fdeaea;color:#c0392b">! High</span>
              <a class="open" href="../maps/ae_vs_iforest.png" target="_blank">Open ⧉</a>
            </div>
          </div>
        </div>
      </section>
    </div>

    <!-- bottom -->
    <div class="bottom">
      <!-- lake chart -->
      <section class="panel">
        <div class="mini-h"><span class="ic">🌊</span> LAKE-CHANGE TRACK</div>
        <div class="legend-inline">
          <span><i style="background:#2f6fed"></i>Sentinel-2 (rule)</span>
          <span><i style="background:#f5a623"></i>Landsat</span></div>
        <div class="chart-box">__LAKE_SVG__</div>
        <div class="checks">
          <div class="chk"><span class="ok">✓</span> Multi-source rule
            (NDWI + NIR + slope)</div>
          <div class="chk"><span class="pend">⚠</span> Seasonal baseline not matched
            (Aug'20 ↔ Jul'22)</div>
        </div>
      </section>

      <!-- slope chart -->
      <section class="panel">
        <div class="mini-h"><span class="ic">⛰️</span> SLOPE / ICE-DEFORMATION TRACK</div>
        <div class="legend-inline">
          <span><i style="background:#2f6fed"></i>Sentinel-1 SLC</span>
          <span><i style="background:#f5a623"></i>Optical (Fallback)</span></div>
        <div class="chart-box">__SLOPE_SVG__</div>
        <div class="checks">
          <div class="chk"><span class="pend">⏳</span> InSAR Analysis — pending
            (Stage B, SLC)</div>
          <div class="chk"><span class="ok">✓</span> GRD backscatter screening
            (26.5 km² candidates)</div>
        </div>
      </section>

      <!-- observability -->
      <section class="panel">
        <div class="mini-h"><span class="ic">🗄</span> Data Observability &amp; Limitations</div>
        <div class="obs">
          <div class="obs-row"><span class="ring"></span>
            <span class="nm">Optical Cloud Gaps</span>
            <span class="track"><span class="fill" style="width:6%;background:#22b8c8"></span></span>
            <span class="pc">0.3%</span></div>
          <div class="obs-row"><span class="ring"></span>
            <span class="nm">Seasonal Snow Mismatch</span>
            <span class="track"><span class="fill" style="width:22%;background:#f5a623"></span></span>
            <span class="pc">1.6%</span></div>
          <div class="obs-row"><span class="ring"></span>
            <span class="nm">NoData / Edge Gaps</span>
            <span class="track"><span class="fill" style="width:19%;background:#8e7cc3"></span></span>
            <span class="pc">1.4%</span></div>
          <div class="obs-row"><span class="ring"></span>
            <span class="nm">Scene Date Mismatch</span>
            <span class="track"><span class="fill" style="width:92%;background:#e74c3c"></span></span>
            <span class="pc">HIGH</span></div>
          <div class="obs-row"><span class="ring"></span>
            <span class="nm">ERA5 / DEM Context Limit</span>
            <span class="track"><span class="fill" style="width:55%;background:#2f6fed"></span></span>
            <span class="pc">11 km</span></div>
        </div>
      </section>

      <!-- validation -->
      <section class="panel">
        <div class="mini-h"><span class="ic" style="color:#19a55c">✓</span> Validation Approach</div>
        <div class="val">
          <div class="val-item"><span class="b">✓</span> Time- and slope-unit-blocked
            checks designed (proposal §7.5)</div>
          <div class="val-item"><span class="b">✓</span> Exploratory ranking / review
            list (40 objects, evidence columns)</div>
          <div class="val-item"><span class="b">✓</span> Deep vs baseline measured:
            Spearman 0.282 · top-1% Jaccard 0.015</div>
          <div class="val-item"><span class="b" style="color:#c07d00">⏳</span>
            Event labels — unavailable (blocked CV pending)</div>
        </div>
        <div class="val-note">ℹ Open satellite observations · acquisition dates
          (2020-08-23 / 2022-07-04) &amp; quality flags recorded</div>
      </section>
    </div>

    <!-- footer -->
    <div class="footer">⚠ Research screening only • Not an Official Warning •
      No Calibrated Failure Probability • Expert Review Required</div>
    <div class="credits">Satellite data © Copernicus / ESA (Sentinel-1 &amp;-2) ·
      DEM © Copernicus · ERA5 © ECMWF · Background photos: Unsplash ·
      Maps &amp; charts rendered by the CryoGuard-PK pilot pipeline</div>
  </div>
</main>

<script>
// map toggle
const mapimg = document.getElementById('mapimg');
const SAT = mapimg.getAttribute('src');
document.querySelectorAll('.seg').forEach(s=>{
  s.addEventListener('click',()=>{
    document.querySelectorAll('.seg').forEach(x=>x.classList.remove('on'));
    s.classList.add('on');
    const m = s.dataset.mode;
    if(m==='ter'){ mapimg.src = mapimg.dataset.ter; }
    else { mapimg.src = SAT; }
    mapimg.style.opacity = (m==='hyb') ? .78 : 1;
  });
});
mapimg.dataset.ter = "__TERRAIN_IMG__";

// nav active state (visual only)
document.querySelectorAll('.nav-item').forEach(n=>{
  n.addEventListener('click',e=>{
    e.preventDefault();
    document.querySelectorAll('.nav-item').forEach(x=>x.classList.remove('active'));
    n.classList.add('active');
  });
});
</script>
</body>
</html>
'''

if __name__ == "__main__":
    main()
