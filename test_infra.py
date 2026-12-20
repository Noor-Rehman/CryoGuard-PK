"""Infra test: Leaflet lib, real tile endpoints, Planetary Computer signing + COG window read."""
import json, time, urllib.request, urllib.error

UA = {"User-Agent": "CryoGuard-PK/1.0"}

def get(url, timeout=40, headers=None):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        return r.status, data, time.time() - t

# 1) Leaflet library
for u in ["https://unpkg.com/leaflet@1.9.4/dist/leaflet.js",
          "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css",
          "https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"]:
    try:
        s, d, dt = get(u)
        print(f"LEAFLET {s} {len(d):>7} B {dt:5.2f}s  {u}")
    except Exception as e:
        print("LEAFLET FAIL", u, e)

# 2) real tiles (256px png)
tiles = {
    "esri-imagery": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/12/1663/3277",
    "esri-terrain": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Terrain_Base/MapServer/tile/12/1663/3277",
    "esri-labels": "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/12/1663/3277",
    "esri-hillshade": "https://server.arcgisonline.com/ArcGIS/rest/services/Elevation/World_Hillshade/MapServer/tile/12/1663/3277",
    "osm": "https://tile.openstreetmap.org/12/3277/1663.png",
    "google-sat": "https://mt1.google.com/vt/lyrs=s&x=3277&y=1663&z=12",
}
for k, u in tiles.items():
    try:
        s, d, dt = get(u)
        ok = d[:4] == b"\x89PNG" or d[:2] == b"\xff\xd8" or b"PNG" in d[:16]
        print(f"TILE {k:14s} {s} {len(d):>6} B {dt:5.2f}s png={ok}")
    except Exception as e:
        print(f"TILE {k:14s} FAIL {e}")

# 3) packages
for p in ("pystac_client", "planetary_computer", "rasterio", "pyproj"):
    try:
        __import__(p); print("PKG ok", p)
    except Exception as e:
        print("PKG missing", p)

# 4) Planetary Computer: find a scene, sign B03, window-read the AOI
try:
    body = {"collections": ["sentinel-2-l2a"], "bbox": [74.4423, 36.3904, 74.7908, 36.4722],
            "datetime": "2024-08-01T00:00:00Z/2024-09-30T23:59:59Z", "limit": 20}
    req = urllib.request.Request("https://planetarycomputer.microsoft.com/api/stac/v1/search",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        items = json.loads(r.read())["features"]
    items.sort(key=lambda f: f["properties"].get("eo:cloud_cover") or 99)
    it = items[0]
    href = it["assets"]["B03"]["href"]
    print("STAC item:", it["id"], "cloud", it["properties"].get("eo:cloud_cover"), "href ok", bool(href))
    # signing attempts
    for sign_url in ["https://planetarycomputer.microsoft.com/api/sas/v1/token?href=" + urllib.parse.quote(href, safe=""),
                     "https://planetarycomputer.microsoft.com/api/sas/v1/sign"]:
        try:
            if sign_url.endswith("sign"):
                req = urllib.request.Request(sign_url, data=json.dumps({"href": href}).encode(),
                                             headers={"Content-Type": "application/json", **UA})
            else:
                req = urllib.request.Request(sign_url, headers=dict(UA))
            with urllib.request.urlopen(req, timeout=30) as r:
                j = json.loads(r.read())
            print("SIGN ->", sign_url.split("?")[0], list(j.keys())[:6])
            token = j.get("token") or j.get("signedHref") or ""
            if token and not token.startswith("http"):
                signed = href + ("&" if "?" in href else "?") + token
            else:
                signed = token or href
            print("signed len", len(signed), "has sig", "sig=" in signed or "sv=" in signed)
            # 5) window read
            import rasterio
            from rasterio.windows import from_bounds
            t0 = time.time()
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
                with rasterio.open("/vsicurl/" + signed) as ds:
                    print("COG", ds.width, "x", ds.height, ds.count, ds.dtypes[0], f"{time.time()-t0:.1f}s open")
                    w = from_bounds(74.4423, 36.3904, 74.7908, 36.4722, ds.transform)
                    t1 = time.time()
                    a = ds.read(1, window=w)
                    print("window read", a.shape, "min/max", int(a.min()), int(a.max()),
                          f"{time.time()-t1:.1f}s")
            break
        except Exception as e:
            print("SIGN/READ fail:", sign_url.split("?")[0], repr(e)[:200])
except Exception as e:
    print("PC pipeline fail:", repr(e)[:300])
