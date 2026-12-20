"""Signed windowed read test for S2 COGs (B03/B04 10m, B11 20m) over the AOI."""
import json, time, urllib.request, urllib.parse

UA = {"User-Agent": "CryoGuard-PK/1.0"}
BBOX = (74.4423, 36.3904, 74.7908, 36.4722)   # W, S, E, N

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

def sign(href):
    u = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href=" + urllib.parse.quote(href, safe="")
    req = urllib.request.Request(u, headers=dict(UA))
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())["href"]

body = {"collections": ["sentinel-2-l2a"], "bbox": list(BBOX),
        "datetime": "2024-08-01T00:00:00Z/2024-09-30T23:59:59Z", "limit": 20}
items = post("https://planetarycomputer.microsoft.com/api/stac/v1/search", body)["features"]
items.sort(key=lambda f: f["properties"].get("eo:cloud_cover") or 99)
it = items[0]
print("item:", it["id"], "cloud:", round(it["properties"]["eo:cloud_cover"], 2))

import rasterio
from rasterio.windows import from_bounds

for band in ("B03", "B04", "B11"):
    href = it["assets"][band]["href"]
    t0 = time.time()
    signed = sign(href)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        with rasterio.open("/vsicurl/" + signed) as ds:
            t1 = time.time()
            w = from_bounds(*BBOX, ds.transform)
            a = ds.read(1, window=w)
            t2 = time.time()
            print(f"{band}: open {t1-t0:.1f}s read {t2-t1:.1f}s shape={a.shape} "
                  f"dtype={a.dtype} range=[{int(a.min())},{int(a.max())}] res={ds.res}")
