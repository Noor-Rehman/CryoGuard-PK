import json, urllib.request, urllib.parse, time
import rasterio
from rasterio.windows import from_bounds, Window

UA = {"User-Agent": "CryoGuard-PK/1.0"}
BBOX = (74.4423, 36.3904, 74.7908, 36.4722)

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
        "datetime": "2024-08-01T00:00:00Z/2024-09-30T23:59:59Z", "limit": 30}
items = post("https://planetarycomputer.microsoft.com/api/stac/v1/search", body)["features"]
items.sort(key=lambda f: f["properties"].get("eo:cloud_cover") or 99)
it = items[0]
print("item:", it["id"], "cloud:", it["properties"]["eo:cloud_cover"])
print("tile from id:", it["id"].split("_")[-2])

signed = sign(it["assets"]["B03"]["href"])
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
    with rasterio.open("/vsicurl/" + signed) as ds:
        print("ds.bounds:", ds.bounds, "res:", ds.res, "size:", ds.width, ds.height)
        from pyproj import Transformer as TF
        tr = TF.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)
        x0, y0 = tr.transform(BBOX[0], BBOX[1])
        x1, y1 = tr.transform(BBOX[2], BBOX[3])
        print("AOI UTM   :", (x0, y0, x1, y1))
        w = from_bounds(x0, y0, x1, y1, ds.transform)
        print("raw window:", w)
        c0 = max(0, int(w.col_off)); r0 = max(0, int(w.row_off))
        c1 = min(ds.width, int(w.col_off + w.width) + 1)
        r1 = min(ds.height, int(w.row_off + w.height) + 1)
        w3 = Window(c0, r0, c1 - c0, r1 - r0)
        print("clamped   :", w3)
        t = time.time()
        a = ds.read(1, window=w3)
        print("read", a.shape, "range", int(a.min()), int(a.max()), f"{time.time()-t:.1f}s")

        # does AOI fit inside the tile at all?
        inter = not (BBOX[2] < ds.bounds.left or BBOX[0] > ds.bounds.right or
                     BBOX[3] < ds.bounds.bottom or BBOX[1] > ds.bounds.top)
        print("intersects:", inter)
