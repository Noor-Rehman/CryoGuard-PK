"""Test direct/signed access to a Planetary Computer Sentinel-2 COG."""
import json, urllib.request, urllib.parse, urllib.error, time

UA = {"User-Agent": "CryoGuard-PK/1.0"}

# fetch a real asset href from STAC first
body = {"collections": ["sentinel-2-l2a"], "bbox": [74.4423, 36.3904, 74.7908, 36.4722],
        "datetime": "2024-08-01T00:00:00Z/2024-09-30T23:59:59Z", "limit": 20}
req = urllib.request.Request("https://planetarycomputer.microsoft.com/api/stac/v1/search",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json", **UA})
with urllib.request.urlopen(req, timeout=60) as r:
    items = json.loads(r.read())["features"]
items.sort(key=lambda f: f["properties"].get("eo:cloud_cover") or 99)
href = items[0]["assets"]["B03"]["href"]
print("href:", href)

def try_get(url, headers=None, timeout=30, byte_range=None):
    h = {**UA, **(headers or {})}
    if byte_range:
        h["Range"] = byte_range
    req = urllib.request.Request(url, headers=h)
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(64)
        return r.status, dict(r.headers), len(data), time.time() - t

# 1) direct anonymous read?
for label, u in [
    ("direct", href),
    ("list", "https://sentinel2l2a.blob.core.windows.net/sentinel2-l2a?restype=container&comp=list&maxresults=1"),
]:
    try:
        st, hd, n, dt = try_get(u, byte_range="bytes=0-63" if label == "direct" else None)
        print(f"{label}: {st} {dt:.2f}s ctype={hd.get('Content-Type')} "
              f"cr={hd.get('Content-Range')} len={hd.get('Content-Length')}")
    except urllib.error.HTTPError as e:
        print(f"{label}: HTTP {e.code} {e.read()[:200]}")
    except Exception as e:
        print(f"{label}: FAIL {e!r}"[:200])

# 2) signing endpoints
sign_hrefs = urllib.parse.quote(href, safe="")
cands = [
    ("GET", "https://planetarycomputer.microsoft.com/api/sas/v1/token?href=" + sign_hrefs, None),
    ("GET", "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href=" + sign_hrefs, None),
    ("POST", "https://planetarycomputer.microsoft.com/api/sas/v1/token", json.dumps({"href": href}).encode()),
    ("POST", "https://planetarycomputer.microsoft.com/api/sas/v1/sign", json.dumps({"href": href}).encode()),
    ("GET", "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel2-l2a", None),
]
for method, u, body in cands:
    try:
        req = urllib.request.Request(u, data=body, method=method,
                                     headers={**UA, "Content-Type": "application/json"} if body else dict(UA))
        with urllib.request.urlopen(req, timeout=20) as r:
            j = json.loads(r.read())
            print(f"{method} {u.split('?')[0]} -> {r.status} keys={list(j.keys())[:8]}")
    except urllib.error.HTTPError as e:
        print(f"{method} {u.split('?')[0]} -> HTTP {e.code}")
    except Exception as e:
        print(f"{method} {u.split('?')[0]} -> FAIL {e!r}"[:160])
