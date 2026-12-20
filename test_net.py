import json, urllib.request, sys

def post(url, body, timeout=25):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "CryoGuard/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())

def get(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": "CryoGuard/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()

# 1) Open-Meteo archive (real ERA5/ERA5-Land, no API key)
try:
    u = ("https://archive-api.open-meteo.com/v1/archive?latitude=36.43&longitude=74.61"
         "&start_date=2020-01-01&end_date=2026-10-31"
         "&daily=temperature_2m,precipitation_sum&timezone=auto")
    s, b = get(u, 30)
    j = json.loads(b)
    print("OPEN-METEO status", s, "keys", list(j.keys()))
    d = j.get("daily", {})
    print("  days:", len(d.get("time", [])), "first", d.get("time", [None])[0],
          "last", d.get("time", [None])[-1])
except Exception as e:
    print("OPEN-METEO FAILED:", type(e).__name__, e)

# 2) Planetary Computer STAC search (Sentinel-2 acquisitions over AOI)
try:
    body = {"collections": ["sentinel-2-l2a"],
            "bbox": [74.4423, 36.3904, 74.7908, 36.4722],
            "datetime": "2020-01-01T00:00:00Z/2026-11-23T00:00:00Z",
            "limit": 200}
    s, j = post("https://planetarycomputer.microsoft.com/api/stac/v1/search", body, 40)
    feats = j.get("features", [])
    print("PC STAC status", s, "features", len(feats), "matched", j.get("context", {}).get("matched"))
    if feats:
        f = feats[0]
        print("  sample id:", f.get("id"), "datetime:", f.get("properties", {}).get("datetime"),
              "cloud:", f.get("properties", {}).get("eo:cloud_cover"))
except Exception as e:
    print("PC STAC FAILED:", type(e).__name__, e)
