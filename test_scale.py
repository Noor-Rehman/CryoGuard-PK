"""Diagnose S2 band scaling (PB04 radiometric offset) + provider NDWI mismatch."""
import json
import urllib.request
import numpy as np

UA = {"User-Agent": "CryoGuard-PK/1.0"}
AOI = (74.4423, 36.3904, 74.7908, 36.4722)


def search(d0, d1):
    body = {"collections": ["sentinel-2-l2a"], "bbox": list(AOI),
            "datetime": f"{d0}T00:00:00Z/{d1}T23:59:59Z", "limit": 100}
    req = urllib.request.Request(
        "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["features"]


for lbl, d0, d1 in (("2020", "2020-08-20", "2020-08-26"),
                    ("2021", "2021-07-07", "2021-07-12"),
                    ("2024", "2024-09-19", "2024-09-24")):
    items = [f for f in search(d0, d1) if "T43SDA" in f["assets"]["B03"]["href"]]
    if not items:
        print(lbl, "no item"); continue
    it = sorted(items, key=lambda f: f["properties"].get("eo:cloud_cover") or 99)[0]
    print("=" * 70)
    print(lbl, it["id"][:60], "cloud", it["properties"].get("eo:cloud_cover"))
    for k in sorted(it["properties"]):
        if any(s in k.lower() for s in ("offset", "scale", "baseline", "reflect",
                                        "processing", "quant")):
            print("   prop", k, "=", it["properties"][k])
    for b in ("B03", "B08", "B11"):
        rb = it["assets"].get(b, {}).get("raster:bands")
        print(f"    {b}: {json.dumps(rb, default=str)}")
