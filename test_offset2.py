"""Sign + read S2 product metadata -> BOA_ADD_OFFSET / QUANTIFICATION per scene."""
import json
import re
import urllib.parse
import urllib.request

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


def sign(href):
    u = ("https://planetarycomputer.microsoft.com/api/sas/v1/sign?href="
         + urllib.parse.quote(href, safe=""))
    req = urllib.request.Request(u, headers=dict(UA))
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read())["href"]


for year, day in [(2020, "2020-08-23"), (2021, "2021-07-09"), (2022, "2022-07-04"),
                  (2023, "2023-09-12"), (2024, "2024-09-21"), (2025, "2025-08-27"),
                  (2026, "2026-08-17")]:
    items = [f for f in search(day, day) if "T43SDA" in f["assets"]["B03"]["href"]]
    if not items:
        print(year, "NO ITEM"); continue
    it = items[0]
    a = it["assets"].get("product-metadata") or it["assets"].get("granule-metadata")
    if not a:
        print(year, "no metadata asset"); continue
    try:
        url = sign(a["href"])
        req = urllib.request.Request(url, headers=dict(UA))
        with urllib.request.urlopen(req, timeout=40) as r:
            txt = r.read().decode("utf-8", "replace")
    except Exception as e:
        print(year, "FAIL", repr(e)[:120]); continue
    offs = dict(re.findall(r"<(BOA_ADD_OFFSET_[^>]+)>([^<]+)<", txt))
    q = re.findall(r"<QUANTIFICATION_VALUE>([^<]+)<", txt)
    bl = re.findall(r"<PROCESSING_BASELINE>([^<]+)<", txt)
    print(f"{year} baseline={bl[:1]} quant={q[:1]} n_offsets={len(offs)}")
    print("   ", {k.replace('BOA_ADD_OFFSET_', ''): v for k, v in sorted(offs.items())})
