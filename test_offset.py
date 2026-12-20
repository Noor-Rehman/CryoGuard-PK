"""Fetch S2 L2A MTD metadata -> BOA_ADD_OFFSET per band (PB04+ radiometric offset)."""
import json
import re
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


SCENES = [(2021, "2021-07-09"), (2023, "2023-09-12"), (2024, "2024-09-21"),
          (2025, "2025-08-27"), (2026, "2026-08-17"), (2020, "2020-08-23"),
          (2022, "2022-07-04")]

for year, day in SCENES:
    y, m, d = day.split("-")
    items = [f for f in search(f"{y}-{m}-{d}", f"{y}-{m}-{d}")
             if "T43SDA" in f["assets"]["B03"]["href"]]
    if not items:
        print(year, "NO ITEM"); continue
    it = items[0]
    keys = sorted(it["assets"].keys())
    print("=" * 72)
    print(year, it["id"][:56], "| assets:", ",".join(keys))
    href = it["assets"]["B03"]["href"]
    base = href.split(".SAFE")[0] + ".SAFE/"
    xml = base + "MTD_MSIL2A.xml"
    try:
        req = urllib.request.Request(xml, headers=dict(UA))
        with urllib.request.urlopen(req, timeout=40) as r:
            txt = r.read().decode("utf-8", "replace")
        print("   xml", len(txt), "bytes  quant:",
              re.findall(r"<QUANTIFICATION_VALUE>([^<]+)<", txt)[:1],
              " baseline:", re.findall(r"<PROCESSING_BASELINE>([^<]+)<", txt)[:1])
        offs = re.findall(r"<(BOA_ADD_OFFSET_[^>]+)>([^<]+)<", txt)
        print("   offsets:", {k.replace("BOA_ADD_OFFSET_", ""): v for k, v in offs})
    except Exception as e:
        print("   XML FAIL", repr(e)[:160], "| trying assets")
        for k in keys:
            if "metadata" in k.lower() or "mtl" in k.lower() or k.endswith(".xml"):
                print("   candidate asset:", k, it["assets"][k]["href"][:120])
