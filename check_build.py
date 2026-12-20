import json, pathlib, re

h = pathlib.Path(r"C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html").read_text(encoding="utf-8")
m = re.search(r'<script id="cgdata" type="application/json">(.*?)</script>', h, re.S)
d = json.loads(m.group(1))
tl = d.get("timeline", {})
mc = d["monthly_climate"]
print("timeline:", tl["meta"]["range"], "| months:", len(mc), "| years:", len(tl["years"]),
      "| first/last:", mc[0]["key"], mc[-1]["key"], "| partial-last:", mc[-1]["partial"])
print("yearly:", [(y["y"], y["temp_c"], y["precip_mm"], y["s2"], y["s1"], y["partial"]) for y in tl["years"]])

toks = sorted(set(re.findall(r"__[A-Z][A-Z0-9_]{1,30}__", h)))
print("unresolved tokens:", toks or "NONE")

# key UI strings present
for s in ["simrow2", "tl-range", "tl-play", "Data frequency", "83 real calendar months",
          "ERA5 annual (AOI)", "Scene Dates &amp; Temporal Coverage", "2020\u20132026"]:
    print(("OK  " if s in h else "MISS") + " " + s)

# JS syntax: all parts concatenated as the builder does
S = pathlib.Path(r"C:\Users\hello\Downloads\CryoGuard\scripts")
parts = ["_v3_core.js", "_v3_maps.js", "_v3_sim.js", "_v3_tables.js", "_v3_charts.js"]
js = "\n".join((S / p).read_text(encoding="utf-8") for p in parts) + "\nBOOT();\n"
out = pathlib.Path(r"C:\Users\hello\AppData\Local\Temp\opencode\_all_js.js")
out.write_text(js, encoding="utf-8")
print("js bytes:", len(js))

# the built file's inline app js should match this shape
i = js.find("function initMapSim")
print("initMapSim in bundle:", i != -1, "| old sim markers gone:",
      "lake epoch to display" not in h and "interpolated between the 2020" not in h)
