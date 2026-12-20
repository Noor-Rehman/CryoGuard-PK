import json, pathlib, re

h = pathlib.Path(r"C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html").read_text(encoding="utf-8")
m = re.search(r'<script id="cgdata" type="application/json">(.*?)</script>', h, re.S)
d = json.loads(m.group(1))
tl, mc = d["timeline"], d["monthly_climate"]
print("meta s2/s1:", tl["meta"]["s2_n"], tl["meta"]["s1_n"],
      "| monthly sums:", sum(x["s2"] for x in mc), sum(x["s1"] for x in mc))
print("yearly s2:", [y["s2"] for y in tl["years"]], "sum", sum(y["s2"] for y in tl["years"]))
temps = [x["temp_c"] for x in mc]
print("monthly T min/max:", min(temps), max(temps))
print("sample months:", [(mc[i]["key"], mc[i]["temp_c"], mc[i]["precip_mm"], mc[i]["s2"], mc[i]["s1"]) for i in (0, 6, 82)])
print("unresolved:", sorted(set(re.findall(r"__[A-Z][A-Z0-9_]{1,30}__", h))) or "NONE")
