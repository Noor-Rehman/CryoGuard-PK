import pathlib

p = pathlib.Path(r"C:\Users\hello\Downloads\CryoGuard\scripts\_v3_maps.js")
src = p.read_text(encoding="utf-8")

start_marker = "/* ============================================================\n   Temporal simulation"
end_marker = "function initMaps() {"

i = src.find(start_marker)
j = src.find(end_marker)
assert i != -1 and j != -1 and i < j, (i, j)

new = src[:i] + "/* temporal simulation lives in _v3_sim.js (83-month real timeline) */\n\n" + src[j:]
p.write_text(new, encoding="utf-8")
print(f"maps.js: {len(src)} -> {len(new)} bytes (removed {j - i} bytes of old sim)")

# --- builder: include the new file ---
b = pathlib.Path(r"C:\Users\hello\Downloads\CryoGuard\scripts\12_build_dashboard_v3.py")
bs = b.read_text(encoding="utf-8")
old = '("_v3_core.js", "_v3_maps.js", "_v3_tables.js", "_v3_charts.js")'
newb = '("_v3_core.js", "_v3_maps.js", "_v3_sim.js", "_v3_tables.js", "_v3_charts.js")'
assert old in bs, "builder pattern not found"
bs = bs.replace(old, newb)
b.write_text(bs, encoding="utf-8")
print("builder: added _v3_sim.js to the JS bundle list")
