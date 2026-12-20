import io, os, re
base = r'C:\Users\hello\Downloads\CryoGuard\scripts'
for fn in ['_v3_p1.html', '_v3_p2.html']:
    p = os.path.join(base, fn)
    c = open(p, encoding='utf-8').read()
    print('==== %s  (len=%d) ====' % (fn, len(c)))
    for term in ['id="v-overview"', 'id="v-map"', 'id="v-settings"', '<!--__VIEWS__-->', 'Temporal Simulation', 'id="sim-year"', 'class="kpis"', 'section class="mid"', 'id="map-ov"', 'id="donut-ov"', 'id="ovchart"']:
        idxs = [m.start() for m in re.finditer(re.escape(term), c)]
        print('  %-28s %s' % (term, idxs))
    print()

# builder: how templates are combined
b = open(os.path.join(base, '12_build_dashboard_v3.py'), encoding='utf-8').read()
print('==== builder references ====')
for line in b.splitlines():
    if '_v3_p1' in line or '_v3_p2' in line or 'VIEWS' in line or 'p1' in line and 'html' in line:
        print('  ', line.strip())
