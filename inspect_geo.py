import json
d = json.load(open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\data_v3.json', encoding='utf-8'))
lk = d['lake']
print('lake type:', type(lk))
if isinstance(lk, dict):
    print('keys:', list(lk.keys()))
    rows = lk.get('rows') or lk.get('lakes')
else:
    rows = lk
if rows:
    print('n rows', len(rows))
    print('sample:', json.dumps(rows[0], indent=1)[:600])
print()
lo = d['lake_objects']
print('lake_objects type:', type(lo), (list(lo.keys()) if isinstance(lo, dict) else len(lo)))
if isinstance(lo, dict):
    r2 = lo.get('rows')
    if r2: print('n', len(r2), 'sample', r2[0])
elif isinstance(lo, list):
    print('sample', lo[0])
print()
g = d['geo']
print('geo keys:', list(g.keys()))
for k, v in g.items():
    s = json.dumps(v)
    print('  %-10s %s' % (k, s[:220]))
