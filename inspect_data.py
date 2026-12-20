import json, os
p = r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\data_v3.json'
d = json.load(open(p, encoding='utf-8'))
print('top keys:', sorted(d.keys()))
print()
mc = d.get('monthly_climate', [])
print('monthly_climate n=%d' % len(mc))
for e in mc[:3]:
    print('  ', e)
print()
lm = d.get('lake_objects_monthly', [])
print('lake_objects_monthly n=%d' % len(lm))
for e in lm[:3]:
    print('  ', e)
print()
for k in ['lakes', 'lake_rows', 'objects', 'scenes', 'climate']:
    if k in d:
        v = d[k]
        if isinstance(v, list):
            print('%s: list n=%d' % (k, len(v)))
            if v: print('   sample:', v[0] if not isinstance(v[0], (dict,)) else {kk: v[0][kk] for kk in list(v[0])[:8]})
        elif isinstance(v, dict):
            print('%s: dict keys=%s' % (k, list(v.keys())[:12]))
        else:
            print('%s: %s' % (k, v))
