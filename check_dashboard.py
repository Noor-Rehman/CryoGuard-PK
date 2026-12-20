with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()
# Check for key graph elements
idx = c.find('id="ovchart"')
if idx >= 0:
    print('--- ovchart section ---')
    print(c[idx:idx+500])
else:
    print('ovchart NOT found')

idx2 = c.find('id="donut-ov"')
if idx2 >= 0:
    print('--- donut-ov section ---')
    print(c[idx2:idx2+400])
else:
    print('donut-ov NOT found')
PYEOF