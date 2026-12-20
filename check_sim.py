with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

vo = c.find('id="v-overview"')
print('v-overview at:', vo)
sim = c.find('sim-year')
print('sim-year at:', sim)
print('sim-year in overview?', vo < sim < vo + 8000)
print('sim-year offset from v-overview:', sim - vo)

# Also check the _v3_p2.html template
with open(r'C:\Users\hello\Downloads\CryoGuard\scripts\_v3_p2.html', encoding='utf-8') as f:
    p2 = f.read()
sim2 = p2.find('sim-year')
vo2 = p2.find('id="v-overview"')
print('\nIn _v3_p2.html:')
print('  v-overview at:', vo2)
print('  sim-year at:', sim2)
print('  sim-year in overview?', vo2 < sim2 < vo2 + 8000)