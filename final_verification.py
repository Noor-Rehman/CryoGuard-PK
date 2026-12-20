with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Check each item
result1 = 'Temporal Simulation' not in c[c.find('id="v-overview"'):c.find('id="v-overview"')+5000] if c.find('id="v-overview"') >= 0 else True
result2 = 'id="ovchart"' in c
result3 = 'id="donut-ov"' in c
result4 = 'sim-year' not in c[c.find('id="v-overview"'):c.find('id="v-overview"')+5000] if c.find('id="v-overview"') >= 0 else True
result5 = 'class="kpis"' in c
result6 = 'id="map-ov"' in c

print('1. No sim in v-overview:', result1)
print('2. ovchart exists:', result2)
print('3. donut-ov exists:', result3)
print('4. No sim in v-overview (2):', result4)
print('5. kpis exist:', result5)
print('6. map exists:', result6)

all_pass = all([result1, result2, result3, result4, result5, result6])
print('\\nAll pass:', all_pass)