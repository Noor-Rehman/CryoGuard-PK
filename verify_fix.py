with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

print('1. sim-year in file:', 'sim-year' in c)
print('2. Temporal Simulation text:', 'Temporal Simulation' in c)

vo = c.find('id="v-overview"')
print('3. v-overview at:', vo)

kpis = c.find('class="kpis"')
print('4. kpis at:', kpis)

mid = c.find('section class="mid"')
print('5. mid section at:', mid)

print('6. map related elements:')
print('   id="map-ov":', 'id="map-ov"' in c)
print('   mw style:', 'mw' in c)

print('\\n7. Other features:')
for term in ['ovchart', 'donut-ov', 'monthly_climate', 'lake_objects_monthly', 'sim-play']:
    print(f'   {term}: {term in c}')

print('\\n8. Key counts:')
for term in ['cnt-1', 'cnt-2', 'cnt-3', 'cnt-4']:
    count = c.count(term)
    print(f'   cnt-{term.split("-")[1]}: {count} occurrences')

print('\\n8. initTemporalSimulation:', 'initTemporalSimulation' in c)

print('\\nAll checks complete!')