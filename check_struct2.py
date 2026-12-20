with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

sim_pos = 2007016
print('Context at sim_pos 2007016:')
print(c[sim_pos-100:sim_pos+300])

vo = c.find('id="v-overview"')
print('\\nv-overview at:', vo)

mid = c.find('section class="mid"')
print('\\nmid section at:', mid)

kpis = c.find('class="kpis"')
print('\\nkpis at:', kpis)

for term in ['v-overview', 'v-map', 'v-settings', 'v-analytics']:
    pos = c.find('id="' + term + '"')
    print(f'{term} at position {pos}')