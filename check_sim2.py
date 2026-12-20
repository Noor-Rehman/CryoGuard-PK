with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Find all occurrences of Temporal Simulation
import re
positions = [m.start() for m in re.finditer('Temporal Simulation', c)]
print('Temporal Simulation positions:', positions)

# Find all occurrences of sim-year
positions2 = [m.start() for m in re.finditer('sim-year', c)]
print('sim-year positions:', positions2)

# Check v-overview section
vo = c.find('id="v-overview"')
print('v-overview at:', vo)
# Check if sim-year is between v-overview and v-map
vmap = c.find('id="v-map"')
print('v-map at:', vmap)
sim_in_overview = any(vo < p < vmap for p in positions2)
print('sim-year in overview section:', sim_in_overview)

# Check if it's in the JS code
js_start = c.find('__APP_JS__')
if js_start >= 0:
    js_section = c[js_start:]
    sim_in_js = 'sim-year' in js_section
    print('sim-year in JS section:', sim_in_js)