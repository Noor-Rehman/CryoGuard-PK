with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Check for simulation in different contexts
# Look for "Temporal Simulation" specifically
sim_count = c.count('Temporal Simulation')
print('Temporal Simulation count:', sim_count)

# Find all occurrences of sim-year
import re
sim_year_positions = [m.start() for m in re.finditer('id="sim-year"', c)]
print('sim-year positions:', sim_year_positions)

# Check v-overview specifically
vo_start = c.find('id="v-overview"')
vo_end = c.find('</section>', vo_start) + len('</section>')
overview_section = c[vo_start:vo_end]
print('\\nTemporal Simulation in v-overview:', 'Temporal Simulation' in overview_section)

# Check if map has overlapping issues - look for CSS/style issues
# Check the map section
map_start = c.find('id="map-ov"')
if map_start >= 0:
    print('\\nmap-ov at position:', map_start)
    # Check what's around it
    print('Context 200 chars around map-ov:')
    print(c[map_start-100:map_start+200])

# Check for any overlapping/overlaid elements
# Look for duplicate or conflicting position:absolute
abs_count = c.count('position:absolute')
print('\\nposition:absolute count:', abs_count)

# Check for any full-screen or covering elements
vw_count = c.count('width:100%')
print('width:100% count:', vw_count)