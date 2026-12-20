with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Count key elements
import_count = c.count('id="')
print('Total id= occurrences:', import_count)

# Check for simulation controls locations
for term in ['v-settings', 'v-overview', 'initTemporalSimulation', 'sim-year', 'sim-month']:
    pos = c.find(term)
    print(f'  "{term}": at position {pos}')

# Check graph containers
for term in ['ovchart', 'donut-ov', 'c-hist', 'c-scatter', 'c-lake', 'c-slope']:
    count = c.count(term)
    print(f'  "{term}": {count} occurrences')

# Check for temp simulation JS
for term in ['initTemporalSimulation', 'sim-play', 'sim-year', 'sim-month']:
    count = c.count(term)
    print(f'  "{term}": {count} occurrences')