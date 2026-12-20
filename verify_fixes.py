with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Check ovchart min-height
idx = c.find('id="ovchart"')
if idx >= 0:
    start = c.rfind('style="', idx)
    if start >= 0:
        end = c.find('"', start + 7)
        style = c[start+7:end]
        print('ovchart style:', style)

# Check sim-year in overview
idx2 = c.find('id="v-overview"')
if idx2 >= 0:
    overview_section = c[idx2:idx2+5000]
    has_sim = 'sim-year' in overview_section
    print('sim-year in v-overview:', has_sim)

# Check donut-ov style
idx3 = c.find('id="donut-ov"')
if idx3 >= 0:
    start = c.rfind('style="', idx3)
    if start >= 0:
        end = c.find('"', start + 7)
        style = c[start+7:end]
        print('donut-ov style:', style)

# Check sim-year in settings (should NOT be there or minimal)
idx4 = c.find('v-settings')
if idx4 >= 0:
    settings_section = c[idx4:idx4+3000]
    has_sim = 'sim-year' in settings_section
    print('sim-year in v-settings:', has_sim)

# Check that simulation JS is present
for term in ['initTemporalSimulation', 'sim-play', 'sim-year', 'sim-month']:
    count = c.count(term)
    print(f'  "{term}": {count} occurrences')

print('\\nAll checks complete')