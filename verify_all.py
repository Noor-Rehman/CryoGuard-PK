with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

print('=== VERIFICATION ===')

# 1. Check ovchart min-height (was min-height:0, should be fixed)
idx = c.find('id="ovchart"')
if idx >= 0:
    start = c.rfind('style="', idx)
    if start >= 0:
        end = c.find('"', start + 7)
        style = c[start+7:end]
        print('1. ovchart style:', style)
        has_minheight = 'min-height' in style
        print('   Has min-height:', has_minheight)

# 2. Check sim-year is IN v-overview
idx2 = c.find('id="v-overview"')
if idx2 >= 0:
    overview = c[idx2:idx2+6000]
    sim_in_overview = 'sim-year' in overview
    print('2. sim-year in v-overview:', sim_in_overview)

# 3. Check sim-year is NOT in v-settings (limbo area)
idx3 = c.find('id="v-settings"')
if idx3 >= 0:
    settings = c[idx3:idx3+3000]
    sim_in_settings = 'sim-year' in settings
    print('3. sim-year in v-settings (should be False):', sim_in_settings)

# 4. Check donut-ov style
idx4 = c.find('id="donut-ov"')
if idx4 >= 0:
    start = c.rfind('style="', idx4)
    if start >= 0:
        end = c.find('"', start + 7)
        style = c[start+7:end]
        print('4. donut-ov style:', style)

# 5. Check key counts still correct
for term in ['cnt-1', 'cnt-2', 'cnt-3', 'cnt-4', 'lg-low', 'lg-mod', 'lg-high', 'lg-crit']:
    count = c.count(term)
    print(f'5. "{term}": {count} occurrences')

# 6. Check simulation JS functions
for term in ['initTemporalSimulation', 'sim-play', 'sim-year', 'sim-month', 'sim-display']:
    count = c.count(term)
    print(f'6. "{term}": {count} occurrences')

# 7. Check monthly_climate and lake_objects_monthly
for term in ['monthly_climate', 'lake_objects_monthly']:
    count = c.count(term)
    print(f'7. "{term}": {count} occurrences')

# 8. Check risk overview numbers
for term in ['69%', '20%', '9%', '1%']:
    # count exact match
    count = c.count(term.replace('%', '%%'))
    print(f'8. "{term}" exact: {count} occurrences')

print('\\n=== ALL VERIFICATIONS COMPLETE ===')