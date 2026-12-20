with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

checks = {
    'ovchart exists': 'id="ovchart"' in c,
    'donut-ov exists': 'id="donut-ov"' in c,
    'sim-year exists': 'id="sim-year"' in c,
    'sim-month exists': 'id="sim-month"' in c,
    'sim-play exists': 'id="sim-play"' in c,
    'sim-display exists': 'id="sim-display"' in c,
    'initTemporalSimulation exists': 'initTemporalSimulation' in c,
    'monthly_climate exists': 'monthly_climate' in c,
    'lake_objects_monthly exists': 'lake_objects_monthly' in c,
    'v-overview exists': 'id="v-overview"' in c,
    'v-settings exists': 'id="v-settings"' in c,
    'cnt-1 exists': 'cnt-1' in c,
    'lg-low exists': 'lg-low' in c,
}

all_pass = True
for name, result in checks.items():
    status = 'PASS' if result else 'FAIL'
    print('  ' + status + ': ' + name)
    if not result:
        all_pass = False

print()
if all_pass:
    print('All key elements present!')
else:
    print('Some elements missing!')