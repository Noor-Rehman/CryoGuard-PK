import os, re
c = open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8').read()
print('size', len(c))
for term in ['id="v-overview"', 'id="v-map"', 'id="v-lake"', 'id="v-slope"', 'id="v-review"',
             'id="v-analytics"', 'id="v-data"', 'id="v-reports"', 'id="v-settings"',
             'id="map-ov"', 'id="map-full"', 'id="donut-ov"', 'id="ovchart"',
             'Temporal Simulation', 'id="sim-year"', 'initTemporalSimulation',
             'Analytics Overview', 'mlabel']:
    print('%-28s %d' % (term, c.count(term)))
