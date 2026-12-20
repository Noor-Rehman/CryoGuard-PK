import os
base = r'C:\Users\hello\Downloads\CryoGuard\scripts'
p = os.path.join(base, '_v3_p2.html')
p2 = open(p, encoding='utf-8').read()
marker = '<!--__VIEWS__-->'
cut = p2.find('<!-- ============ VIEW: MONITORING MAP')
assert cut > 0, 'monitoring map comment not found'
# keep only from the Monitoring Map view onwards; drop duplicated overview + marker
new = p2[cut:]
assert 'id="v-overview"' not in new, 'overview still present'
assert 'id="v-map"' in new and 'id="v-settings"' in new
assert '<script id="cgdata"' in new, 'payload tag missing'
open(p, 'w', encoding='utf-8').write(new)
print('p2 trimmed: %d -> %d bytes' % (len(p2), len(new)))
print('head:', new[:90].replace('\n', ' | '))
