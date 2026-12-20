c = open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8').read()
for t in ['#donut-ov svg', '.chartbox{flex:1;padding:4px', '.bot{height:126px}',
          'total(2022)', "join(' \\u00b7 ')", 'parts.join(', 'lakemarks', 'initMapSim']:
    print('%-32s %s' % (t, c.count(t)))
# show the donut rule context
i = c.find('#donut-ov svg')
print()
print('donut rule context:', repr(c[i-80:i+80]) if i >= 0 else 'NOT FOUND')
i2 = c.find('.chartbox{flex:1;padding:4px')
print('chartbox rule:', repr(c[i2:i2+80]) if i2 >= 0 else 'NOT FOUND')
