with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Check what's around position 2007222
pos = 2007222
print('Context around 2007222:')
print(c[pos-200:pos+200])

print('\\n--- Checking if this is in v-overview or v-settings ---')
# Find v-overview and v-settings positions
vo = c.find('id="v-overview"')
vs = c.find('id="v-settings"')
print('v-overview at:', vo)
print('v-settings at:', vs)

# Is 2007222 between vo and vs?
if vo >= 0 and vs >= 0:
    if vo < 2007222 < vs:
        print('Position 2007222 is BETWEEN v-overview and v-settings')
    elif vs < 2007222 < vo:
        print('Position 2007222 is BETWEEN v-settings and v-overview')
    else:
        print('Position 2007222 is NOT between v-overview and v-settings')