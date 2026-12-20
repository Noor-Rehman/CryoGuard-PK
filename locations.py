with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Show context around simulation controls
print('--- sim-year position ---')
pos = c.find('sim-year')
print(c[pos-100:pos+100])

print('\\n--- sim-month position ---')
pos = c.find('sim-month')
print(c[pos-100:pos+100])

print('\\n--- sim-play position ---')
pos = c.find('sim-play')
print(c[pos-100:pos+100])

print('\\n--- sim-display position ---')
pos = c.find('sim-display')
print(c[pos-100:pos+100])

print('\\n--- v-settings position ---')
pos = c.find('v-settings')
print(c[pos-200:pos+500])

print('\\n--- v-overview position ---')
pos = c.find('v-overview')
print(c[pos-200:pos+500])