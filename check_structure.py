with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Check what's at the insert position (404045)
pos = 404045
print('Context at insert position 404045:')
print(c[pos-50:pos+500])

# Check v-overview start
vo = c.find('id="v-overview"')
print('\\nv-overview starts at:', vo)
print('\\nFirst 200 chars of v-overview:')
print(c[vo:vo+200])
PYEOF