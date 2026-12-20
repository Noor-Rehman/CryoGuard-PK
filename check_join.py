c = open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8').read()
print('suffix (2020->2022) present:', '(2020\u21922022)' in c)
print('old 3-space join present:', '   \u00b7   ' in c)
i = c.find('parts.join(')
while i != -1:
    print('join call:', repr(c[i:i+30]))
    i = c.find('parts.join(', i + 1)
