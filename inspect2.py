import os, re
base = r'C:\Users\hello\Downloads\CryoGuard\scripts'
p2 = open(os.path.join(base, '_v3_p2.html'), encoding='utf-8').read()
marker = '<!--__VIEWS__-->'
i = p2.find(marker)
print('marker at', i, 'len p2', len(p2))
print('--- HEAD of p2 (0..300) ---')
print(p2[:300])
print('--- around marker ---')
print(p2[max(0,i-300):i+len(marker)+120])
print('--- TAIL of p2 (last 400) ---')
print(p2[-400:])

p1 = open(os.path.join(base, '_v3_p1.html'), encoding='utf-8').read()
print()
print('--- TAIL of p1 (last 300) ---')
print(p1[-300:])
