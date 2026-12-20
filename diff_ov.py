import os, difflib
base = r'C:\Users\hello\Downloads\CryoGuard\scripts'
p1 = open(os.path.join(base, '_v3_p1.html'), encoding='utf-8').read()
p2 = open(os.path.join(base, '_v3_p2.html'), encoding='utf-8').read()
marker = '<!--__VIEWS__-->'
ov1 = p1[p1.find('id="v-overview"'):p1.find(marker)]
ov2 = p2[p2.find('id="v-overview"'):p2.find(marker)]
print('ov1 len', len(ov1), 'ov2 len', len(ov2))
if ov1 == ov2:
    print('IDENTICAL')
else:
    d = list(difflib.unified_diff(ov1.splitlines(), ov2.splitlines(), lineterm='', n=1))
    print('diff lines:', len(d))
    for l in d[:80]:
        print(l)
