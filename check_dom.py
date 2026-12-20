import re
c = open(r'C:\Users\hello\AppData\Local\Temp\opencode\dom_dump.html', encoding='utf-8', errors='replace').read()
m = re.search(r'id="sim-read"[^>]*>([^<]*)<', c)
print('sim-read:', repr(m.group(1)) if m else 'NOT FOUND')
print('suffix present in DOM:', '(2020\u21922022)' in c)
print('lakemarks count:', c.count('class="lm '))
print('initMapSim present:', 'initMapSim' in c)
m2 = re.search(r'id="cnt-1"[^>]*>([^<]*)<', c)
print('cnt-1:', m2.group(1) if m2 else '?')
