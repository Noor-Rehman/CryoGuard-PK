with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Find all occurrences of sim-year and show context
import re
for match in re.finditer('sim-year', c):
    start = max(0, match.start() - 150)
    end = min(len(c), match.end() + 150)
    print('--- Occurrence at', match.start(), '---')
    print(c[start:end])
    print()