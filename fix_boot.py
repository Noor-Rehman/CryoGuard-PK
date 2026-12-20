import io
p = r'C:\Users\hello\Downloads\CryoGuard\scripts\_v3_core.js'
src = open(p, encoding='utf-8').read()

marker = "  var h = (location.hash || '').replace('#', '');"
i = src.find(marker)
assert i > 0, 'BOOT hash line not found'
head = src[:i]

tail = """  var h2 = (location.hash || '').replace('#', '');
  if (h2 && $('#v-' + h2)) go(h2);
  var hint = $('.hint');
  if (hint) setTimeout(function () { hint.style.opacity = '0'; }, 7000);

  /* temporal simulation (monitoring map) */
  initMapSim();
}
"""
new = head + tail
open(p, 'w', encoding='utf-8').write(new)
print('core.js: %d -> %d bytes' % (len(src), len(new)))
print('leftover sim refs:', sum(new.count(t) for t in ['simDisplay', 'simPlay', 'lakes.forEach', 'simState']))
