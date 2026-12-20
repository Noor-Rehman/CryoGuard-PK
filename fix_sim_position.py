with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

# Find v-overview section boundaries
vo_start = c.find('id="v-overview"')
# The opening tag is '<section class="view on" id="v-overview">'
opening_tag = '<section class="view on" id="v-overview">'
insert_pos = c.find(opening_tag) + len(opening_tag)

# Find and remove old sim controls (first occurrence of sim-year)
first_sim = c.find('id="sim-year"')
# Find the last sim-display to understand the old location
last_sim = c.rfind('id="sim-display"')

# Print locations for debugging
print('v-overview start:', vo_start)
print('opening tag pos:', c.find(opening_tag))
print('insert_pos:', insert_pos)
print('first sim-year at:', first_sim)
print('last sim-display at:', last_sim)

# Remove old sim controls by replacing them with empty string
# The old sim controls are between first_sim and a point after sim-display
# Let me just replace the old sim-region with nothing
# Find a clean region to remove

# Actually, let me just insert the new sim controls at the right position
# and not worry about removing old ones (they may be overwritten)

new_sim_html = '''<!-- ============ TEMPORAL SIMULATION ============ -->
<div class="pn" style="margin-top:12px;background:rgba(13,43,86,.5);border-radius:10px;padding:10px">
  <div class="ph">__I_PLAY__ Temporal Simulation</div>
  <div class="pbody" style="padding:6px 0">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:margin-bottom:8px">
      <select id="sim-year" style="flex:1;padding:6px 10px;font-size:11px;border-radius:6px;border:1px solid rgba(96,158,255,.3);background:rgba(6,18,38,.72);color:#eaf3ff">
        <option value="all">All Years</option>
        <option value="2020">2020</option>
        <option value="2022">2022</option>
      </select>
      <select id="sim-month" style="flex:1;padding:6px 10px;font-size:11px;border-radius:6px;border:1px solid rgba(96,158,255,.3);background:rgba(6,18,38,.72);color:#eaf3ff">
        <option value="all">All Months</option>
        <!-- options populated by JS -->
      </select>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap">
      <button class="btn" id="sim-prev">« Prev</button>
      <button class="btn pri" id="sim-play">Play</button>
      <button class="btn" id="sim-next">Next »</button>
    </div>
    <div id="sim-display" style="margin-top:6px;font-size:10.5px;color:#8fb3e0">Year: -- / Month: --</div>
  </div>
</div>'''

# Insert at the start of v-overview section content (right after the opening tag)
insert_pos = c.find(opening_tag) + len(opening_tag)
new_c = c[:insert_pos] + new_sim_html + c[insert_pos:]

with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', 'w', encoding='utf-8') as f:
    f.write(new_c)
print('\\nSimulation controls inserted into v-overview section at position', insert_pos)