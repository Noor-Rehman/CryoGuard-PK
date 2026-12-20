with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

opening_tag = '<section class="view on" id="v-overview">'
insert_pos = c.find(opening_tag) + len(opening_tag)

# Find the simulation marker
sim_marker = 'Temporal Simulation'
sim_pos = c.find(sim_marker)

# Find the mid section
mid_marker = 'section class="mid"'
mid_pos = c.find(mid_marker)

# Remove the simulation section (from sim_pos to just before mid_pos, or to a suitable ending point)
# The simulation HTML starts with 'Temporal Simulation' and ends before the map section

# Let me find a good cutoff - look for the 'middle: map + right column' text or the start of the map section
# Actually, let me just remove from sim_pos to mid_pos
if sim_pos >= 0 and mid_pos > sim_pos:
    # Remove from sim_pos to mid_pos
    new_c = c[:sim_pos] + c[mid_pos:]
    print('Removed simulation section from', sim_pos, 'to', mid_pos)
    print('New length:', len(new_c))
    
    # Write the fixed file
    with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', 'w', encoding='utf-8') as f:
        f.write(new_c)
    print('File updated successfully')
else:
    print('Could not find simulation or mid section')
    print('sim_pos:', sim_pos)
    print('mid_pos:', mid_pos)