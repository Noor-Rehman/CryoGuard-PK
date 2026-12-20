with open(r'C:\Users\hello\Downloads\CryoGuard\scripts\_v3_p2.html', encoding='utf-8') as f:
    p2 = f.read()

# Find the simulation section
sim_start = p2.find('Temporal Simulation')
# Find the start of the simulation div (go back to find the '<div class="pn"' before it)
sim_div_start = p2.rfind('<div class="pn"', 0, sim_start)

# Find the end of the simulation section - look for the next major section
# The simulation section ends with '</div>' followed by the middle map section
sim_end = p2.find('<!-- middle: map + right column -->', sim_start)
if sim_end < 0:
    sim_end = p2.find('section class="mid"', sim_start)

print('sim_div_start:', sim_div_start)
print('sim_start (Temporal Simulation):', sim_start)
print('sim_end:', sim_end)

if sim_div_start >= 0 and sim_end > sim_div_start:
    # Remove from sim_div_start to sim_end
    new_p2 = p2[:sim_div_start] + p2[sim_end:]
    print('Removed simulation section')
    print('Original length:', len(p2))
    print('New length:', len(new_p2))
    
    with open(r'C:\Users\hello\Downloads\CryoGuard\scripts\_v3_p2.html', 'w', encoding='utf-8') as f:
        f.write(new_p2)
    print('Template updated successfully')
else:
    print('Could not find boundaries')
    print('sim_div_start:', sim_div_start)
    print('sim_end:', sim_end)