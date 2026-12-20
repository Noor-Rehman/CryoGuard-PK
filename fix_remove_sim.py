with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', encoding='utf-8') as f:
    c = f.read()

sim_pos = 2007016  # simulation starts here
mid_pos = 3144204  # v-map starts here - simulation ends before this

# Remove the simulation section (from sim_pos to mid_pos)
new_c = c[:sim_pos] + c[mid_pos:]

print('Removed simulation section')
print('Original length:', len(c))
print('New length:', len(new_c))

# Write the fixed file
with open(r'C:\Users\hello\Downloads\CryoGuard\outputs\dashboard\index.html', 'w', encoding='utf-8') as f:
    f.write(new_c)
print('File updated successfully')