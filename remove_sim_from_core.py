with open(r'C:\Users\hello\Downloads\CryoGuard\scripts\_v3_core.js', encoding='utf-8') as f:
    core = f.read()

# Find and remove the initTemporalSimulation call from BOOT()
boot_start = core.find('function BOOT()')
boot_end = core.find('}', core.find('}', boot_start)) + 1
boot_func = core[boot_start:boot_end]

# Remove the initTemporalSimulation() call line
new_boot = boot_func.replace('  initTemporalSimulation();\n', '')
core = core.replace(boot_func, new_boot)

# Find and remove the initTemporalSimulation function
func_start = core.find('/* ---------------- Temporal Simulation ---------------- */')
if func_start >= 0:
    # Find the end of the function (matching closing brace)
    brace_count = 0
    in_func = False
    i = func_start
    while i < len(core):
        if core[i] == '{':
            in_func = True
            brace_count += 1
        elif core[i] == '}':
            brace_count -= 1
            if in_func and brace_count == 0:
                # Found the end
                func_end = i + 1
                break
        i += 1
    if func_end > func_start:
        core = core[:func_start] + core[func_end:]
        print('Removed initTemporalSimulation function')
    else:
        print('Could not find function end')
else:
    print('Function not found')

# Write updated core.js
with open(r'C:\Users\hello\Downloads\CryoGuard\scripts\_v3_core.js', 'w', encoding='utf-8') as f:
    f.write(core)
print('core.js updated successfully')

# Verify
print('initTemporalSimulation in core.js:', 'initTemporalSimulation' in core)