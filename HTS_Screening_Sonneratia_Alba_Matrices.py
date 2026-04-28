import numpy as np
import pandas as pd
import os
from opencosmorspy.cosmors import COSMORS
from opencosmorspy.parameterization import Parameterization

print("="*70)
print("COFFENOVA DEEP-TECH: MEGA HTS GENERATOR")
print("="*70)


def normalize_mole_fraction(x):
    """Normalize composition with high precision for strict COSMO-RS checks."""
    x = np.asarray(x, dtype=np.longdouble)
    total = x.sum(dtype=np.longdouble)
    if total <= 0:
        raise ValueError("Total composition must be positive")

    x = x / total

    # Close residual roundoff on one component to enforce sum(x) == 1 numerically.
    max_idx = int(np.argmax(x))
    x[max_idx] += np.longdouble(1.0) - x.sum(dtype=np.longdouble)

    # Remove tiny negative artifacts and close again.
    x[x < 0] = 0
    max_idx = int(np.argmax(x))
    x[max_idx] += np.longdouble(1.0) - x.sum(dtype=np.longdouble)

    return x

# =====================================================================
# 1. MOLECULAR DATABASE CONFIGURATION
# =====================================================================

# Conventional Solvents (Baseline Control)
conventional_solvents = ['hexane', 'water', 'methanol', 'ethanol', 'chloroform']

# Smart HBA Dictionary (Automatically Detect Neutral vs Ionic)
hba_catalog = {
    'Betaine':           {'type': 'neutral', 'file': ['betaine_spe.solute.orcacosmo']},
    'Betaine_Chloride':  {'type': 'ionic',  'file': ['betaine_cation_spe.solute.orcacosmo', 'betaine_anion_spe.solute.orcacosmo']},
    'Choline_Chloride':  {'type': 'ionic',  'file': ['choline_cation_spe.solute.orcacosmo', 'choline_anion_spe.solute.orcacosmo']},
    'L-proline':         {'type': 'neutral', 'file': ['proline_spe.solute.orcacosmo']},
    'Menthol':           {'type': 'neutral', 'file': ['menthol_spe.solute.orcacosmo']},
    'N4444Br':           {'type': 'ionic',  'file': ['n4444_cation_spe.solute.orcacosmo', 'n4444_anion_spe.solute.orcacosmo']},
    'Sodium_Propionate': {'type': 'ionic',  'file': ['propionate_cation_spe.solute.orcacosmo', 'propionate_anion_spe.solute.orcacosmo']},
    'Thymol':            {'type': 'neutral', 'file': ['thymol_spe.solute.orcacosmo']}
}

# HBD List (Neutral)
hbd_list = [
    'urea', 'glycerol', 'ethylene_glycol',
    '12_butanediol', '13_butanediol', '14_butanediol', '16_hexanediol', '23_butanediol', 
    'malic_acid', 'malonic_acid', 'citric_acid', 'levulinic_acid', 'lactic_acid', 'oxalic_acid',
    'fructose', 'glucose', 'sucrose', 'sorbitol',
    'lauric_acid', 'dodecanol', 'octanoic_acid'
]

# 12 Target Solutes and Impurities
target_solutes = [
    'b_sitosterol', 'cellobiose', 'gallic_acid', 'glucose', 
    'lignin', 'lupeol', 'oxalic_acid', 'palmitic_acid', 
    'phytol', 'quercetin', 'squalene', 'sucrose'
]

# Matrix Variants (Ratios and Temperatures)
molar_ratios = [(1, 5), (1, 4), (1, 3), (1, 2), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1)]
temperature_celsius = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
temperature_kelvin = [temperature + 273.15 for temperature in temperature_celsius]

# =====================================================================
# 2. SYSTEM AND CSV INITIALIZATION
# =====================================================================
output_filename = "Coffenova_HTS_Master_Dataset.csv"
csv_columns = ['HBA', 'HBD', 'HBA_Ratio', 'HBD_Ratio', 'Temperature_C'] + [f'ln_gamma_{solute}' for solute in target_solutes]

if not os.path.isfile(output_filename):
    pd.DataFrame(columns=csv_columns).to_csv(output_filename, index=False)

try:
    par = Parameterization('default_orca')
except Exception as error:
    print(f"[FATAL ERROR] Failed to load ORCA parameterization: {error}")
    exit()

# =====================================================================
# RESUME DETECTION SYSTEM (ANTI-DUPLICATION)
# =====================================================================
completed_combinations = []
if os.path.isfile(output_filename):
    try:
        existing_df = pd.read_csv(output_filename)
        if not existing_df.empty and 'HBA' in existing_df.columns:
            # Collect HBA_HBD pairs that were already calculated successfully
            unique_pairs = existing_df[['HBA', 'HBD']].drop_duplicates().values.tolist()
            completed_combinations = [f"{row[0]}_{row[1]}" for row in unique_pairs]
            print(f"\n[+] RESUME SYSTEM ACTIVE: Found {len(completed_combinations)} combinations already saved in CSV.")
    except Exception as error:
        print("CSV is still empty or could not be read, continuing from the beginning.")

# =====================================================================
# 3. CONTROL BLOCK: CONVENTIONAL SOLVENTS
# =====================================================================
print("\n" + "-"*70)
print("⏳ PHASE 1: CALCULATING THE CONVENTIONAL SOLVENT BASELINE ⏳")
print("-"*70)

for solvent in conventional_solvents:
    print(f"[*] Processing single solvent: {solvent}...")
    system = COSMORS(par=par)
    
    try:
        # Dimension 13: [1 solvent + 12 solutes]
        system.add_molecule([f"{solvent}_spe.solute.orcacosmo"]) 
        for solute in target_solutes:
            system.add_molecule([f"{solute}_spe.solute.orcacosmo"])   
    except Exception as error:
        print(f"  [SKIP] Incomplete .orcacosmo files for {solvent}. Details: {error}")
        continue

    temporary_data = []
    
    for temperature_idx, temperature_K in enumerate(temperature_kelvin):
        temperature_C = temperature_celsius[temperature_idx]
        
        x_total = np.zeros(13)
        x_total[0] = 1.0 # 100% pure solvent
        for i in range(1, 13): x_total[i] = 1e-6 # Infinite Dilution

        x_total = normalize_mole_fraction(x_total)
        
        system.clear_jobs()
        system.add_job(x_total, temperature_K, refst='pure_component')
        
        try:
            result = system.calculate()
            record = {'HBA': solvent, 'HBD': 'None', 'HBA_Ratio': 1.0, 'HBD_Ratio': 0.0, 'Temperature_C': temperature_C}
            for solute_idx, solute_name in enumerate(target_solutes):
                record[f'ln_gamma_{solute_name}'] = result['tot']['lng'][0, solute_idx + 1]
            temporary_data.append(record)
        except Exception as error:
            print(f"  [ERROR] Failed to calculate {solvent} at {temperature_C}C: {error}")

    if temporary_data:
        pd.DataFrame(temporary_data).to_csv(output_filename, mode='a', header=False, index=False)
        print(f"  [+] Data for {solvent} saved to CSV.")

# =====================================================================
# 4. MAIN BLOCK: MEGA DES SCREENING + CAPACITY + SELECTIVITY
# =====================================================================
print("\n" + "-"*70)
print("⏳ PHASE 2: HIGH-THROUGHPUT DES SCREENING (ADVANCED METRICS) ⏳")
print("-"*70)

main_target = 'quercetin' # Selectivity target

total_combinations = len(hba_catalog) * len(hbd_list)
counter = 1

for hba_name, hba_props in hba_catalog.items():
    for hbd_name in hbd_list:
        if f"{hba_name}_{hbd_name}" in completed_combinations:
            print(f"\n[{counter}/{total_combinations}] [SKIP] {hba_name} + {hbd_name} already saved in CSV. Skipping...")
            counter += 1
            continue
        print(f"\n[{counter}/{total_combinations}] Setting up DES system: {hba_name} + {hbd_name}")
        
        system = COSMORS(par=par)
        hba_type = hba_props['type']
        hba_files = hba_props['file']
        
        try:
            if hba_type == 'ionic':
                system.add_molecule([hba_files[0]])
                system.add_molecule([hba_files[1]])
                system.add_molecule([f"{hbd_name}_spe.solute.orcacosmo"])
                matrix_dimension = 15
                solute_offset = 3
            else:
                system.add_molecule([hba_files[0]])
                system.add_molecule([f"{hbd_name}_spe.solute.orcacosmo"])
                matrix_dimension = 14
                solute_offset = 2
                
            for solute in target_solutes:
                system.add_molecule([f"{solute}_spe.solute.orcacosmo"])
                
        except Exception as error:
            print(f"  [SKIP] Incomplete molecules for {hba_name}-{hbd_name}. Details: {error}")
            counter += 1
            continue

        temporary_data = []

        for ratio in molar_ratios:
            mol_hba, mol_hbd = ratio
            
            for temperature_idx, temperature_K in enumerate(temperature_kelvin):
                temperature_C = temperature_celsius[temperature_idx]
                
                x_total = np.zeros(matrix_dimension)
                
                if hba_type == 'ionic':
                    x_total[0] = mol_hba 
                    x_total[1] = mol_hba 
                    x_total[2] = mol_hbd 
                else:
                    x_total[0] = mol_hba 
                    x_total[1] = mol_hbd 
                
                for i in range(solute_offset, matrix_dimension):
                    x_total[i] = 1e-6

                x_total = normalize_mole_fraction(x_total)
                
                system.clear_jobs()
                system.add_job(x_total, temperature_K, refst='pure_component')
                
                try:
                    result = system.calculate()
                    
                    record = {
                        'HBA': hba_name,
                        'HBD': hbd_name,
                        'HBA_Ratio': mol_hba,
                        'HBD_Ratio': mol_hbd,
                        'Temperature_C': temperature_C
                    }
                    
                    # 1. Extract ln_gamma values and store them in a temporary dictionary
                    lng_values = {}
                    for solute_idx, solute_name in enumerate(target_solutes):
                        value_lng = result['tot']['lng'][0, solute_idx + solute_offset]
                        record[f'ln_gamma_{solute_name}'] = value_lng
                        lng_values[solute_name] = value_lng
                        
                        # 2. Calculate relative capacity (C_inf) = exp(-ln_gamma)
                        # Use a safeguard to avoid overflow in NumPy
                        try:
                            record[f'C_inf_{solute_name}'] = np.exp(-value_lng)
                        except OverflowError:
                            record[f'C_inf_{solute_name}'] = np.inf
                            
                    # 3. Calculate absolute selectivity (S_inf) relative to the main target
                    if main_target in lng_values:
                        lng_target = lng_values[main_target]
                        for solute_name, value_lng in lng_values.items():
                            if solute_name != main_target:
                                # S = exp(ln_gamma_impurity - ln_gamma_target)
                                try:
                                    record[f'S_inf_{solute_name}_vs_{main_target}'] = np.exp(value_lng - lng_target)
                                except OverflowError:
                                    record[f'S_inf_{solute_name}_vs_{main_target}'] = np.inf
                                    
                    temporary_data.append(record)
                    
                except Exception as error:
                    print(f"  [ERROR] Calculation for {mol_hba}:{mol_hbd} at {temperature_C}C failed: {error}")

        if temporary_data:
            pd.DataFrame(temporary_data).to_csv(output_filename, mode='a', header=False, index=False)
            print(f"  [+] Successfully executed and saved {len(temporary_data)} data points (including C_inf and S_inf).")
            
        counter += 1

print("\n" + "="*70)
print("🎉 THE MEGA SCRIPT COMPLETED! DATASET READY TO HARVEST! 🎉")
print("="*70)
