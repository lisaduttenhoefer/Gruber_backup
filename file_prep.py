import os
import glob
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.masking import intersect_masks, apply_mask

# --- 1. KONFIGURATION ---
# Base path zeigt auf den Hauptordner in deinem VS Code Explorer
base_path = r'C:\Users\gc276\Documents\TEST_mris\Patients' 
output_dir = os.path.join(base_path, '..', 'Normative_Project_Output')

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# --- 2. DATEIEN DYNAMISCH SUCHEN ---
# Sucht con_0001.nii in jedem Unterordner von Patients (Pat2, Pat3, etc.)
con_pattern = os.path.join(base_path, 'Pat*', 'Canonical', 'con_0001.nii')
all_con_files = sorted(glob.glob(con_pattern))

mask_pattern = os.path.join(base_path, 'Pat*', 'Canonical', 'mask.nii')
all_mask_files = sorted(glob.glob(mask_pattern))

# IDs aus den Ordnernamen extrahieren (z.B. 'Pat2')
patient_ids = [os.path.basename(os.path.dirname(os.path.dirname(p))) for p in all_con_files]

print(f"Verarbeite Patienten: {patient_ids}")

# --- 3. GRUPPENMASKE ERSTELLEN ---
# Schnittmenge aller Patientenmasken für konsistente Voxel-Analyse
print("Erstelle gemeinsame Gruppenmaske...")
group_mask = intersect_masks(all_mask_files, threshold=1)
group_mask_path = os.path.join(output_dir, 'group_mask.nii.gz')
group_mask.to_filename(group_mask_path)

# --- 4. VOXEL-EXTRAKTION & GLOBAL MEAN ---
print("Extrahiere Voxel-Werte...")
# Matrix-Größe: [Anzahl Patienten x Anzahl Voxel]
voxel_matrix = apply_mask(all_con_files, group_mask_path)

# Global Mean pro Patient berechnen (wichtig laut Frangou et al.)
global_means = np.mean(voxel_matrix, axis=1)

# --- 5. DATEN ZUSAMMENFÜHREN & SPEICHERN ---
print("Speichere kombinierte CSV-Datei...")

# Erstelle ein DataFrame mit ID und Global Mean
df_meta = pd.DataFrame({
    'subject_id': patient_ids,
    'global_mean': global_means
})

# Voxel-Daten hinzufügen (Voxel_0, Voxel_1, ...)
df_voxel = pd.DataFrame(voxel_matrix).add_prefix('voxel_')
df_combined = pd.concat([df_meta, df_voxel], axis=1)

# Als CSV speichern (gut für Excel/Clustering)
df_combined.to_csv(os.path.join(output_dir, 'all_patients_voxel_data.csv'), index=False)

# Als TXT speichern (Format für PCNtoolkit-Input)
np.savetxt(os.path.join(output_dir, 'resp_matrix.txt'), voxel_matrix, delimiter='\t')

print(f"\nErfolg! Daten für {len(patient_ids)} Patienten wurden in 'all_patients_voxel_data.csv' vereint.")