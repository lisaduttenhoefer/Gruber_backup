"""
plot_voxelwise_variance.py

Rein voxelweise Analyse aus Z_estimate.txt (57 × 43.948 Voxel).
Kein regionales Mitteln. Zeigt:
  1. Verteilung von mean(Z) pro Voxel  — sollte N(0, 1/sqrt(n)) folgen
  2. Verteilung von std(Z) pro Voxel   — sollte chi(df=n-1)/sqrt(n-1) folgen
  3. Scatter mean vs. std pro Voxel    — zeigt wo Gruppe systematisch vs. heterogen abweicht
  4. NIfTI-Karten: std_Z_mdd.nii.gz und mean_Z_mdd.nii.gz
"""

import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import stats

BASE_PATH   = r'C:\Users\gc276\Documents\TEST_mris'
ANALYSE_DIR = os.path.join(BASE_PATH, 'Analyse_2026-05-21_14-58')
RESULTS_DIR = os.path.join(ANALYSE_DIR, 'results')
PLOTS_DIR   = os.path.join(ANALYSE_DIR, 'plots')

# =============================================================================
# Laden
# =============================================================================
print("Lade Z_estimate.txt ... ", end='', flush=True)
Z = np.loadtxt(os.path.join(RESULTS_DIR, 'Z_estimate.txt'))  # (57 × 43948)
print(f"fertig. Shape: {Z.shape}")

n, p = Z.shape   # n=Patienten, p=Voxel

# =============================================================================
# Voxelweise Statistiken
# =============================================================================
mean_v = Z.mean(axis=0)   # (p,) — mittlere Abweichung pro Voxel über alle Patienten
std_v  = Z.std(axis=0)    # (p,) — Heterogenität der Abweichung pro Voxel

print(f"\n  mean(Z) pro Voxel:  mean={mean_v.mean():.3f}  std={mean_v.std():.3f}")
print(f"  std(Z)  pro Voxel:  mean={std_v.mean():.3f}  std={std_v.std():.3f}")
print(f"  Voxel mit |mean(Z)| > {2/np.sqrt(n):.3f} (2-sigma-Band): "
      f"{(np.abs(mean_v) > 2/np.sqrt(n)).sum():,} ({100*(np.abs(mean_v) > 2/np.sqrt(n)).mean():.1f}%)")
print(f"  Voxel mit std(Z) > 1.0: {(std_v > 1.0).sum():,} ({100*(std_v > 1.0).mean():.1f}%)")

# Theoretische Erwartungsverteilungen unter N(0,1) (Nullhypothese: MDD = HC)
# mean(Z) ~ N(0, 1/sqrt(n))
expected_mean_std = 1 / np.sqrt(n)
# std(Z)  ~ chi(df=n-1) / sqrt(n-1)  → approximiert als N(1, 1/sqrt(2*(n-1)))
expected_std_mean = 1.0
expected_std_std  = 1 / np.sqrt(2 * (n - 1))

x_mean = np.linspace(-1.5, 1.5, 500)
x_std  = np.linspace(0, 2.5, 500)
pdf_mean = stats.norm.pdf(x_mean, 0, expected_mean_std)
pdf_std  = stats.norm.pdf(x_std, expected_std_mean, expected_std_std)

# =============================================================================
# Plots
# =============================================================================
fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    f'Voxelweise Z-Score-Statistiken — MDD (n={n}, {p:,} Voxel)',
    fontsize=13, fontweight='bold'
)
gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.35)

band = 2 * expected_mean_std

# ── Plot 1 (oben links): Gepoolte Z-Score-Verteilung ─────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
Z_flat = Z.flatten()
Z_flat = Z_flat[np.isfinite(Z_flat)]
xr = np.linspace(-5, 5, 400)
ax1.hist(Z_flat, bins=200, density=True, color='#e74c3c', alpha=0.6,
         label=f'MDD Z-Scores ({len(Z_flat)/1e6:.1f} Mio.)')
ax1.plot(xr, stats.norm.pdf(xr), 'k--', linewidth=2, label='N(0,1)')
ax1.set_xlim(-5, 5)
ax1.set_xlabel('Z-Score')
ax1.set_ylabel('Dichte')
ax1.set_title('Z-Score-Verteilung (alle Voxel, gepooled)')
frac_ext = (np.abs(Z_flat) > 1.96).mean()
ax1.text(0.03, 0.95, f'|Z|>1.96: {frac_ext:.1%}\n(erwartet: 5.0%)',
         transform=ax1.transAxes, fontsize=9, va='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

# ── Plot 2 (oben rechts): Verteilung mean(Z) pro Voxel ───────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(mean_v, bins=150, density=True, color='#e74c3c', alpha=0.65,
         label='MDD — mean(Z) pro Voxel')
ax2.plot(x_mean, pdf_mean, 'k--', linewidth=2,
         label=f'Nullhypothese N(0, 1/√{n})')
ax2.axvline(0, color='black', linewidth=0.8, alpha=0.5)
ax2.axvspan(-band, band, alpha=0.07, color='grey', label=f'±2σ-Band (±{band:.2f})')
ax2.set_xlabel('mean(Z) pro Voxel')
ax2.set_ylabel('Dichte')
ax2.set_title('Mittlere Z-Score-Abweichung pro Voxel')
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

# ── Plot 3 (unten links): Verteilung std(Z) pro Voxel ────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
ax3.hist(std_v, bins=150, density=True, color='#3498db', alpha=0.65,
         label='MDD — std(Z) pro Voxel')
ax3.plot(x_std, pdf_std, 'k--', linewidth=2,
         label=f'Nullhypothese ≈ N(1, 1/√{2*(n-1):.0f})')
ax3.axvline(1.0, color='black', linewidth=1.5, linestyle='--', alpha=0.7)
ax3.set_xlabel('std(Z) pro Voxel')
ax3.set_ylabel('Dichte')
ax3.set_title('Z-Score-Streuung pro Voxel')
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3)

# ── Plot 4 (unten rechts): Hexbin mean vs. std ───────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
hb = ax4.hexbin(mean_v, std_v, gridsize=80, cmap='YlOrRd', mincnt=1,
                extent=[-2, 2, 0, 2.5])
plt.colorbar(hb, ax=ax4, label='Anzahl Voxel')
ax4.axhline(1.0, color='black', linewidth=1.5, linestyle='--', alpha=0.7, label='std=1')
ax4.axvline(0,   color='black', linewidth=0.8, linestyle='-',  alpha=0.5)
ax4.axvline(-band, color='grey', linewidth=0.8, linestyle=':', alpha=0.7)
ax4.axvline( band, color='grey', linewidth=0.8, linestyle=':', alpha=0.7, label=f'±2σ-Band')
ax4.set_xlabel('mean(Z) pro Voxel')
ax4.set_ylabel('std(Z) pro Voxel')
ax4.set_title('mean(Z) vs. std(Z) pro Voxel')
ax4.legend(fontsize=8)
ax4.grid(alpha=0.2)

plt.savefig(os.path.join(PLOTS_DIR, 'voxelwise_variance.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  Gespeichert: {os.path.join(PLOTS_DIR, 'voxelwise_variance.png')}")

# =============================================================================
# NIfTI-Karten
# =============================================================================
mask_img  = nib.load(os.path.join(RESULTS_DIR, 'group_mask.nii.gz'))
mask_bool = mask_img.get_fdata().astype(bool)

for name, data in [('std_Z_mdd', std_v), ('mean_Z_mdd', mean_v)]:
    vol = np.zeros(mask_bool.shape, dtype=np.float32)
    vol[mask_bool] = data
    nib.save(nib.Nifti1Image(vol, mask_img.affine, mask_img.header),
             os.path.join(RESULTS_DIR, 'Z_maps', f'{name}.nii.gz'))
    print(f"  Gespeichert: Z_maps/{name}.nii.gz")
