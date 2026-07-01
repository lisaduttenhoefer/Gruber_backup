"""
plot_centile_distributions.py

Centile-Verteilung pro Patient als Histogramm.
Unter H0 (MDD = HC) sollte jede Verteilung uniform U(0,100) sein.
Patienten mit Hypo-Last haben Überschuss im linken Rand, Hyper im rechten.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BASE_PATH   = r'C:\Users\gc276\Documents\TEST_mris'
ANALYSE_DIR = os.path.join(BASE_PATH, 'Analyse_2026-05-21_14-58')
RESULTS_DIR = os.path.join(ANALYSE_DIR, 'results')
PLOTS_DIR   = os.path.join(ANALYSE_DIR, 'plots')

# Laden
print("Lade Z_estimate.txt ... ", end='', flush=True)
Z = np.loadtxt(os.path.join(RESULTS_DIR, 'Z_estimate.txt'))
print(f"fertig. {Z.shape}")

meta = pd.read_csv(os.path.join(RESULTS_DIR, 'centile_scores.csv'))
# meta ist schon sortiert nach Hypo-Rate absteigend

centile = stats.norm.cdf(Z) * 100   # (57 × 43948)
expected_density = 1 / 100           # uniform U(0,100) → Dichte = 1/100 pro Bin bei Binbreite 1

n = len(meta)
ncols = 8
nrows = (n + ncols - 1) // ncols    # ceil

fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 2.0))
fig.suptitle(
    'Centile-Verteilung pro Patient (sortiert nach Hypo-Last)\n'
    'Gestrichelt = Erwartung unter H₀ (Uniform)',
    fontsize=13, fontweight='bold'
)
axes_flat = axes.flatten()

bins = np.arange(0, 101, 5)   # 20 Bins à 5 Perzentilpunkte
uniform_h = len(Z[0]) / 20    # erwartete Anzahl pro Bin

for i, row in meta.iterrows():
    ax = axes_flat[i]
    sid = row['subject_id']
    hypo = row['pct_hypo']
    hyper = row['pct_hyper']

    # Index in Z-Matrix (meta ist sortiert, Z nicht → match by position in original order)
    z_idx = i   # centile[i] entspricht i-tem Eintrag der Z-Matrix (gleiche Reihenfolge wie meta)
    c = centile[i]

    # Farbe nach dominantem Abweichungstyp
    if hypo > 10:
        color = '#3498db'    # stark hypo
    elif hypo > 5:
        color = '#85c1e9'    # leicht hypo
    elif hyper > 10:
        color = '#e74c3c'    # stark hyper
    elif hyper > 5:
        color = '#f1948a'    # leicht hyper
    else:
        color = '#95a5a6'    # unauffällig

    ax.hist(c, bins=bins, color=color, alpha=0.75, edgecolor='none')
    ax.axhline(uniform_h, color='black', linewidth=1.2, linestyle='--', alpha=0.7)
    ax.axvline(5,  color='#3498db', linewidth=0.8, linestyle=':', alpha=0.6)
    ax.axvline(95, color='#e74c3c', linewidth=0.8, linestyle=':', alpha=0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xticklabels(['0', '50', '100'], fontsize=5)
    ax.set_yticks([])
    ax.set_title(f'{sid}\nHypo {hypo:.1f}% | Hyper {hyper:.1f}%',
                 fontsize=5.5, pad=2)
    ax.grid(False)

# Leere Subplots ausblenden
for j in range(n, len(axes_flat)):
    axes_flat[j].set_visible(False)

# Legende
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#3498db', label='Hypo > 10%'),
    Patch(facecolor='#85c1e9', label='Hypo 5–10%'),
    Patch(facecolor='#95a5a6', label='Unauffällig'),
    Patch(facecolor='#f1948a', label='Hyper 5–10%'),
    Patch(facecolor='#e74c3c', label='Hyper > 10%'),
]
fig.legend(handles=legend_elements, loc='lower right',
           ncol=5, fontsize=8, bbox_to_anchor=(0.99, 0.01))

plt.tight_layout(rect=[0, 0.04, 1, 1])
out = os.path.join(PLOTS_DIR, 'centile_distributions.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"Gespeichert: {out}")
