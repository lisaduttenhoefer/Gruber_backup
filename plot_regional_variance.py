"""
plot_regional_variance.py

Erstellt regional_variance.png aus der bereits vorhandenen regional_z_scores.csv.
Zeigt std(Z) pro AAL-Region über alle MDD-Patienten.
Unter N(0,1) (gut kalibriertes Modell auf HCs) wäre std=1 erwartet.
Regionen mit std>1 haben heterogenere MDD-Abweichungen als die HC-Norm vorhersagt.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_PATH = r'C:\Users\gc276\Documents\TEST_mris'

# Neuesten Analyse-Ordner finden
all_dirs    = sorted([d for d in os.listdir(BASE_PATH) if d.startswith('Analyse_')])
latest_dir  = os.path.join(BASE_PATH, all_dirs[-1])
results_dir = os.path.join(latest_dir, 'results')
plots_dir   = os.path.join(latest_dir, 'plots')

csv_path = os.path.join(results_dir, 'regional_z_scores.csv')
print(f"Lade: {csv_path}")

df = pd.read_csv(csv_path)
region_cols = [c for c in df.columns if c not in ('subject_id', 'age')]
Z = df[region_cols].values  # (n_subjects × n_regions)

n_subjects, n_regions = Z.shape
print(f"  {n_subjects} Patienten × {n_regions} Regionen")

std_Z  = Z.std(axis=0)   # std pro Region über alle MDD-Patienten
mean_Z = Z.mean(axis=0)

sort_idx   = np.argsort(std_Z)[::-1]   # absteigend nach std
names_sort = [region_cols[i] for i in sort_idx]
std_sort   = std_Z[sort_idx]
mean_sort  = mean_Z[sort_idx]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, max(6, n_regions * 0.17)))
fig.suptitle(
    f'Regionale Z-Score-Varianz — MDD (n={n_subjects})\n'
    'std(Z) > 1 = mehr Heterogenität als HC-Norm vorhersagt',
    fontsize=12, fontweight='bold'
)

# Links: std(Z) pro Region
ax = axes[0]
colors = ['#e74c3c' if s > 1.5 else '#f39c12' if s > 1.0 else '#95a5a6'
          for s in std_sort]
bars = ax.barh(np.arange(n_regions), std_sort, color=colors, alpha=0.85)
ax.axvline(1.0, color='black',   linewidth=1.5, linestyle='--', label='std=1 (N(0,1)-Erwartung)')
ax.axvline(1.5, color='#e74c3c', linewidth=1.0, linestyle=':', alpha=0.6, label='std=1.5 (50% mehr)')
ax.set_yticks(np.arange(n_regions))
ax.set_yticklabels(names_sort, fontsize=5)
ax.set_xlabel('std(Z) über MDD-Patienten')
ax.set_title('Standardabweichung der Z-Scores\n(grau < 1.0 | orange 1–1.5 | rot > 1.5)')
ax.legend(fontsize=8)
ax.grid(axis='x', alpha=0.3)
ax.set_xlim(0, max(std_sort) * 1.05)

n_above = (std_Z > 1.0).sum()
print(f"\n  Regionen mit std(Z) > 1.0: {n_above}/{n_regions} ({100*n_above/n_regions:.0f}%)")
print(f"  Mittlere std(Z) über alle Regionen: {std_Z.mean():.3f}")
print(f"  Top-5 heterogenste Regionen:")
for i in sort_idx[:5]:
    print(f"    {region_cols[i]:<40}  std={std_Z[i]:.3f}  mean={mean_Z[i]:+.3f}")

# Rechts: mean(Z) vs std(Z) Scatter — zeigt ob Regionen mit hoher Streuung
# auch einen systematischen Shift haben oder rein heterogen sind
ax2 = axes[1]
sc = ax2.scatter(mean_Z, std_Z,
                 c=np.abs(mean_Z), cmap='RdYlGn_r',
                 s=40, alpha=0.7, vmin=0, vmax=1.5,
                 edgecolors='white', linewidths=0.3)
plt.colorbar(sc, ax=ax2, label='|mean(Z)| — systematische Abweichung')
ax2.axhline(1.0, color='black', linewidth=1.5, linestyle='--', alpha=0.7, label='std=1')
ax2.axvline(0,   color='black', linewidth=0.8, linestyle='-',  alpha=0.5)
ax2.axvline(-1.96, color='#3498db', linewidth=0.8, linestyle=':', alpha=0.5)
ax2.axvline(+1.96, color='#e74c3c', linewidth=0.8, linestyle=':', alpha=0.5)
thresh_ann = np.percentile(std_Z, 90)
for i, (mn, sd, nm) in enumerate(zip(mean_Z, std_Z, region_cols)):
    if sd > thresh_ann or abs(mn) > 0.8:
        ax2.annotate(nm, (mn, sd), fontsize=5,
                     xytext=(3, 2), textcoords='offset points')
ax2.set_xlabel('mean(Z) — mittlere Abweichung vom HC-Mittel')
ax2.set_ylabel('std(Z) — Heterogenität der MDD-Abweichung')
ax2.set_title('mean vs. std pro Region\n'
              'Oben-links = heterogen hypo | Oben-rechts = heterogen hyper\n'
              'Unten-rechts = systematisch hyper (alle Patienten ähnlich)')
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(plots_dir, 'regional_variance.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  Gespeichert: {out}")
