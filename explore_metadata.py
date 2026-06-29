"""
explore_metadata.py

Übersicht über die Stichprobe: wer ist in der CSV, wer hat Ordner,
wer wird tatsächlich ins Modell eingehen — plus Alter- und Geschlechtsverteilung.

Sex-Kodierung in der CSV: 1 = männlich, 2 = weiblich
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# =============================================================================
# KONFIGURATION
# =============================================================================

BASE_PATH    = r'C:\Users\gc276\Documents\TEST_mris'
HC_PATH      = os.path.join(BASE_PATH, 'Patients_HC')
MDD_PATH     = os.path.join(BASE_PATH, 'Patients_MDD')
METADATA_CSV = os.path.join(BASE_PATH, 'subjects_metadata_all.csv')

SEX_LABELS = {1: 'männlich', 2: 'weiblich'}

# =============================================================================
# DATEN LADEN UND INTERSECTION
# =============================================================================

meta = pd.read_csv(METADATA_CSV, sep=';')

hc_folders  = set(os.listdir(HC_PATH))
mdd_folders = set(os.listdir(MDD_PATH))

hc_all  = meta[meta['group'] == 'HC'].copy()
mdd_all = meta[meta['group'] == 'MDD'].copy()

hc  = hc_all[hc_all['subject_id'].isin(hc_folders)].reset_index(drop=True)
mdd = mdd_all[mdd_all['subject_id'].isin(mdd_folders)].reset_index(drop=True)

# =============================================================================
# KONSOLENBERICHT
# =============================================================================

print("=" * 55)
print("  STICHPROBEN-ÜBERSICHT")
print("=" * 55)

print(f"\n{'Gruppe':<10} {'in CSV':>8} {'mit Ordner':>12} {'final':>8}")
print("-" * 40)
print(f"{'HC':<10} {len(hc_all):>8} {len(hc_folders):>12} {len(hc):>8}")
print(f"{'MDD':<10} {len(mdd_all):>8} {len(mdd_folders):>12} {len(mdd):>8}")

print(f"\n--- HC fehlend ---")
no_folder = sorted(set(hc_all['subject_id']) - hc_folders)
no_meta   = sorted(hc_folders - set(hc_all['subject_id']))
print(f"  CSV aber kein Ordner ({len(no_folder)}): {no_folder[:10]}{'...' if len(no_folder)>10 else ''}")
print(f"  Ordner aber kein CSV ({len(no_meta)}):   {no_meta[:10]}{'...' if len(no_meta)>10 else ''}")

print(f"\n--- MDD fehlend ---")
no_folder = sorted(set(mdd_all['subject_id']) - mdd_folders)
no_meta   = sorted(mdd_folders - set(mdd_all['subject_id']))
print(f"  CSV aber kein Ordner ({len(no_folder)}): {no_folder[:10]}{'...' if len(no_folder)>10 else ''}")
print(f"  Ordner aber kein CSV ({len(no_meta)}):   {no_meta[:10]}{'...' if len(no_meta)>10 else ''}")

print(f"\n--- Alter (finale Stichprobe) ---")
for grp, df in [('HC', hc), ('MDD', mdd)]:
    print(f"  {grp}: mean={df['age'].mean():.1f}  std={df['age'].std():.1f}  "
          f"range={df['age'].min()}–{df['age'].max()}")

print(f"\n--- Geschlecht (finale Stichprobe) ---")
for grp, df in [('HC', hc), ('MDD', mdd)]:
    counts = df['sex'].value_counts().sort_index()
    parts  = [f"{SEX_LABELS.get(s, s)}: {n}" for s, n in counts.items()]
    print(f"  {grp}: {', '.join(parts)}")

print("\n⚠️  Alterswarnung:" if mdd['age'].max() > hc['age'].max() else "")
if mdd['age'].max() > hc['age'].max():
    print(f"  HC-Altersrange ({hc['age'].min()}–{hc['age'].max()}) deckt nicht den")
    print(f"  MDD-Altersrange ({mdd['age'].min()}–{mdd['age'].max()}) ab.")
    print(f"  Das normative Modell muss für ältere MDD-Patienten extrapolieren!")

# =============================================================================
# PLOTS
# =============================================================================

fig = plt.figure(figsize=(15, 10))
fig.suptitle('Stichproben-Übersicht', fontsize=14, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

colors = {'HC': '#2ecc71', 'MDD': '#e74c3c'}

# --- Plot 1: Stichprobengrößen ---
ax1 = fig.add_subplot(gs[0, 0])
categories = ['in CSV', 'mit Ordner', 'final']
hc_vals  = [len(hc_all),  len(hc_folders),  len(hc)]
mdd_vals = [len(mdd_all), len(mdd_folders), len(mdd)]
x = np.arange(len(categories))
w = 0.35
ax1.bar(x - w/2, hc_vals,  w, label='HC',  color=colors['HC'],  alpha=0.85)
ax1.bar(x + w/2, mdd_vals, w, label='MDD', color=colors['MDD'], alpha=0.85)
for xi, (h, m) in zip(x, zip(hc_vals, mdd_vals)):
    ax1.text(xi - w/2, h + 1, str(h), ha='center', va='bottom', fontsize=9)
    ax1.text(xi + w/2, m + 1, str(m), ha='center', va='bottom', fontsize=9)
ax1.set_xticks(x)
ax1.set_xticklabels(categories)
ax1.set_ylabel('Anzahl Probanden')
ax1.set_title('Stichprobengrößen')
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# --- Plot 2: Altersverteilung Histogram ---
ax2 = fig.add_subplot(gs[0, 1])
bins = range(int(min(hc['age'].min(), mdd['age'].min())),
             int(max(hc['age'].max(), mdd['age'].max())) + 3)
ax2.hist(hc['age'],  bins=bins, alpha=0.7, color=colors['HC'],  label='HC',  edgecolor='white')
ax2.hist(mdd['age'], bins=bins, alpha=0.7, color=colors['MDD'], label='MDD', edgecolor='white')
ax2.axvline(hc['age'].max(),  color=colors['HC'],  linestyle='--', linewidth=1.5,
            label=f'HC max ({hc["age"].max()})')
ax2.set_xlabel('Alter (Jahre)')
ax2.set_ylabel('Anzahl Probanden')
ax2.set_title('Altersverteilung')
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

# --- Plot 3: Alters-Boxplot ---
ax3 = fig.add_subplot(gs[0, 2])
bp = ax3.boxplot([hc['age'], mdd['age']], labels=['HC', 'MDD'], patch_artist=True,
                 medianprops=dict(color='black', linewidth=2))
for patch, color in zip(bp['boxes'], [colors['HC'], colors['MDD']]):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
ax3.set_ylabel('Alter (Jahre)')
ax3.set_title('Alters-Boxplot')
ax3.grid(axis='y', alpha=0.3)

# --- Plot 4: Geschlecht HC ---
ax4 = fig.add_subplot(gs[1, 0])
hc_sex = hc['sex'].value_counts().sort_index()
ax4.bar([SEX_LABELS.get(s, s) for s in hc_sex.index], hc_sex.values,
        color=colors['HC'], alpha=0.85, edgecolor='white')
for i, v in enumerate(hc_sex.values):
    ax4.text(i, v + 0.5, str(v), ha='center', va='bottom', fontsize=10)
ax4.set_title('Geschlecht — HC')
ax4.set_ylabel('Anzahl')
ax4.grid(axis='y', alpha=0.3)

# --- Plot 5: Geschlecht MDD ---
ax5 = fig.add_subplot(gs[1, 1])
mdd_sex = mdd['sex'].value_counts().sort_index()
ax5.bar([SEX_LABELS.get(s, s) for s in mdd_sex.index], mdd_sex.values,
        color=colors['MDD'], alpha=0.85, edgecolor='white')
for i, v in enumerate(mdd_sex.values):
    ax5.text(i, v + 0.2, str(v), ha='center', va='bottom', fontsize=10)
ax5.set_title('Geschlecht — MDD')
ax5.set_ylabel('Anzahl')
ax5.grid(axis='y', alpha=0.3)

# --- Plot 6: Alter vs Geschlecht Scatterplot ---
ax6 = fig.add_subplot(gs[1, 2])
for grp, df in [('HC', hc), ('MDD', mdd)]:
    jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(df))
    ax6.scatter(df['sex'] + jitter, df['age'], alpha=0.6, s=30,
                color=colors[grp], label=grp)
ax6.set_xticks([1, 2])
ax6.set_xticklabels(['männlich (1)', 'weiblich (2)'])
ax6.set_ylabel('Alter (Jahre)')
ax6.set_title('Alter nach Geschlecht')
ax6.legend()
ax6.grid(alpha=0.3)

plt.savefig(os.path.join(BASE_PATH, 'metadata_overview.png'), dpi=150, bbox_inches='tight')
print(f"\nPlot gespeichert: metadata_overview.png")
plt.show()
