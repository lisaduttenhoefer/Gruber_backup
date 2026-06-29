"""
evaluate_normative.py

PCNtoolkit-style Auswertung jenseits von Clustering:
  1. Centile-Scores     — wo liegt jeder Patient in der normativen Verteilung
  2. Normative Chart    — Abweichungslast vs. Alter mit HC-Altersgrenze
  3. Jaccard-Heatmap    — räumliche Musterkonsistenz zwischen Patienten
  4. Regionale Profile  — mittlere Z-Scores pro Hirnregion (AAL-Atlas, MNI-Raum)
"""

import os
import re
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.stats import norm
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from sklearn.metrics import pairwise_distances
from sklearn.decomposition import PCA
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt

# =============================================================================
# KONFIGURATION
# =============================================================================

BASE_PATH        = r'C:\Users\gc276\Documents\TEST_mris'
METADATA_CSV     = os.path.join(BASE_PATH, 'subjects_metadata_all.csv')
MDD_PATH         = os.path.join(BASE_PATH, 'Patients_MDD')
HC_PATH          = os.path.join(BASE_PATH, 'Patients_HC')
DEVIATION_THRESH = 1.96

def _norm_id(sid):
    return re.sub(r'(?<=[_-])0+(\d)', r'\1', str(sid))

# =============================================================================
# 1. Daten laden
# =============================================================================

all_dirs    = sorted([d for d in os.listdir(BASE_PATH) if d.startswith('Analyse_')])
latest_dir  = os.path.join(BASE_PATH, all_dirs[-1])
results_dir = os.path.join(latest_dir, 'results')
plots_dir   = os.path.join(latest_dir, 'plots')

print(f"Lade aus: {all_dirs[-1]}")

Z_full = np.loadtxt(os.path.join(results_dir, 'Z_estimate.txt'))
if Z_full.ndim == 1:
    Z_full = Z_full.reshape(1, -1)
n_subjects, n_voxels = Z_full.shape
print(f"  Z-Matrix: {n_subjects} Patienten × {n_voxels:,} Voxel")

nan_voxels = np.isnan(Z_full).any(axis=0).sum()
if nan_voxels > 0:
    Z_full = np.nan_to_num(Z_full, nan=0.0)

# Metadaten
meta        = pd.read_csv(METADATA_CSV, sep=';')
mdd_all     = meta[meta['group'] == 'MDD'].copy()
mdd_norm    = {_norm_id(f): f for f in os.listdir(MDD_PATH)}
mdd_all['_folder'] = mdd_all['subject_id'].map(lambda s: mdd_norm.get(_norm_id(s)))
mdd_meta    = mdd_all[mdd_all['_folder'].notna()].reset_index(drop=True)

hc_all      = meta[meta['group'] == 'HC'].copy()
hc_norm     = {_norm_id(f): f for f in os.listdir(HC_PATH)}
hc_all['_folder'] = hc_all['subject_id'].map(lambda s: hc_norm.get(_norm_id(s)))
hc_meta     = hc_all[hc_all['_folder'].notna()].reset_index(drop=True)
hc_age_min  = int(hc_meta['age'].min())
hc_age_max  = int(hc_meta['age'].max())

assert len(mdd_meta) == n_subjects

# Group Mask
mask_img       = nib.load(os.path.join(results_dir, 'group_mask.nii.gz'))
mask_data_bool = mask_img.get_fdata().astype(bool)

ages = mdd_meta['age'].values
sids = mdd_meta['subject_id'].values

# =============================================================================
# 2. Centile-Scores
# =============================================================================
# Centile = Perzentile in der HC-Normalverteilung, abgeleitet aus den Z-Scores.
# Da Z-Scores unter dem Normativmodell N(0,1) folgen sollen, gilt:
#   centile = Phi(Z) * 100   wobei Phi die Standard-Normal-CDF ist.
#
# Interpretation:
#   centile < 5  → Hypo-Abweichung (Patient ist unter dem 5. Perzentil der HCs)
#   centile > 95 → Hyper-Abweichung (Patient ist über dem 95. Perzentil der HCs)
#   5–95         → im Normalbereich

print("\n--- Centile-Scores ---")

centile   = norm.cdf(Z_full) * 100          # [n_subjects × n_voxels]
pct_hypo  = (centile <  5).mean(axis=1) * 100
pct_hyper = (centile > 95).mean(axis=1) * 100
pct_norm  = 100 - pct_hypo - pct_hyper

centile_df = mdd_meta[['subject_id', 'age', 'sex']].copy()
centile_df['centile_median'] = np.median(centile, axis=1).round(1)
centile_df['pct_hypo']       = pct_hypo.round(1)
centile_df['pct_hyper']      = pct_hyper.round(1)
centile_df['pct_normal']     = pct_norm.round(1)
centile_df.sort_values('pct_hypo', ascending=False, inplace=True)
centile_df.to_csv(os.path.join(results_dir, 'centile_scores.csv'), index=False)

print(f"  Median Centile gesamt: {np.median(centile):.1f}  (kalibriert → 50.0)")
print(f"  Mittlere Hypo-Rate:    {pct_hypo.mean():.1f}%   (kalibriert → 5.0%)")
print(f"  Mittlere Hyper-Rate:   {pct_hyper.mean():.1f}%   (kalibriert → 5.0%)")
print(f"  Gespeichert: centile_scores.csv")

# --- Plot: Stacked Bar + PCA Scatter ---
sid_sorted = centile_df['subject_id'].tolist()
orig_idx   = [mdd_meta.index[mdd_meta['subject_id'] == s][0] for s in sid_sorted]
x          = np.arange(len(sid_sorted))

fig, (ax_bar, ax_pca) = plt.subplots(1, 2, figsize=(17, 6))
fig.suptitle('Centile-Score-Übersicht pro Patient', fontsize=13, fontweight='bold')

hy  = centile_df['pct_hypo'].values
hn  = centile_df['pct_normal'].values
hh  = centile_df['pct_hyper'].values

ax_bar.bar(x, hy,  color='#3498db', label=f'Hypo  <5. Perz.')
ax_bar.bar(x, hn,  bottom=hy,       color='#bdc3c7', label='Normal 5–95. Perz.')
ax_bar.bar(x, hh,  bottom=hy + hn,  color='#e74c3c', label=f'Hyper >95. Perz.')
ax_bar.axhline(5,  color='#3498db', linewidth=1.2, linestyle='--', alpha=0.7,
               label='Erwartung 5%')
ax_bar.set_xticks(x)
ax_bar.set_xticklabels(sid_sorted, rotation=90, fontsize=6)
ax_bar.set_ylabel('% der Voxel')
ax_bar.set_ylim(0, 105)
ax_bar.set_title('Hypo / Normal / Hyper — sortiert nach Hypo-Last')
ax_bar.legend(fontsize=8)
ax_bar.grid(axis='y', alpha=0.3)

pca2d = PCA(n_components=2).fit_transform(Z_full)
sc    = ax_pca.scatter(pca2d[:, 0], pca2d[:, 1], c=pct_hypo,
                        cmap='Blues', s=80, vmin=0, vmax=max(pct_hypo.max(), 10),
                        edgecolors='white', linewidths=0.5)
plt.colorbar(sc, ax=ax_pca, label='Hypo-Last (%)')
thresh_label = np.percentile(pct_hypo, 80)
for i, (sid, yd) in enumerate(zip(sids, pct_hypo)):
    if yd >= thresh_label:
        ax_pca.annotate(sid, (pca2d[i, 0], pca2d[i, 1]),
                        fontsize=6, xytext=(3, 3), textcoords='offset points')
ax_pca.set_xlabel('PC1')
ax_pca.set_ylabel('PC2')
ax_pca.set_title('PCA — eingefärbt nach Hypo-Abweichungslast')
ax_pca.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'centile_overview.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Gespeichert: centile_overview.png")

# =============================================================================
# 3. Normative Chart — Abweichungslast vs. Alter
# =============================================================================
# Zeigt ob ältere MDD-Patienten systematisch mehr abweichen (Extrapolations-
# Artefakt) oder ob die Abweichungslast altersunabhängig ist.

print("\n--- Normative Chart ---")

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
fig.suptitle('Normative Chart — Abweichungslast vs. Alter', fontsize=13, fontweight='bold')

configs = [
    (pct_hypo + pct_hyper, f'Gesamt |Z|>{DEVIATION_THRESH}', '#8e44ad', 10),
    (pct_hyper,            f'Hyper Z>+{DEVIATION_THRESH}',   '#e74c3c',  5),
    (pct_hypo,             f'Hypo  Z<-{DEVIATION_THRESH}',   '#3498db',  5),
]

for ax, (ydata, ylabel, color, expected) in zip(axes, configs):
    sc = ax.scatter(ages, ydata, c=ydata, cmap='RdYlGn_r', s=80, zorder=3,
                    vmin=0, vmax=max(ydata.max() * 0.9, expected * 2),
                    edgecolors='white', linewidths=0.5)
    plt.colorbar(sc, ax=ax, label='%')
    ax.axhline(expected, color='green', linewidth=1.5, linestyle='--',
               label=f'Erwartet ~{expected}%', zorder=2)
    ax.axvline(hc_age_max, color='grey', linewidth=1.2, linestyle=':',
               label=f'HC max ({hc_age_max} J.)', zorder=2)
    thresh_ann = np.percentile(ydata, 80)
    for age_i, yd_i, sid_i in zip(ages, ydata, sids):
        if yd_i >= thresh_ann:
            ax.annotate(sid_i, (age_i, yd_i), fontsize=6,
                        xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel('Alter (Jahre)')
    ax.set_ylabel(f'{ylabel} (%)')
    ax.set_title(ylabel, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlim(min(ages) - 2, max(ages) + 3)

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'normative_chart.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Gespeichert: normative_chart.png")

# =============================================================================
# 4. Jaccard-Ähnlichkeits-Heatmap
# =============================================================================
# Für jedes Patientenpaar: Anteil gemeinsam signifikant abweichender Voxel.
# Hohe Ähnlichkeit = Patienten weichen in denselben Hirnregionen ab.
# Sortierung nach hierarchischer Clusterstruktur macht Muster sichtbar.

print("\n--- Jaccard-Ähnlichkeits-Heatmap ---")

Z_bin  = (np.abs(Z_full) > DEVIATION_THRESH).astype(float)
D_jacc = pairwise_distances(Z_bin, metric='jaccard')    # Distanz: 0=identisch
S_jacc = 1 - D_jacc                                     # Ähnlichkeit: 1=identisch

# Hierarchische Sortierung für lesbare Heatmap
# squareform() konvertiert die quadratische Distanzmatrix ins kondensierte Format
order    = leaves_list(linkage(squareform(D_jacc), method='average'))
S_ord    = S_jacc[np.ix_(order, order)]
ids_ord  = sids[order]
ages_ord = ages[order]

# Ähnlichkeitsstatistik
upper_tri = S_jacc[np.triu_indices_from(S_jacc, k=1)]
print(f"  Mittlere paarweise Ähnlichkeit: {upper_tri.mean():.3f}  "
      f"Max: {upper_tri.max():.3f}  "
      f"(0 = keine gemeinsamen Abweichungen, 1 = identisches Muster)")

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(S_ord, cmap='RdYlGn', vmin=0,
               vmax=np.percentile(upper_tri, 99), aspect='auto')
plt.colorbar(im, ax=ax,
             label='Jaccard-Ähnlichkeit\n(Anteil gemeinsam abweichender Voxel)')
ax.set_xticks(np.arange(len(ids_ord)))
ax.set_yticks(np.arange(len(ids_ord)))
ax.set_xticklabels([f'{s}\n({a}J)' for s, a in zip(ids_ord, ages_ord)],
                   rotation=90, fontsize=5)
ax.set_yticklabels([f'{s} ({a}J)' for s, a in zip(ids_ord, ages_ord)], fontsize=5)
ax.set_title(
    'Jaccard-Ähnlichkeit zwischen MDD-Patienten (|Z|>1.96)\n'
    'Sortiert nach hierarchischer Clusterstruktur — '
    'Blöcke = Patienten mit ähnlichem räumlichem Abweichungsmuster',
    fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'jaccard_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  Gespeichert: jaccard_heatmap.png")

# =============================================================================
# 5. Regionale Z-Score-Profile
# =============================================================================
# Zwei Modi:
#   ROI-Modus   (Analyse_ROI_*): Z_full enthält bereits regionale Z-Scores.
#               region_names.txt liegt im results_dir → kein Atlas-Download nötig.
#   Voxel-Modus (Analyse_*):     Z_full ist voxelweise → Atlas-Resampling nötig.

print("\n--- Regionale Z-Score-Profile ---")

_rnames_path = os.path.join(results_dir, 'region_names.txt')
_is_roi      = os.path.exists(_rnames_path)

if _is_roi:
    # ── ROI-Modus: Z_full IS bereits die Regions-Matrix ──────────────────────
    region_names = np.loadtxt(_rnames_path, dtype=str, encoding='utf-8').tolist()
    if isinstance(region_names, str):          # nur eine Region (edge case)
        region_names = [region_names]
    Z_reg = Z_full                             # (n_subjects × n_regions)
    print(f"  ROI-Modus: {len(region_names)} AAL-Regionen direkt aus Z-Matrix")

else:
    # ── Voxel-Modus: Atlas herunterladen und auf Maskenraum resampeln ─────────
    try:
        import os as _os
        _os.environ.setdefault('REQUESTS_CA_BUNDLE', '')
        _os.environ.setdefault('CURL_CA_BUNDLE', '')
        _os.environ.setdefault('SSL_CERT_FILE', '')

        import ssl as _ssl
        _ssl._create_default_https_context = _ssl._create_unverified_context

        import urllib3, requests
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        _orig_send = requests.Session.send
        def _nosslverify_send(self, req, **kwargs):
            kwargs.setdefault('verify', False)
            return _orig_send(self, req, **kwargs)
        requests.Session.send = _nosslverify_send

        from nilearn import datasets, image
        atlas     = datasets.fetch_atlas_aal()
        requests.Session.request = _orig_send
        atlas_img = nib.load(atlas.maps)

        atlas_res     = image.resample_to_img(atlas_img, mask_img, interpolation='nearest')
        atlas_arr     = atlas_res.get_fdata().astype(int)
        atlas_in_mask = atlas_arr[mask_data_bool]

        region_ids   = sorted([r for r in np.unique(atlas_in_mask) if r > 0])
        idx_map      = {int(i): lbl for i, lbl in zip(atlas.indices, atlas.labels)}
        region_names = [idx_map.get(r, str(r)) for r in region_ids]
        print(f"  Atlas geladen: {len(region_ids)} Regionen im Maskenbereich")

        n_vox_reg = []
        Z_reg     = np.zeros((n_subjects, len(region_ids)))
        for j, rid in enumerate(region_ids):
            vmask = atlas_in_mask == rid
            n_vox_reg.append(vmask.sum())
            if vmask.sum() > 0:
                Z_reg[:, j] = Z_full[:, vmask].mean(axis=1)
        print(f"  Durchschnittlich {np.mean(n_vox_reg):.0f} Voxel pro Region")

    except Exception as e:
        print(f"  ⚠ Übersprungen: {e}")
        print("    – Daten nicht in MNI-Raum oder Atlas nicht herunterladbar")
        Z_reg        = None
        region_names = []

# ── Gemeinsame Auswertung (ROI- und Voxel-Modus) ─────────────────────────────
if Z_reg is not None and len(region_names) > 0:

    mean_Z    = Z_reg.mean(axis=0)
    sem_Z     = Z_reg.std(axis=0) / np.sqrt(n_subjects)
    dev_order = np.argsort(pct_hypo)[::-1]

    # Top-30 Regionen nach |mittl. Z|
    top30_idx  = np.argsort(np.abs(mean_Z))[::-1][:30]
    Z_top_ord  = Z_reg[dev_order][:, top30_idx]
    ids_dev    = sids[dev_order]
    names_top  = [region_names[i] for i in top30_idx]

    # Plot A: Heatmap Top-30 Regionen
    fig, ax = plt.subplots(figsize=(14, 10))
    im = ax.imshow(Z_top_ord.T, cmap='RdBu_r',
                   norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3), aspect='auto')
    plt.colorbar(im, ax=ax, label='Z-Score  (Rot=Hyper, Blau=Hypo)')
    ax.set_xticks(np.arange(len(ids_dev)))
    ax.set_yticks(np.arange(len(names_top)))
    ax.set_xticklabels(ids_dev, rotation=90, fontsize=6)
    ax.set_yticklabels(names_top, fontsize=7)
    ax.set_xlabel('Patient (sortiert nach Hypo-Abweichungslast →)')
    ax.set_title(
        f'Regionale Z-Score-Profile — Top 30 Regionen nach |mittl. Z|'
        f'  [{"ROI" if _is_roi else "Voxel→Atlas"}]\n'
        'Rot = Hyper-Aktivierung vs. HC-Norm  │  Blau = Hypo-Aktivierung',
        fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'regional_profiles.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Gespeichert: regional_profiles.png")

    # Plot B: Alle Regionen — mittl. Z-Score mit SEM (horizontal bar)
    sort_r     = np.argsort(mean_Z)
    bar_colors = ['#3498db' if z < 0 else '#e74c3c' for z in mean_Z[sort_r]]
    n_reg      = len(region_names)

    fig2, ax2 = plt.subplots(figsize=(9, max(6, n_reg * 0.18)))
    ax2.barh(np.arange(n_reg), mean_Z[sort_r], xerr=sem_Z[sort_r],
             color=bar_colors, alpha=0.85, capsize=2, error_kw={'linewidth': 0.8})
    ax2.axvline(0,              color='black',   linewidth=0.8)
    ax2.axvline(-DEVIATION_THRESH, color='#3498db', linewidth=0.8, linestyle='--', alpha=0.5)
    ax2.axvline( DEVIATION_THRESH, color='#e74c3c', linewidth=0.8, linestyle='--', alpha=0.5)
    ax2.set_yticks(np.arange(n_reg))
    ax2.set_yticklabels([region_names[i] for i in sort_r], fontsize=5)
    ax2.set_xlabel('Mittlerer Z-Score (± SEM)')
    ax2.set_title(
        f'Mittlerer Z-Score pro AAL-Region — MDD (n={n_subjects})\n'
        f'Blau = Hypo-Aktivierung  │  Rot = Hyper-Aktivierung  '
        f'[{"ROI" if _is_roi else "Voxel→Atlas"}]',
        fontsize=10)
    ax2.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'regional_means.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Gespeichert: regional_means.png")

    # CSV
    reg_df = pd.DataFrame(Z_reg.round(4), columns=region_names)
    reg_df.insert(0, 'subject_id', sids)
    reg_df.insert(1, 'age', ages)
    reg_df.to_csv(os.path.join(results_dir, 'regional_z_scores.csv'), index=False)
    print("  Gespeichert: regional_z_scores.csv")

    # Konsolen-Ausgabe Top-3 Hypo
    print(f"\n  Top-3 Regionen mit stärkster mittlerer Hypo-Abweichung:")
    for idx in np.argsort(mean_Z)[:3]:
        print(f"    {region_names[idx]:<40}  mittl. Z = {mean_Z[idx]:+.3f}")

# =============================================================================
# FERTIG
# =============================================================================

print(f"\n{'='*55}")
print(f"  FERTIG — {all_dirs[-1]}")
print(f"{'='*55}")
print(f"  plots/centile_overview.png   — Hypo/Hyper-Anteil pro Patient")
print(f"  plots/normative_chart.png    — Abweichungslast vs. Alter")
print(f"  plots/jaccard_heatmap.png    — räumliche Musterkonsistenz")
print(f"  plots/regional_profiles.png  — Top-30 Regionen Heatmap")
print(f"  plots/regional_means.png     — alle Regionen mittl. Z-Score (± SEM)")
print(f"  results/centile_scores.csv")
print(f"  results/regional_z_scores.csv")
