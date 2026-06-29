"""
run_normative_roi.py

ROI-basiertes normatives Modell mit AAL-Atlas.

Statt 43.948 Voxel: mittlerer con_0004.nii-Kontrast pro AAL-Region
→ weniger Rauschen, methodisch sauberer, läuft in Sekunden.

Ausgaben im neuen Analyse_ROI_<timestamp>-Ordner:
    results/Z_roi_scores.csv     — Z-Score pro Patient und Region
    results/Y_hc_roi.csv         — ROI-Rohwerte HC
    results/Y_mdd_roi.csv        — ROI-Rohwerte MDD
    plots/roi_overview.png       — Kalibrierung + Patientenlast + Heatmap
    plots/roi_regional_means.png — mittl. Z-Score pro Region (alle Patienten)
"""

import os
import re
import sys
import time
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from datetime import datetime

# =============================================================================
# SSL-Bypass (für Atlas-Download in Unternehmens-/Uni-Netzwerken)
# Muss vor nilearn-Import gesetzt werden.
# =============================================================================

os.environ.setdefault('REQUESTS_CA_BUNDLE', '')
os.environ.setdefault('CURL_CA_BUNDLE',     '')
os.environ.setdefault('SSL_CERT_FILE',      '')

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import requests as _req
_orig_send = _req.Session.send
def _nosslverify(self, r, **kw):
    kw.setdefault('verify', False)
    return _orig_send(self, r, **kw)
_req.Session.send = _nosslverify

from nilearn import datasets, image as nlimage

try:
    from nilearn.maskers import intersect_masks
except ImportError:
    from nilearn.masking import intersect_masks

_req.Session.send = _orig_send   # SSL-Patch wieder entfernen

# =============================================================================
# PCNtoolkit aus lokalem venv laden
# =============================================================================

venv_packages = os.path.join(os.path.dirname(__file__), 'pcn_fast', 'Lib', 'site-packages')
if os.path.isdir(venv_packages) and venv_packages not in sys.path:
    sys.path.insert(0, venv_packages)

import pcntoolkit.normative as normative

# =============================================================================
# KONFIGURATION
# =============================================================================

BASE_PATH    = r'C:\Users\gc276\Documents\TEST_mris'
HC_PATH      = os.path.join(BASE_PATH, 'Patients_HC')
MDD_PATH     = os.path.join(BASE_PATH, 'Patients_MDD')
METADATA_CSV = os.path.join(BASE_PATH, 'subjects_metadata_all.csv')
CON_FILENAME = 'con_0004.nii'

ALGORITHM        = 'blr'
INSCALER         = 'standardize'
VAL_FRAC         = 0.20     # 20 % der HCs als Hold-out-Validierungsset
DEVIATION_THRESH = 1.96

# =============================================================================
# SETUP & LOGGING
# =============================================================================

timestamp    = datetime.now().strftime('%Y-%m-%d_%H-%M')
analysis_dir = os.path.join(BASE_PATH, f'Analyse_ROI_{timestamp}')
results_dir  = os.path.join(analysis_dir, 'results')
plots_dir    = os.path.join(analysis_dir, 'plots')
for d in [results_dir, plots_dir]:
    os.makedirs(d, exist_ok=True)

log_path = os.path.join(analysis_dir, 'run.log')
_t0      = [time.time()]

def log(msg, *, section=False):
    ts   = datetime.now().strftime('%H:%M:%S')
    line = f"[{ts}]  {msg}"
    if section:
        sep  = '=' * 60
        line = f"\n{sep}\n{line}\n{sep}"
    print(line)
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

def log_step(n, title):
    if n > 1:
        log(f"  ↳ done in {time.time() - _t0[0]:.1f} s")
    _t0[0] = time.time()
    log(f"STEP {n} — {title}", section=True)

log(f"Analysis directory: {analysis_dir}")

# =============================================================================
# STEP 1 — Metadaten laden
# =============================================================================

log_step(1, "Metadaten laden")

def _norm_id(sid):
    return re.sub(r'(?<=[_-])0+(\d)', r'\1', str(sid))

meta = pd.read_csv(METADATA_CSV, sep=';')

hc_folders  = set(os.listdir(HC_PATH))
mdd_folders = set(os.listdir(MDD_PATH))
hc_norm_map  = {_norm_id(f): f for f in hc_folders}
mdd_norm_map = {_norm_id(f): f for f in mdd_folders}

hc_all  = meta[meta['group'] == 'HC'].copy()
mdd_all = meta[meta['group'] == 'MDD'].copy()
hc_all['_folder']  = hc_all['subject_id'].map(lambda s: hc_norm_map.get(_norm_id(s)))
mdd_all['_folder'] = mdd_all['subject_id'].map(lambda s: mdd_norm_map.get(_norm_id(s)))

hc_meta  = hc_all[hc_all['_folder'].notna()].reset_index(drop=True)
mdd_meta = mdd_all[mdd_all['_folder'].notna()].reset_index(drop=True)

log(f"  HC  subjects: {len(hc_meta)}")
log(f"  MDD subjects: {len(mdd_meta)}")

def get_paths(meta_df, base_path):
    con   = [os.path.join(base_path, row['_folder'], CON_FILENAME) for _, row in meta_df.iterrows()]
    masks = [os.path.join(base_path, row['_folder'], 'mask.nii')   for _, row in meta_df.iterrows()]
    return con, masks

hc_con,  hc_masks  = get_paths(hc_meta,  HC_PATH)
mdd_con, mdd_masks = get_paths(mdd_meta, MDD_PATH)

# =============================================================================
# STEP 2 — AAL-Atlas laden
# =============================================================================

log_step(2, "AAL-Atlas laden")

atlas   = datasets.fetch_atlas_aal()
idx_map = {int(i): lbl for i, lbl in zip(atlas.indices, atlas.labels)}
log(f"  Atlas: {len(atlas.labels)} Regionen")

# =============================================================================
# STEP 3 — Gruppenmaske + ROI-Extraktion
# =============================================================================

log_step(3, "Gruppenmaske und ROI-Extraktion")

# Gruppenmaske = Schnittmenge aller Individualmasken
all_mask_imgs   = [nib.load(m) for m in hc_masks + mdd_masks]
group_mask_img  = intersect_masks(all_mask_imgs, threshold=1.0)
nib.save(group_mask_img, os.path.join(results_dir, 'group_mask.nii.gz'))
log(f"  Gruppenmaske: {group_mask_img.get_fdata().astype(bool).sum():,} Voxel")

# Atlas einmalig auf das Referenzbild resampeln (alle Bilder liegen im
# gleichen MNI-Raster durch SPM-Normalisierung).
ref_img      = nib.load(hc_con[0])
atlas_res    = nlimage.resample_to_img(
    nib.load(atlas.maps), ref_img, interpolation='nearest')
atlas_arr    = atlas_res.get_fdata().astype(int)

# Gruppenmaske auf dasselbe Raster bringen
mask_res     = nlimage.resample_to_img(
    group_mask_img, ref_img, interpolation='nearest')
mask_bool    = mask_res.get_fdata().astype(bool)

# Nur Regionen die tatsächlich in der Gruppenmaske liegen
region_ids   = sorted([r for r in np.unique(atlas_arr[mask_bool]) if r > 0])
region_names = [idx_map.get(r, str(r)) for r in region_ids]
n_roi        = len(region_ids)
log(f"  Regionen in Gruppenmaske: {n_roi}")

def _extract_means(con_files, atlas_arr, mask_bool, region_ids):
    """Mittlerer Kontrast pro Atlas-Region pro Subjekt."""
    Y = np.zeros((len(con_files), len(region_ids)), dtype=np.float32)
    for i, con in enumerate(con_files):
        data = nib.load(con).get_fdata()
        for j, rid in enumerate(region_ids):
            roi  = (atlas_arr == rid) & mask_bool
            vals = data[roi]
            vals = vals[np.isfinite(vals)]
            Y[i, j] = vals.mean() if len(vals) > 0 else 0.0
    return Y

log("  Extrahiere HC ...")
Y_hc  = _extract_means(hc_con,  atlas_arr, mask_bool, region_ids)
log("  Extrahiere MDD ...")
Y_mdd = _extract_means(mdd_con, atlas_arr, mask_bool, region_ids)
log(f"  Y_hc: {Y_hc.shape}   Y_mdd: {Y_mdd.shape}")

pd.DataFrame(Y_hc,  columns=region_names).to_csv(
    os.path.join(results_dir, 'Y_hc_roi.csv'),  index=False)
pd.DataFrame(Y_mdd, columns=region_names).to_csv(
    os.path.join(results_dir, 'Y_mdd_roi.csv'), index=False)
np.savetxt(os.path.join(results_dir, 'region_names.txt'), region_names, fmt='%s')

# =============================================================================
# STEP 4 — HC 80/20 Validierungssplit + Kovariaten
# =============================================================================

log_step(4, "HC-Split und Kovariaten")

np.random.seed(42)
n_hc    = len(hc_meta)
n_val   = max(1, int(round(n_hc * VAL_FRAC)))
n_train = n_hc - n_val
val_idx   = np.random.choice(n_hc, n_val, replace=False)
train_idx = np.array([i for i in range(n_hc) if i not in val_idx])

Y_hc_train = Y_hc[train_idx]
Y_hc_val   = Y_hc[val_idx]
hc_train   = hc_meta.iloc[train_idx].reset_index(drop=True)
hc_val     = hc_meta.iloc[val_idx].reset_index(drop=True)
n_mdd      = len(mdd_meta)

log(f"  HC train: {n_train}   HC val: {n_val}   MDD: {n_mdd}")

def make_cov(df):
    return np.column_stack([df['age'].values, df['sex'].values]).astype(float)

cov_train    = make_cov(hc_train)
cov_val      = make_cov(hc_val)
cov_mdd      = make_cov(mdd_meta)
cov_test_all = np.vstack([cov_val, cov_mdd])   # PCNtoolkit testet val + MDD zusammen

Y_test_all = np.vstack([Y_hc_val, Y_mdd])

np.savetxt(os.path.join(results_dir, 'cov_train.txt'),  cov_train)
np.savetxt(os.path.join(results_dir, 'cov_test.txt'),   cov_test_all)
np.savetxt(os.path.join(results_dir, 'Y_train.txt'),    Y_hc_train)
np.savetxt(os.path.join(results_dir, 'Y_test.txt'),     Y_test_all)

# =============================================================================
# STEP 5 — Normatives Modell (BLR)
# =============================================================================

log_step(5, f"Normatives Modell trainieren — {n_roi} Regionen × {n_train} HC")

os.chdir(results_dir)   # PCNtoolkit schreibt Ausgabedateien ins cwd

normative.estimate(
    os.path.join(results_dir, 'cov_train.txt'),
    os.path.join(results_dir, 'Y_train.txt'),
    testcov=os.path.join(results_dir, 'cov_test.txt'),
    testy=os.path.join(results_dir, 'Y_test.txt'),
    alg=ALGORITHM,
    inscaler=INSCALER,
    outscaler='None',
    savemodel=True,
    outputsuffix='_estimate',
    saveoutput=True,
    outputpath=results_dir,
)

# =============================================================================
# STEP 6 — Z-Scores berechnen
# =============================================================================

log_step(6, "Z-Scores berechnen")

yhat_all = np.loadtxt(os.path.join(results_dir, 'yhat_estimate.txt'))
ys2_all  = np.loadtxt(os.path.join(results_dir, 'ys2_estimate.txt'))

# Ausgaben aufteilen: erste n_val Zeilen = HC-Val, danach MDD
yhat_val = yhat_all[:n_val]
ys2_val  = ys2_all[:n_val]
yhat_mdd = yhat_all[n_val : n_val + n_mdd]
ys2_mdd  = ys2_all[n_val : n_val + n_mdd]

Z_val = (Y_hc_val - yhat_val) / np.sqrt(np.abs(ys2_val) + 1e-8)
Z     = (Y_mdd    - yhat_mdd) / np.sqrt(np.abs(ys2_mdd) + 1e-8)

np.savetxt(os.path.join(results_dir, 'Z_estimate.txt'), Z)
np.savetxt(os.path.join(results_dir, 'Z_val.txt'),      Z_val)

# Kalibrierung der HC-Val-Z-Scores prüfen
Z_val_flat = Z_val.flatten()
Z_val_flat = Z_val_flat[np.isfinite(Z_val_flat)]
pct_outside = (np.abs(Z_val_flat) > DEVIATION_THRESH).mean() * 100
log(f"  HC-Val Kalibrierung:")
log(f"    mean = {Z_val_flat.mean():.3f}  (erwartet ≈ 0)")
log(f"    std  = {Z_val_flat.std():.3f}   (erwartet ≈ 1)")
log(f"    |Z|>1.96 = {pct_outside:.1f}%   (erwartet ≈ 5%)")
if abs(pct_outside - 5) > 3:
    log(f"  ⚠ Kalibrierung weicht ab — Modell extrapoliert möglicherweise stark")

# Z-Scores als CSV speichern
Z_df = pd.DataFrame(Z.round(4), columns=region_names)
Z_df.insert(0, 'subject_id', mdd_meta['subject_id'].values)
Z_df.insert(1, 'age',        mdd_meta['age'].values)
Z_df.insert(2, 'sex',        mdd_meta['sex'].values)
Z_df.to_csv(os.path.join(results_dir, 'Z_roi_scores.csv'), index=False)
log(f"  Gespeichert: Z_roi_scores.csv  ({Z.shape[0]} Patienten × {Z.shape[1]} Regionen)")

# =============================================================================
# STEP 7 — Abweichungslast berechnen
# =============================================================================

log_step(7, "Abweichungslast und Top-Regionen")

sids      = mdd_meta['subject_id'].values
ages      = mdd_meta['age'].values
pct_hypo  = (Z < -DEVIATION_THRESH).mean(axis=1) * 100
pct_hyper = (Z >  DEVIATION_THRESH).mean(axis=1) * 100
pct_norm  = 100 - pct_hypo - pct_hyper

# Mittlerer Z-Score pro Region über alle Patienten
mean_Z = Z.mean(axis=0)
sem_Z  = Z.std(axis=0) / np.sqrt(n_mdd)

# Tabelle: Abweichungslast pro Patient
load_df = mdd_meta[['subject_id', 'age', 'sex']].copy()
load_df['hypo_%']  = pct_hypo.round(1)
load_df['hyper_%'] = pct_hyper.round(1)
load_df['norm_%']  = pct_norm.round(1)
load_df.sort_values('hypo_%', ascending=False, inplace=True)
load_df.to_csv(os.path.join(results_dir, 'deviation_load_roi.csv'), index=False)

# Top-5 Hypo- und Hyper-Regionen ausgeben
top5_hypo  = np.argsort(mean_Z)[:5]
top5_hyper = np.argsort(mean_Z)[::-1][:5]
log("  Top-5 Regionen mit stärkster Hypo-Abweichung (mittl. Z):")
for i in top5_hypo:
    log(f"    {region_names[i]:<40}  Z = {mean_Z[i]:+.3f}")
log("  Top-5 Regionen mit stärkster Hyper-Abweichung (mittl. Z):")
for i in top5_hyper:
    log(f"    {region_names[i]:<40}  Z = {mean_Z[i]:+.3f}")

# =============================================================================
# STEP 8 — Plots
# =============================================================================

log_step(8, "Plots erstellen")

hc_age_min = int(hc_meta['age'].min())
hc_age_max = int(hc_meta['age'].max())

# ── Plot 1: Übersicht (4 Panels) ──────────────────────────────────────────────
fig = plt.figure(figsize=(18, 11))
fig.suptitle(
    f'ROI-Normativmodell — {n_mdd} MDD vs. {n_train} HC  │  {n_roi} AAL-Regionen\n'
    f'HC Altersrange: {hc_age_min}–{hc_age_max} J.  │  MDD Altersrange: {ages.min()}–{ages.max()} J.',
    fontsize=12, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# Panel A: HC-Val Kalibrierung
ax_cal = fig.add_subplot(gs[0, 0])
x_grid = np.linspace(-4, 4, 200)
ax_cal.hist(Z_val_flat, bins=25, density=True, color='#2ecc71', alpha=0.75,
            edgecolor='white', label=f'HC-Val (n={n_val})')
ax_cal.plot(x_grid, stats.norm.pdf(x_grid), 'k--', linewidth=1.5, label='N(0,1)')
ax_cal.set_xlabel('Z-Score')
ax_cal.set_title(f'Kalibrierung HC-Val\n|Z|>1.96: {pct_outside:.1f}%  (erwartet 5%)',
                 fontweight='bold')
ax_cal.legend(fontsize=8)
ax_cal.grid(alpha=0.3)

# Panel B: Abweichungslast pro Patient (stacked bar)
ax_load = fig.add_subplot(gs[0, 1:])
sort_idx = np.argsort(pct_hypo)[::-1]
x = np.arange(n_mdd)
ax_load.bar(x, pct_hypo[sort_idx],                              color='#3498db', label='Hypo <−1.96')
ax_load.bar(x, pct_norm[sort_idx],  bottom=pct_hypo[sort_idx], color='#bdc3c7', label='Normal')
ax_load.bar(x, pct_hyper[sort_idx], bottom=(pct_hypo + pct_norm)[sort_idx], color='#e74c3c', label='Hyper >+1.96')
ax_load.axhline(5, color='#3498db', linestyle='--', linewidth=1.2, alpha=0.7, label='Erwartet 5%')
ax_load.set_xticks(x)
ax_load.set_xticklabels(sids[sort_idx], rotation=90, fontsize=5)
ax_load.set_ylabel('% der Regionen')
ax_load.set_ylim(0, 105)
ax_load.set_title('Hypo / Normal / Hyper pro Patient — sortiert nach Hypo-Last',
                  fontweight='bold')
ax_load.legend(fontsize=8)
ax_load.grid(axis='y', alpha=0.3)

# Panel C: Normative Chart (Hypo-Last vs. Alter)
ax_age = fig.add_subplot(gs[1, 0])
sc = ax_age.scatter(ages, pct_hypo, c=pct_hypo, cmap='Blues', s=80,
                    edgecolors='white', linewidths=0.5,
                    vmin=0, vmax=max(pct_hypo.max(), 10))
plt.colorbar(sc, ax=ax_age, label='Hypo-%')
ax_age.axvline(hc_age_max, color='grey', linestyle=':', linewidth=1.5,
               label=f'HC max ({hc_age_max} J.)')
ax_age.axhline(5, color='green', linestyle='--', linewidth=1.2, label='Erwartet 5%')
thresh_ann = np.percentile(pct_hypo, 80)
for age_i, yd_i, sid_i in zip(ages, pct_hypo, sids):
    if yd_i >= thresh_ann:
        ax_age.annotate(sid_i, (age_i, yd_i), fontsize=6,
                        xytext=(3, 3), textcoords='offset points')
ax_age.set_xlabel('Alter (Jahre)')
ax_age.set_ylabel('% Hypo-Regionen')
ax_age.set_title('Normative Chart: Hypo-Last vs. Alter', fontweight='bold')
ax_age.legend(fontsize=7)
ax_age.grid(alpha=0.3)

# Panel D: Top-30 Regionen Heatmap
top30_idx = np.argsort(np.abs(mean_Z))[::-1][:30]
sort_pat  = np.argsort(pct_hypo)[::-1]
ax_hm = fig.add_subplot(gs[1, 1:])
im = ax_hm.imshow(Z[sort_pat][:, top30_idx].T, cmap='RdBu_r',
                  aspect='auto', vmin=-3, vmax=3)
plt.colorbar(im, ax=ax_hm, label='Z-Score\n(Blau=Hypo, Rot=Hyper)')
ax_hm.set_xticks(np.arange(n_mdd))
ax_hm.set_xticklabels(sids[sort_pat], rotation=90, fontsize=5)
ax_hm.set_yticks(np.arange(len(top30_idx)))
ax_hm.set_yticklabels([region_names[i] for i in top30_idx], fontsize=6)
ax_hm.set_xlabel('Patient (sortiert nach Hypo-Last →)')
ax_hm.set_title('Top-30 Regionen nach |mittl. Z| — Blau=Hypo, Rot=Hyper',
                fontweight='bold')

plt.savefig(os.path.join(plots_dir, 'roi_overview.png'), dpi=150, bbox_inches='tight')
plt.close()
log("  Gespeichert: roi_overview.png")

# ── Plot 2: Alle Regionen — mittlerer Z-Score mit SEM ────────────────────────
sort_r = np.argsort(mean_Z)
bar_colors = ['#3498db' if z < 0 else '#e74c3c' for z in mean_Z[sort_r]]

fig2, ax2 = plt.subplots(figsize=(9, max(6, n_roi * 0.18)))
ax2.barh(np.arange(n_roi), mean_Z[sort_r], xerr=sem_Z[sort_r],
         color=bar_colors, alpha=0.85, capsize=2, error_kw={'linewidth': 0.8})
ax2.axvline(0,                color='black',   linewidth=0.8)
ax2.axvline(-DEVIATION_THRESH, color='#3498db', linewidth=0.8, linestyle='--', alpha=0.5)
ax2.axvline( DEVIATION_THRESH, color='#e74c3c', linewidth=0.8, linestyle='--', alpha=0.5)
ax2.set_yticks(np.arange(n_roi))
ax2.set_yticklabels([region_names[i] for i in sort_r], fontsize=5)
ax2.set_xlabel('Mittlerer Z-Score (± SEM)')
ax2.set_title(
    f'Mittlerer Z-Score pro AAL-Region — MDD (n={n_mdd})\n'
    f'Blau = Hypo-Aktivierung vs. HC-Norm  │  Rot = Hyper-Aktivierung',
    fontsize=10, fontweight='bold')
ax2.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'roi_regional_means.png'), dpi=150, bbox_inches='tight')
plt.close()
log("  Gespeichert: roi_regional_means.png")

# =============================================================================
# FERTIG
# =============================================================================

log_step(9, "Fertig")
log(f"  Analyse-Ordner:  {analysis_dir}")
log(f"  plots/roi_overview.png         — Kalibrierung + Patientenlast + Heatmap")
log(f"  plots/roi_regional_means.png   — mittl. Z-Score pro Region (alle Patienten)")
log(f"  results/Z_roi_scores.csv       — Z-Scores pro Patient und Region")
log(f"  results/deviation_load_roi.csv — Hypo/Hyper-% pro Patient")
log(f"  results/Y_hc_roi.csv           — ROI-Rohwerte HC")
log(f"  results/Y_mdd_roi.csv          — ROI-Rohwerte MDD")
