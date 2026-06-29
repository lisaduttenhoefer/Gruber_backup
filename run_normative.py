"""
run_normative.py

Train a voxel-wise Bayesian Linear Regression normative model on HC subjects,
apply it to MDD subjects, and write individual Z-score NIfTI maps to disk.

Required input:
    subjects_metadata.csv  — one row per subject with columns:
                             subject_id, group, age, sex
                             group must be 'HC' or 'MDD'
                             sex must be numeric (e.g. 0=female, 1=male)

Expected folder layout:
    Patients_all/          ← HC training subjects
        <subject_id>/
            Canonical/
                con_0001.nii
                mask.nii
    MDDs/                  ← MDD test subjects
        <subject_id>/
            Canonical/
                con_0001.nii
                mask.nii

Outputs (in a new timestamped Analyse_* folder):
    results/
        Z_maps/
            Z_<subject_id>.nii.gz    — per-subject Z-score map
            group_mean_Z.nii.gz      — mean Z across MDD subjects
            group_extreme_frac.nii.gz — fraction with |Z| > 1.96 per voxel
        Z_estimate.txt, yhat_estimate.txt, ys2_estimate.txt
        Rho_estimate.txt, pRho_estimate.txt, RMSE_estimate.txt ...
        Models/                      — saved model files for later reuse
"""

import os
import re
import sys
import glob
import time
import numpy as np
import nibabel as nib
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from datetime import datetime
from nilearn.masking import intersect_masks, apply_mask

# --- use the local virtual environment if running outside of it ---
venv_packages = os.path.join(os.path.dirname(__file__), 'pcn_fast', 'Lib', 'site-packages')
if os.path.isdir(venv_packages) and venv_packages not in sys.path:
    sys.path.insert(0, venv_packages)

import pcntoolkit.normative as normative

# =============================================================================
# CONFIGURATION — only section you need to edit
# =============================================================================

BASE_PATH    = r'C:\Users\gc276\Documents\TEST_mris'
HC_PATH      = os.path.join(BASE_PATH, 'Patients_HC')   # HC training subjects
MDD_PATH     = os.path.join(BASE_PATH, 'Patients_MDD')  # MDD test subjects
METADATA_CSV = os.path.join(BASE_PATH, 'subjects_metadata_all.csv')

# Which contrast file inside each subject folder
CON_FILENAME  = 'con_0004.nii'

# Algorithm: 'blr' is fast and works well; 'gpr' is slower but can fit
# nonlinear covariate effects (e.g. age curves). Start with 'blr'.
ALGORITHM     = 'blr'

# Set to True to run with a tiny dummy dataset (e.g. 2 HC, 1 MDD) just to
# verify the pipeline runs end-to-end. Results are meaningless in this mode.
TEST_MODE     = False

# Standardise covariates before fitting (recommended — keeps age/sex on
# comparable scales). 'standardize' | 'minmax' | 'robminmax' | 'None'
INSCALER      = 'standardize'

# Warp the response distribution to be closer to Gaussian.
# Set to 'WarpSinArcsinh' if your contrast values are skewed; None otherwise.
WARP          = None

# =============================================================================
# SETUP
# =============================================================================

timestamp    = datetime.now().strftime('%Y-%m-%d_%H-%M')
analysis_dir = os.path.join(BASE_PATH, f'Analyse_{timestamp}')
results_dir  = os.path.join(analysis_dir, 'results')
z_maps_dir   = os.path.join(results_dir, 'Z_maps')
plots_dir    = os.path.join(analysis_dir, 'plots')

for d in [results_dir, z_maps_dir, plots_dir]:
    os.makedirs(d, exist_ok=True)

# ── Logging: timestamps to console AND a log file ──────────────────────────
log_path   = os.path.join(analysis_dir, 'run.log')
_step_t0   = [time.time()]   # mutable container so nested functions can update it

def log(msg, *, section=False):
    ts   = datetime.now().strftime('%H:%M:%S')
    line = f"[{ts}]  {msg}"
    if section:
        sep  = "=" * 60
        line = f"\n{sep}\n[{ts}]  {msg}\n{sep}"
    print(line)
    with open(log_path, 'a', encoding='utf-8') as _f:
        _f.write(line + '\n')

def log_step(n, title):
    elapsed = time.time() - _step_t0[0]
    _step_t0[0] = time.time()
    if n > 1:
        log(f"  ↳ done in {elapsed:.1f} s")
    log(f"STEP {n} — {title}", section=True)

log(f"Analysis directory: {analysis_dir}")

# =============================================================================
# STEP 1 — Load metadata and validate
# =============================================================================

log_step(1, "Load metadata and validate")
assert os.path.exists(METADATA_CSV), (
    f"subjects_metadata.csv not found at {METADATA_CSV}\n"
    f"Create it with columns: subject_id, group, age, sex\n"
    f"See subjects_metadata_TEMPLATE.csv for format."
)

meta = pd.read_csv(METADATA_CSV, sep=';')

required_cols = {'subject_id', 'group', 'age', 'sex'}
missing = required_cols - set(meta.columns)
assert not missing, f"Missing columns in metadata CSV: {missing}"

unknown_groups = set(meta['group'].unique()) - {'HC', 'MDD'}
assert not unknown_groups, f"'group' column must be 'HC' or 'MDD', found: {unknown_groups}"

# ── Intersection: only keep subjects present in BOTH the folder AND the CSV ──
# Normalize IDs before comparing: strip leading zeros from the trailing number
# so that D_01 (CSV) matches D_001 (folder) and vice versa.
def _norm_id(sid):
    return re.sub(r'(?<=[_-])0+(\d)', r'\1', str(sid))

hc_folders  = set(os.listdir(HC_PATH))
mdd_folders = set(os.listdir(MDD_PATH))

# Build norm→actual_folder maps so we can resolve the real folder name later
hc_norm_map  = {_norm_id(f): f for f in hc_folders}
mdd_norm_map = {_norm_id(f): f for f in mdd_folders}

hc_meta_all  = meta[meta['group'] == 'HC'].copy()
mdd_meta_all = meta[meta['group'] == 'MDD'].copy()

# '_folder' holds the actual folder name that was matched (or NaN if none found)
hc_meta_all['_folder']  = hc_meta_all['subject_id'].map(
    lambda s: hc_norm_map.get(_norm_id(s)))
mdd_meta_all['_folder'] = mdd_meta_all['subject_id'].map(
    lambda s: mdd_norm_map.get(_norm_id(s)))

hc_meta  = hc_meta_all[hc_meta_all['_folder'].notna()].reset_index(drop=True)
mdd_meta = mdd_meta_all[mdd_meta_all['_folder'].notna()].reset_index(drop=True)

hc_no_folder  = hc_meta_all[hc_meta_all['_folder'].isna()]['subject_id'].tolist()
hc_no_meta    = sorted(hc_folders - set(hc_meta_all['_folder'].dropna()))
mdd_no_folder = mdd_meta_all[mdd_meta_all['_folder'].isna()]['subject_id'].tolist()
mdd_no_meta   = sorted(mdd_folders - set(mdd_meta_all['_folder'].dropna()))

if hc_no_folder:
    log(f"  HC  in CSV but no folder ({len(hc_no_folder)}): {sorted(hc_no_folder)}")
if hc_no_meta:
    log(f"  HC  folder but no CSV entry ({len(hc_no_meta)}): {hc_no_meta}")
if mdd_no_folder:
    log(f"  MDD in CSV but no folder ({len(mdd_no_folder)}): {sorted(mdd_no_folder)}")
if mdd_no_meta:
    log(f"  MDD folder but no CSV entry ({len(mdd_no_meta)}): {mdd_no_meta}")

min_hc = 2 if TEST_MODE else 10
assert len(hc_meta) >= min_hc, (
    f"Only {len(hc_meta)} HC subjects after intersection. Need >= {min_hc}."
)
assert len(mdd_meta) >= 1, "No MDD subjects found after intersection"
if TEST_MODE:
    log("  *** TEST MODE — results are not scientifically valid ***")

log(f"  HC  subjects (final): {len(hc_meta)}")
log(f"  MDD subjects (final): {len(mdd_meta)}")

# =============================================================================
# STEP 2 — Locate imaging files and verify they exist
# =============================================================================

def resolve_files(subject_ids, patients_path, con_filename):
    """Return (con_files, mask_files) and raise clearly if any are missing."""
    con_files, mask_files, missing = [], [], []
    for sid in subject_ids:
        subject_root = os.path.join(patients_path, str(sid))
        # con and mask sit directly in the subject root (no Canonical/ subfolder)
        con  = os.path.join(subject_root, con_filename)
        mask = os.path.join(subject_root, 'mask.nii')
        if not os.path.exists(con):
            missing.append(con)
        if not os.path.exists(mask):
            missing.append(mask)
        con_files.append(con)
        mask_files.append(mask)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} expected imaging file(s) not found:\n" +
            "\n".join(f"  {p}" for p in missing[:10]) +
            (f"\n  ... and {len(missing) - 10} more" if len(missing) > 10 else "")
        )
    return con_files, mask_files

log_step(2, "Locate imaging files")
hc_con,  hc_masks  = resolve_files(hc_meta['_folder'],  HC_PATH,  CON_FILENAME)
mdd_con, mdd_masks = resolve_files(mdd_meta['_folder'], MDD_PATH, CON_FILENAME)
log("  All files found.")

# =============================================================================
# STEP 3 — Build group mask (intersection of all individual masks)
# =============================================================================

log_step(3, "Build group brain mask")
group_mask_path = os.path.join(results_dir, 'group_mask.nii.gz')
group_mask = intersect_masks(hc_masks + mdd_masks, threshold=1)
group_mask.to_filename(group_mask_path)
n_voxels_in_mask = int(np.sum(group_mask.get_fdata()))
log(f"  Mask voxels: {n_voxels_in_mask:,}")

# =============================================================================
# STEP 4 — Extract voxel-wise response matrices
# =============================================================================

log_step(4, "Extract voxel-wise response matrices")
log(f"  Extracting HC  voxel data ({len(hc_con)} subjects)...")
Y_hc  = apply_mask(hc_con,  group_mask_path)   # [N_HC  × N_voxels]
log(f"  HC  matrix: {Y_hc.shape}")

log(f"  Extracting MDD voxel data ({len(mdd_con)} subjects)...")
Y_mdd = apply_mask(mdd_con, group_mask_path)   # [N_MDD × N_voxels]
log(f"  MDD matrix: {Y_mdd.shape}")

# =============================================================================
# STEP 5 — Prepare covariate files
# =============================================================================
# PCNtoolkit reads plain tab-separated text with no header.
# Rows = subjects, columns = covariates.
# Age and sex are the minimum; add scanner site as an extra column if you
# have multi-site data (PCNtoolkit will treat it as a continuous covariate —
# for proper site harmonisation consider HBR instead of BLR).

log_step(5, "Prepare covariate files + HC validation split")

cov_hc  = hc_meta[['age', 'sex']].values.astype(float)
cov_mdd = mdd_meta[['age', 'sex']].values.astype(float)

n_hc_real  = Y_hc.shape[0]
n_mdd_real = Y_mdd.shape[0]

# ── Hold out 20 % of HC for model calibration validation ─────────────────────
# These subjects are never seen during training. Their Z-scores should follow
# N(0,1) if the model is well calibrated. This is the standard quality check
# recommended by PCNtoolkit (Marquand et al.).
rng       = np.random.default_rng(42)
n_val     = max(2, int(round(0.20 * n_hc_real)))
val_idx   = rng.choice(n_hc_real, size=n_val, replace=False)
train_idx = np.array([i for i in range(n_hc_real) if i not in set(val_idx)])

Y_hc_train   = Y_hc[train_idx];   Y_hc_val   = Y_hc[val_idx]
cov_hc_train = cov_hc[train_idx]; cov_hc_val = cov_hc[val_idx]
n_hc_train   = len(train_idx)
log(f"  HC split — train: {n_hc_train}  val (held-out): {n_val}")

# testcov = val_HC first, then MDD — we split the output the same way in Step 7
cov_test_all = np.vstack([cov_hc_val, cov_mdd])

resp_hc_path  = os.path.join(results_dir, 'resp_HC.txt')
cov_hc_path   = os.path.join(results_dir, 'cov_HC.txt')
cov_test_path = os.path.join(results_dir, 'cov_test.txt')

def _pad(arr):
    """PCNtoolkit collapses single-row files to 1D; duplicate to force 2D."""
    return np.vstack([arr, arr]) if arr.shape[0] == 1 else arr

np.savetxt(resp_hc_path,  _pad(Y_hc_train),   delimiter='\t')
np.savetxt(cov_hc_path,   _pad(cov_hc_train), delimiter='\t', fmt='%.6f')
np.savetxt(cov_test_path, cov_test_all,        delimiter='\t', fmt='%.6f')

log(f"  HC  train Age — mean: {cov_hc_train[:,0].mean():.1f}  "
    f"range: {cov_hc_train[:,0].min():.0f}–{cov_hc_train[:,0].max():.0f}")
log(f"  MDD       Age — mean: {cov_mdd[:,0].mean():.1f}  "
    f"range: {cov_mdd[:,0].min():.0f}–{cov_mdd[:,0].max():.0f}")
if cov_mdd[:,0].max() > cov_hc_train[:,0].max():
    log(f"  ⚠ MDD age max ({cov_mdd[:,0].max():.0f}) exceeds HC train age max "
        f"({cov_hc_train[:,0].max():.0f}) — extrapolation for older MDD subjects")

# =============================================================================
# STEP 6 — Run normative model
# =============================================================================
# PCNtoolkit writes all output files into the current working directory,
# so we change into results_dir first.

os.chdir(results_dir)

log_step(6, "Run normative model")
log(f"  Algorithm: {ALGORITHM}   Inscaler: {INSCALER}   Outscaler: None")
log(f"  Training on {n_hc_train} HC subjects, {Y_hc_train.shape[1]:,} voxels")
log(f"  Test set: {n_val} HC-val + {n_mdd_real} MDD = {n_val + n_mdd_real} rows")
log(f"  One BLR model per voxel — this may take several minutes ...")

t0 = time.time()

normative.estimate(
    covfile=cov_hc_path,
    respfile=resp_hc_path,
    testcov=cov_test_path,          # val-HC rows first, then MDD rows
    # testresp intentionally omitted — we compute Z-scores manually below to
    # avoid PCNtoolkit's MSLL evaluation crash on low-variance test sets
    alg=ALGORITHM,
    outputsuffix='estimate',
    savemodel=True,
    inscaler=INSCALER,
    outscaler='None',
    warp=WARP,
)

elapsed = time.time() - t0
log(f"  Normative model finished in {elapsed/60:.1f} min.")

# =============================================================================
# STEP 7 — Compute Z-scores and map back into brain space
# =============================================================================
# PCNtoolkit concatenates [HC_train ; MDD_test] internally. The output files
# (yhat, ys2) have n_hc_padded + n_mdd_padded rows. MDD predictions start at
# row n_hc_padded. Z = (Y_mdd - yhat_mdd) / sqrt(ys2_mdd)

log_step(7, "Compute Z-scores and map to NIfTI volumes")

def _load2d(path):
    arr = np.loadtxt(path)
    return arr.reshape(1, -1) if arr.ndim == 1 else arr

yhat_all = _load2d(os.path.join(results_dir, 'yhat_estimate.txt'))
ys2_all  = _load2d(os.path.join(results_dir, 'ys2_estimate.txt'))

# testcov was [cov_hc_val (n_val rows) ; cov_mdd (n_mdd_real rows)].
# PCNtoolkit preserves that ordering in yhat/ys2.
yhat_val = yhat_all[:n_val]
ys2_val  = ys2_all [:n_val]
yhat_mdd = yhat_all[n_val : n_val + n_mdd_real]
ys2_mdd  = ys2_all [n_val : n_val + n_mdd_real]

# Z-scores for held-out HC (calibration check — should follow N(0,1))
Z_val = (Y_hc_val - yhat_val) / np.sqrt(np.abs(ys2_val) + 1e-8)

# Z-scores for MDD patients (the actual output)
Z = (Y_mdd - yhat_mdd) / np.sqrt(np.abs(ys2_mdd) + 1e-8)

# save for identify_subtypes.py
z_txt_path = os.path.join(results_dir, 'Z_estimate.txt')
np.savetxt(z_txt_path, Z, delimiter='\t')

mask_img  = nib.load(group_mask_path)
mask_data = mask_img.get_fdata().astype(bool)

def _make_vol(mask_shape, mask_data, values):
    # Outside mask: fill with 0. MRIcroGL renders NaN as max value (display bug),
    # so 0 is safer — set min threshold > 0 in viewer to make outside-brain transparent.
    vol = np.zeros(mask_shape, dtype=np.float32)
    vol[mask_data] = values
    return vol

def _save(vol, path):
    nib.save(nib.Nifti1Image(vol, mask_img.affine, mask_img.header), path)

# --- per-subject Z-score maps ---
for i, sid in enumerate(mdd_meta['subject_id']):
    _save(_make_vol(mask_img.shape, mask_data, Z[i]),
          os.path.join(z_maps_dir, f'Z_{sid}.nii.gz'))

# --- group summary: mean Z across MDD subjects ---
_save(_make_vol(mask_img.shape, mask_data, np.mean(Z, axis=0)),
      os.path.join(z_maps_dir, 'group_mean_Z.nii.gz'))

# --- group summary: fraction of MDD subjects with |Z| > 1.96 (p < 0.05) ---
_save(_make_vol(mask_img.shape, mask_data, np.mean(np.abs(Z) > 1.96, axis=0)),
      os.path.join(z_maps_dir, 'group_extreme_frac.nii.gz'))

# --- fraction with Z > 1.96 (hyper) and Z < -1.96 (hypo) ---
_save(_make_vol(mask_img.shape, mask_data, np.mean(Z > 1.96,  axis=0)),
      os.path.join(z_maps_dir, 'group_hyper_frac.nii.gz'))
_save(_make_vol(mask_img.shape, mask_data, np.mean(Z < -1.96, axis=0)),
      os.path.join(z_maps_dir, 'group_hypo_frac.nii.gz'))
log(f"  NIfTI maps saved: {len(mdd_meta)} subject maps + 4 group maps")

# =============================================================================
# STEP 8 — Model diagnostic figures
# =============================================================================
# Training metrics (RMSE, Rho, EXPV) are on the HC training set — they show
# how well BLR fits the data it was trained on, not true held-out performance.
# The Z-score distribution is the key diagnostic: for a well-calibrated model
# applied to a healthy population it should approximate N(0,1). For MDD
# subjects a shift/spread is expected and scientifically interesting.
# =============================================================================

log_step(8, "Save model diagnostic figures")

def _load1d(path):
    if not os.path.exists(path):
        return None
    arr = np.loadtxt(path)
    return arr.flatten()

rmse = _load1d(os.path.join(results_dir, 'RMSE_estimate.txt'))
rho  = _load1d(os.path.join(results_dir, 'Rho_estimate.txt'))
expv = _load1d(os.path.join(results_dir, 'EXPV_estimate.txt'))

Z_flat     = Z.flatten()
Z_flat     = Z_flat[np.isfinite(Z_flat)]
Z_val_flat = Z_val.flatten()
Z_val_flat = Z_val_flat[np.isfinite(Z_val_flat)]

fig = plt.figure(figsize=(16, 14))
fig.suptitle('Normative Model — Diagnostics', fontsize=14, fontweight='bold')
gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.5, wspace=0.35)

# ── Row 1: Training-set fit metrics ─────────────────────────────────────────
metric_specs = [
    (rmse, 'RMSE (training HC)',        'RMSE',               '#3498db'),
    (rho,  'Spearman ρ (training HC)',  'ρ',                  '#2ecc71'),
    (expv, 'Explained Variance (train)','Expl. Var.',         '#9b59b6'),
]
for col, (data, title, xlabel, color) in enumerate(metric_specs):
    ax = fig.add_subplot(gs[0, col])
    if data is not None and len(data) > 0:
        ax.hist(data, bins=60, color=color, alpha=0.8, edgecolor='none')
        ax.axvline(np.median(data), color='black', linewidth=1.5,
                   linestyle='--', label=f'median={np.median(data):.3f}')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('# Voxels')
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, 'file not found', ha='center', va='center',
                transform=ax.transAxes, color='grey')
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)

# ── Row 2: Z-score distribution ─────────────────────────────────────────────
ax_zhist = fig.add_subplot(gs[1, :2])
ax_zhist.hist(Z_flat, bins=120, density=True, color='#e74c3c', alpha=0.7,
              edgecolor='none', label='MDD Z-scores')
xr = np.linspace(max(Z_flat.min(), -8), min(Z_flat.max(), 8), 300)
ax_zhist.plot(xr, stats.norm.pdf(xr), 'k--', linewidth=2, label='N(0,1) expected')
ax_zhist.axvline(-1.96, color='orange', linewidth=1, linestyle=':')
ax_zhist.axvline( 1.96, color='orange', linewidth=1, linestyle=':', label='±1.96')
ax_zhist.set_xlim(-8, 8)
ax_zhist.set_xlabel('Z-score')
ax_zhist.set_ylabel('Density')
ax_zhist.set_title('Z-score distribution across all MDD voxels\n'
                   '(should follow N(0,1) for a calibrated model on HCs;\n'
                   ' shift/spread in MDD is expected and interesting)', fontsize=9)
ax_zhist.legend(fontsize=8)
ax_zhist.grid(alpha=0.3)

# QQ-plot
ax_qq = fig.add_subplot(gs[1, 2])
sample = np.random.default_rng(0).choice(Z_flat, size=min(5000, len(Z_flat)), replace=False)
(osm, osr), (slope, intercept, r) = stats.probplot(sample, dist='norm')
ax_qq.scatter(osm, osr, s=2, alpha=0.3, color='#e74c3c')
ax_qq.plot(osm, slope * np.array(osm) + intercept, 'k--', linewidth=1.5)
ax_qq.set_xlabel('Theoretical quantiles')
ax_qq.set_ylabel('Sample quantiles')
ax_qq.set_title(f'Q-Q plot (N(0,1))\nR={r:.3f}', fontsize=9)
ax_qq.grid(alpha=0.3)

# ── Row 3: HC validation calibration check ───────────────────────────────────
ax_cal = fig.add_subplot(gs[2, :2])
ax_cal.hist(Z_val_flat, bins=80, density=True, color='#2ecc71', alpha=0.75,
            edgecolor='none', label=f'Held-out HC Z-scores (n={n_val})')
xr_cal = np.linspace(max(Z_val_flat.min(), -6), min(Z_val_flat.max(), 6), 300)
ax_cal.plot(xr_cal, stats.norm.pdf(xr_cal), 'k--', linewidth=2, label='N(0,1) expected')
ax_cal.axvline(-1.96, color='orange', linewidth=1, linestyle=':')
ax_cal.axvline( 1.96, color='orange', linewidth=1, linestyle=':', label='±1.96')
frac_val = np.mean(np.abs(Z_val_flat) > 1.96)
ax_cal.set_xlim(-6, 6)
ax_cal.set_xlabel('Z-score')
ax_cal.set_ylabel('Density')
ax_cal.set_title(f'Calibration check — held-out HC Z-scores\n'
                 f'Fraction |Z|>1.96: {frac_val:.1%}  (well-calibrated model → ~5%)', fontsize=9)
ax_cal.legend(fontsize=8)
ax_cal.grid(alpha=0.3)

# QQ-plot for validation HC
ax_qq_val = fig.add_subplot(gs[2, 2])
sample_val = (Z_val_flat if len(Z_val_flat) <= 5000
              else np.random.default_rng(1).choice(Z_val_flat, size=5000, replace=False))
(osm_v, osr_v), (slope_v, intercept_v, r_v) = stats.probplot(sample_val, dist='norm')
ax_qq_val.scatter(osm_v, osr_v, s=3, alpha=0.4, color='#2ecc71')
ax_qq_val.plot(osm_v, slope_v * np.array(osm_v) + intercept_v, 'k--', linewidth=1.5)
ax_qq_val.set_xlabel('Theoretical quantiles')
ax_qq_val.set_ylabel('Sample quantiles')
ax_qq_val.set_title(f'Q-Q plot — HC validation\nR={r_v:.3f}', fontsize=9)
ax_qq_val.grid(alpha=0.3)

# ── Row 4: Per-subject Z-score summary ───────────────────────────────────────
ax_sub = fig.add_subplot(gs[3, :])
subject_ids = list(mdd_meta['subject_id'])
z_per_sub   = [Z[i][np.isfinite(Z[i])] for i in range(len(subject_ids))]
bp = ax_sub.boxplot(z_per_sub, labels=subject_ids, patch_artist=True,
                    showfliers=False,
                    medianprops=dict(color='black', linewidth=2))
for patch in bp['boxes']:
    patch.set_facecolor('#e74c3c')
    patch.set_alpha(0.7)
ax_sub.axhline(0,    color='grey',   linewidth=1, linestyle='--')
ax_sub.axhline( 1.96, color='orange', linewidth=1, linestyle=':')
ax_sub.axhline(-1.96, color='orange', linewidth=1, linestyle=':')
ax_sub.set_xlabel('MDD Subject')
ax_sub.set_ylabel('Z-score')
ax_sub.set_title('Z-score distribution per MDD subject (box = IQR, whiskers = 5–95 %ile)', fontsize=9)
ax_sub.tick_params(axis='x', rotation=45)
ax_sub.grid(axis='y', alpha=0.3)

plt.savefig(os.path.join(plots_dir, 'model_diagnostics.png'), dpi=150, bbox_inches='tight')
plt.close()
log(f"  Saved: plots/model_diagnostics.png")

# ── Quick calibration summary to log ────────────────────────────────────────
frac_extreme     = np.mean(np.abs(Z_flat) > 1.96)
frac_val_extreme = np.mean(np.abs(Z_val_flat) > 1.96)
log(f"  HC-val calibration: mean={Z_val_flat.mean():.3f}  std={Z_val_flat.std():.3f}  "
    f"|Z|>1.96: {frac_val_extreme:.1%}  (well-calibrated → ~5%)")
if abs(frac_val_extreme - 0.05) > 0.10:
    log(f"  ⚠ Calibration off: {frac_val_extreme:.1%} is far from 5%. "
        f"Model may be over- or under-confident.")
log(f"  MDD Z-score summary: mean={Z_flat.mean():.3f}  std={Z_flat.std():.3f}  "
    f"skew={stats.skew(Z_flat):.3f}")
log(f"  MDD Fraction |Z|>1.96: {frac_extreme:.1%}")
if rmse is not None:
    log(f"  Median RMSE={np.median(rmse):.4f}  Median Rho={np.median(rho):.3f}")

# =============================================================================
# DONE
# =============================================================================

total_elapsed = time.time() - _step_t0[0]
log(f"  ↳ done in {total_elapsed:.1f} s")
log("PIPELINE COMPLETE", section=True)
log(f"""
Results saved in: {analysis_dir}
  ├── run.log                  ← this log file
  ├── results/
  │   ├── Z_maps/              ← NIfTI Z-score maps (load in FSLeyes / MRIcroGL)
  │   ├── Models/              ← saved model, reuse with normative.predict()
  │   ├── Z_estimate.txt       ← raw Z matrix [N_MDD x N_voxels]
  │   ├── RMSE/Rho/EXPV_estimate.txt
  │   └── ...
  └── plots/
      └── model_diagnostics.png

Next steps:
  1. Check plots/model_diagnostics.png for model quality
  2. Inspect group_extreme_frac.nii.gz in your viewer for deviation hotspots
  3. Run identify_subtypes.py to cluster MDD subjects by their Z-score profiles
""")
