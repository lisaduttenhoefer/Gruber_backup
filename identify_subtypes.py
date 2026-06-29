import os
import re
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, pairwise_distances
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# =============================================================================
# KONFIGURATION
# =============================================================================

BASE_PATH          = r'C:\Users\gc276\Documents\TEST_mris'
METADATA_CSV       = os.path.join(BASE_PATH, 'subjects_metadata_all.csv')
MDD_PATH           = os.path.join(BASE_PATH, 'Patients_MDD')
HC_PATH            = os.path.join(BASE_PATH, 'Patients_HC')
MAX_K              = 8
PCA_MAX_COMPONENTS = 20
PCA_VAR_THRESHOLD  = 0.80
MIN_SUBJECTS       = 6
DEVIATION_THRESH   = 1.96

def _norm_id(sid):
    return re.sub(r'(?<=[_-])0+(\d)', r'\1', str(sid))

# =============================================================================
# 1. Z-Score Matrix + Metadaten laden
# =============================================================================

all_dirs   = sorted([d for d in os.listdir(BASE_PATH) if d.startswith('Analyse_')])
latest_dir = os.path.join(BASE_PATH, all_dirs[-1])
z_file     = os.path.join(latest_dir, 'results', 'Z_estimate.txt')
plots_dir  = os.path.join(latest_dir, 'plots')

print(f"Lade Z-Scores aus: {all_dirs[-1]}")
Z_full = np.loadtxt(z_file)
if Z_full.ndim == 1:
    Z_full = Z_full.reshape(1, -1)

n_subjects, n_voxels = Z_full.shape
print(f"  Patienten: {n_subjects}   Voxel: {n_voxels:,}")

meta        = pd.read_csv(METADATA_CSV, sep=';')
mdd_folders = set(os.listdir(MDD_PATH))
mdd_all     = meta[meta['group'] == 'MDD'].copy()
mdd_norm    = {_norm_id(f): f for f in mdd_folders}
mdd_all['_folder'] = mdd_all['subject_id'].map(lambda s: mdd_norm.get(_norm_id(s)))
mdd_meta    = mdd_all[mdd_all['_folder'].notna()].reset_index(drop=True)

assert len(mdd_meta) == n_subjects, (
    f"MDD in CSV ({len(mdd_meta)}) != Zeilen in Z_estimate.txt ({n_subjects})."
)

hc_all     = meta[meta['group'] == 'HC'].copy()
hc_folders = set(os.listdir(HC_PATH))
hc_norm    = {_norm_id(f): f for f in hc_folders}
hc_all['_folder'] = hc_all['subject_id'].map(lambda s: hc_norm.get(_norm_id(s)))
hc_meta    = hc_all[hc_all['_folder'].notna()].reset_index(drop=True)
hc_age_min = int(hc_meta['age'].min())
hc_age_max = int(hc_meta['age'].max())

nan_voxels = np.isnan(Z_full).any(axis=0).sum()
if nan_voxels > 0:
    Z_full = np.nan_to_num(Z_full, nan=0.0)

# Binäre Abweichungsmatrizen
Z_bin  = (np.abs(Z_full) >  DEVIATION_THRESH).astype(float)   # |Z| > 1.96
Z_hypo = (Z_full         < -DEVIATION_THRESH).astype(float)   # Z < -1.96 (Unteraktivierung)

# =============================================================================
# 2. Deviation-Load-Übersicht pro Patient
# =============================================================================
# Zeigt wie viele Voxel jeder Patient signifikant abweicht — Hyper und Hypo getrennt.
# Das ist der robusteste Einzelbefund aus der gesamten Analyse.

dev_any   = Z_bin.mean(axis=1) * 100
dev_hyper = (Z_full >  DEVIATION_THRESH).astype(float).mean(axis=1) * 100
dev_hypo  = Z_hypo.mean(axis=1) * 100

dev_table = mdd_meta[['subject_id', 'age', 'sex']].copy()
dev_table['abweich_gesamt_%'] = dev_any.round(1)
dev_table['hyper_%']          = dev_hyper.round(1)
dev_table['hypo_%']           = dev_hypo.round(1)
dev_table = dev_table.sort_values('abweich_gesamt_%', ascending=False).reset_index(drop=True)

dev_csv = os.path.join(latest_dir, 'results', 'deviation_load_per_patient.csv')
dev_table.to_csv(dev_csv, index=False)

print(f"\n--- Deviation Load pro Patient (Top 15) ---")
print(f"  HC Altersbereich: {hc_age_min}–{hc_age_max} J.  "
      f"│  Gruppe-Mittel: gesamt={dev_any.mean():.1f}%  "
      f"hyper={dev_hyper.mean():.1f}%  hypo={dev_hypo.mean():.1f}%")
print(dev_table.head(15).to_string(index=False))
print(f"  Gespeichert: deviation_load_per_patient.csv")

# Alters-gematchte Subgruppe
am_mask    = (mdd_meta['age'] >= hc_age_min) & (mdd_meta['age'] <= hc_age_max)
am_indices = np.where(am_mask.values)[0]
meta_am    = mdd_meta.iloc[am_indices].reset_index(drop=True)
print(f"\n  MDD im HC-Altersbereich ({hc_age_min}–{hc_age_max} J.): "
      f"{len(am_indices)} / {n_subjects}")

# =============================================================================
# 3. Clustering-Funktion
# =============================================================================

def _n_pca_components(pca, threshold):
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    idx    = np.searchsorted(cumvar, threshold)
    return max(2, min(int(idx) + 1, pca.n_components_))


def run_analysis(Z, meta_df, title, file_prefix):
    """
    Clustert MDD-Patienten anhand ihrer Abweichungsprofile.

    Methoden:
      K-Means, Hierarchical (Ward), GMM  →  auf Multi-Komponenten-PCA
      DBSCAN                             →  auf 2D-PCA (skaliert)
      Jaccard-Hierarchical               →  auf rohen binären Daten (nur für 0/1-Input)

    Die Jaccard-Methode ist für binäre Abweichungskarten die methodisch korrektere
    Alternative zu Euclidean-basierten Verfahren: sie misst nicht wie viele Voxel
    abweichen (Deviation Load), sondern wie viele Voxel *dieselben* Patienten gemeinsam
    abweichen — also räumliche Musterkonsistenz.
    """
    n_sub  = Z.shape[0]
    max_k  = min(MAX_K, n_sub - 1)
    n_pca  = min(PCA_MAX_COMPONENTS, n_sub - 1)
    is_bin = np.all(np.isin(Z, [0.0, 1.0]))   # binäre Eingabe?

    # ── PCA ──────────────────────────────────────────────────────────────────
    pca       = PCA(n_components=n_pca)
    Z_pca_all = pca.fit_transform(Z)
    n_comp    = _n_pca_components(pca, PCA_VAR_THRESHOLD)
    Z_multi   = Z_pca_all[:, :n_comp]
    Z_2d      = Z_pca_all[:, :2]
    var_total = pca.explained_variance_ratio_[:n_comp].sum()
    var1      = pca.explained_variance_ratio_[0]
    var2      = pca.explained_variance_ratio_[1] if n_pca >= 2 else 0.0
    print(f"\n  PCA: {n_comp} Komponenten → {var_total:.1%} Varianz erklärt")

    results    = {}
    km_scores  = {}
    hc_scores  = {}
    gmm_scores = {}

    # ── K-Means ───────────────────────────────────────────────────────────────
    print(f"\n--- K-Means ---")
    for k in range(2, max_k + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Z_multi)
        score  = silhouette_score(Z_multi, labels)
        km_scores[k] = score
        print(f"  K={k}: Silhouette={score:.3f}")
    best_k_km         = max(km_scores, key=km_scores.get)
    results['KMeans'] = KMeans(n_clusters=best_k_km, random_state=42,
                               n_init=10).fit_predict(Z_multi)
    print(f"  → Bestes K={best_k_km}")

    # ── Hierarchical Ward ─────────────────────────────────────────────────────
    print(f"\n--- Hierarchical (Ward) ---")
    for k in range(2, max_k + 1):
        labels = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(Z_multi)
        score  = silhouette_score(Z_multi, labels)
        hc_scores[k] = score
        print(f"  K={k}: Silhouette={score:.3f}")
    best_k_hc              = max(hc_scores, key=hc_scores.get)
    results['Hierarchical'] = AgglomerativeClustering(
        n_clusters=best_k_hc, linkage='ward').fit_predict(Z_multi)
    print(f"  → Bestes K={best_k_hc}")

    # ── DBSCAN (2D-PCA) ───────────────────────────────────────────────────────
    print(f"\n--- DBSCAN (2D-PCA) ---")
    Z_2d_sc                    = StandardScaler().fit_transform(Z_2d)
    best_dbscan, best_db_score = None, -2
    best_db_params             = (None, None)
    best_db_info               = (0, 0)
    for eps in [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]:
        for min_s in [2, 3]:
            lb         = DBSCAN(eps=eps, min_samples=min_s).fit_predict(Z_2d_sc)
            n_cl       = len(set(lb) - {-1})
            n_noise    = (lb == -1).sum()
            if n_cl >= 2 and (lb != -1).sum() > n_cl:
                score = silhouette_score(Z_2d_sc[lb != -1], lb[lb != -1])
                if score > best_db_score:
                    best_db_score  = score
                    best_dbscan    = lb
                    best_db_params = (eps, min_s)
                    best_db_info   = (n_cl, n_noise)
    if best_dbscan is not None:
        results['DBSCAN'] = best_dbscan
        print(f"  → eps={best_db_params[0]}, min_samples={best_db_params[1]}: "
              f"{best_db_info[0]} Cluster, {best_db_info[1]} Noise, "
              f"Silhouette={best_db_score:.3f}")
    else:
        print("  → Keine sinnvollen Cluster gefunden")

    # ── GMM (Multi-PCA, diag) ─────────────────────────────────────────────────
    print(f"\n--- GMM ---")
    for k in range(2, max_k + 1):
        gmm    = GaussianMixture(n_components=k, covariance_type='diag',
                                 random_state=42, n_init=5)
        labels = gmm.fit_predict(Z_multi)
        if len(set(labels)) >= 2:
            score = silhouette_score(Z_multi, labels)
            gmm_scores[k] = score
            print(f"  K={k}: Silhouette={score:.3f}  BIC={gmm.bic(Z_multi):.0f}")
    best_k_gmm = max(gmm_scores, key=gmm_scores.get)
    best_gmm   = GaussianMixture(n_components=best_k_gmm, covariance_type='diag',
                                 random_state=42, n_init=5)
    best_gmm.fit(Z_multi)
    results['GMM'] = best_gmm.predict(Z_multi)
    proba          = best_gmm.predict_proba(Z_multi)
    print(f"  → Bestes K={best_k_gmm}")

    # ── Jaccard-Hierarchical (nur für binäre Eingabe) ─────────────────────────
    # Misst für jedes Patientenpaar den Anteil gemeinsam abweichender Voxel.
    # Robuster als Euclidean für 0/1-Daten: ignoriert load-Unterschiede und
    # fokussiert auf räumliche Musterkonsistenz.
    if is_bin:
        print(f"\n--- Jaccard-Hierarchical (räumliche Musterkonsistenz) ---")
        D_jacc = pairwise_distances(Z, metric='jaccard')
        jac_scores = {}
        for k in range(2, max_k + 1):
            hc     = AgglomerativeClustering(n_clusters=k, linkage='average',
                                             metric='precomputed')
            labels = hc.fit_predict(D_jacc)
            score  = silhouette_score(D_jacc, labels, metric='precomputed')
            jac_scores[k] = score
            print(f"  K={k}: Silhouette={score:.3f}")
        best_k_jac              = max(jac_scores, key=jac_scores.get)
        results['Jaccard-HC']   = AgglomerativeClustering(
            n_clusters=best_k_jac, linkage='average',
            metric='precomputed').fit_predict(D_jacc)
        print(f"  → Bestes K={best_k_jac}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    timestamp   = datetime.now().strftime('%H-%M')
    method_list = list(results.keys())
    n_methods   = len(method_list)
    colors      = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12',
                   '#9b59b6', '#1abc9c', '#e67e22', '#34495e']

    fig = plt.figure(figsize=(6 * (n_methods + 1), 11))
    fig.suptitle(
        f'Clustering — {title}\n'
        f'PCA {n_comp} Komp. ({var_total:.0%} Varianz)  │  '
        f'Scatter: PC1 vs PC2',
        fontsize=11, fontweight='bold')
    gs = gridspec.GridSpec(2, n_methods + 1, figure=fig, hspace=0.4, wspace=0.3)

    score_lookup = {
        'KMeans': km_scores, 'Hierarchical': hc_scores,
        'GMM': gmm_scores,
        'Jaccard-HC': jac_scores if is_bin else {},
    }
    best_k_lookup = {
        'KMeans': best_k_km, 'Hierarchical': best_k_hc,
        'GMM': best_k_gmm,
    }
    if is_bin:
        best_k_lookup['Jaccard-HC'] = best_k_jac

    for col, method in enumerate(method_list):
        ax = fig.add_subplot(gs[0, col])
        sd = score_lookup.get(method, {})
        if sd:
            ax.plot(list(sd.keys()), list(sd.values()), 'o-', color='#2c3e50',
                    linewidth=2, markersize=7)
            ax.axvline(best_k_lookup[method], color='#e74c3c', linestyle='--',
                       label=f'K={best_k_lookup[method]}')
            ax.set_xlabel('K')
            ax.set_ylabel('Silhouette')
            ax.legend(fontsize=8)
        elif method == 'DBSCAN':
            ax.text(0.5, 0.5,
                    f'DBSCAN\neps={best_db_params[0]}\nmin_s={best_db_params[1]}\n'
                    f'{best_db_info[0]} Cluster\n{best_db_info[1]} Noise',
                    ha='center', va='center', transform=ax.transAxes, fontsize=10)
        ax.set_title(method, fontweight='bold')
        ax.grid(alpha=0.3)

    ax_dend = fig.add_subplot(gs[0, n_methods])
    Z_link  = linkage(Z_multi, method='ward')
    dendrogram(Z_link, ax=ax_dend, no_labels=True, color_threshold=0,
               above_threshold_color='#2c3e50')
    ax_dend.axhline(y=Z_link[-(best_k_hc - 1), 2], color='#e74c3c',
                    linestyle='--', label=f'K={best_k_hc}')
    ax_dend.set_title('Dendrogram (Ward)', fontweight='bold')
    ax_dend.set_ylabel('Distanz')
    ax_dend.legend(fontsize=8)

    for col, method in enumerate(method_list):
        ax     = fig.add_subplot(gs[1, col])
        labels = results[method]
        unique = sorted(set(labels))
        for i, lbl in enumerate(unique):
            mask  = labels == lbl
            name  = f'Noise (n={mask.sum()})' if lbl == -1 else f'Cluster {lbl} (n={mask.sum()})'
            color = 'grey' if lbl == -1 else colors[i % len(colors)]
            mrk   = 'x'   if lbl == -1 else 'o'
            kw    = dict(c=color, s=80, marker=mrk, alpha=0.85, label=name)
            if mrk == 'o':
                kw['edgecolors'] = 'white'
                kw['linewidths'] = 0.5
            ax.scatter(Z_2d[mask, 0], Z_2d[mask, 1], **kw)
        ax.set_xlabel(f'PC1 ({var1:.1%})')
        ax.set_ylabel(f'PC2 ({var2:.1%})')
        ax.set_title(method)
        ax.legend(fontsize=7, loc='best')
        ax.grid(alpha=0.3)

    ax_conf  = fig.add_subplot(gs[1, n_methods])
    max_prob = proba.max(axis=1)
    sc = ax_conf.scatter(Z_2d[:, 0], Z_2d[:, 1], c=max_prob,
                         cmap='RdYlGn', s=80, vmin=0.5, vmax=1.0,
                         edgecolors='white', linewidths=0.5)
    plt.colorbar(sc, ax=ax_conf, label='GMM Konfidenz (max P)')
    ax_conf.set_xlabel(f'PC1 ({var1:.1%})')
    ax_conf.set_ylabel(f'PC2 ({var2:.1%})')
    ax_conf.set_title('GMM — Zugehörigkeitskonfidenz')
    ax_conf.grid(alpha=0.3)

    plot_name = f'Clustering_{file_prefix}_{timestamp}.png'
    plt.savefig(os.path.join(plots_dir, plot_name), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nPlot gespeichert: {plot_name}")

    # ── CSV ───────────────────────────────────────────────────────────────────
    out = pd.DataFrame({
        'subject_id': meta_df['subject_id'].values,
        'age':        meta_df['age'].values,
        'sex':        meta_df['sex'].values,
        'PC1':        Z_2d[:, 0],
        'PC2':        Z_2d[:, 1],
    })
    for method, labels in results.items():
        out[f'cluster_{method}'] = labels
    for k in range(best_k_gmm):
        out[f'GMM_prob_cluster{k}'] = proba[:, k]

    csv_name = f'subtype_assignments_{file_prefix}.csv'
    out.to_csv(os.path.join(latest_dir, 'results', csv_name), index=False)

    # ── Zusammenfassung ───────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"  ZUSAMMENFASSUNG — {title}")
    print("=" * 55)
    for method, labels in results.items():
        unique  = sorted(set(labels) - {-1})
        n_noise = (labels == -1).sum()
        sizes   = [f"C{c}:n={(labels==c).sum()}" for c in unique]
        noise_s = f"  Noise:{n_noise}" if n_noise > 0 else ""
        sil     = max(score_lookup.get(method, {0: 0.0}).values()) if method != 'DBSCAN' else best_db_score
        print(f"  {method:<15} K={len(unique)}  Sil={sil:.3f}  {', '.join(sizes)}{noise_s}")
    print(f"\nGespeichert: {csv_name}")
    return out


# =============================================================================
# 4. Die drei sinnvollsten Analysen
# =============================================================================
#
# Aus allen getesteten Ansätzen (8 Analysen) haben sich drei als informativ
# erwiesen:
#
#   A) Binär, alle MDD:       Hauptbefund — zeigt Deviation-Load-Trennung
#   B) Hypo, alle MDD:        Biologisch relevanter — zeigt dass der Hauptbefund
#                             durch Unteraktivierungen (Z < -1.96) getrieben wird
#   C) Binär, alters-gematchte MDD: Kontrollanalyse ohne Extrapolations-Confound
#
# Nicht weiterverfolgt (Begründung):
#   - Z-Score-Analysen: Ausreißer dominieren, kein räumliches Muster erkennbar
#   - Ausreißer-Ausschluss: kein Zugewinn an Struktur, Rest ist Kontinuum
#   - Hyper-Analyse: trennt nur einen Einzelpatienten (D_SSRI_09) ab

analyses = [
    (Z_bin,
     mdd_meta,
     f'Binäre Abweichungen |Z|>{DEVIATION_THRESH} — alle MDD (n={n_subjects})',
     'binary_full'),

    (Z_hypo,
     mdd_meta,
     f'Hypo-Abweichungen Z<-{DEVIATION_THRESH} — alle MDD (n={n_subjects})',
     'hypo_full'),

    (Z_bin[am_indices],
     meta_am,
     f'Binäre Abweichungen — alters-gematchte MDD {hc_age_min}–{hc_age_max} J. (n={len(am_indices)})',
     'binary_agematched'),
]

for i, (Z_in, meta_in, title, prefix) in enumerate(analyses, start=1):
    print(f"\n{'='*55}")
    print(f"  ANALYSE {i} — {title}")
    print(f"{'='*55}")
    if len(meta_in) < MIN_SUBJECTS:
        print(f"  ⚠ Zu wenige Patienten — übersprungen.")
    else:
        run_analysis(Z_in, meta_in, title=title, file_prefix=prefix)
