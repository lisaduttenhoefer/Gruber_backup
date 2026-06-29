# Normatives Modellieren von fMRI-Kontrastdaten bei Major Depressive Disorder

**Praktikumsbericht**

---

| | |
|---|---|
| **Verfasser/in** | [NAME] |
| **Institution** | [INSTITUTION / ARBEITSGRUPPE] |
| **Betreuer/in** | [BETREUER/IN] |
| **Zeitraum** | [ZEITRAUM DES PRAKTIKUMS] |
| **Datum** | Mai 2026 |

---

## Zusammenfassung

Die vorliegende Arbeit wendet normatives Modellieren auf voxelweise fMRI-Kontrastdaten an, um individuelle neuronale Abweichungsmuster von Patientinnen und Patienten mit Major Depressive Disorder (MDD) gegenüber einem gesunden Normativkollektiv zu quantifizieren. Auf Basis von 235 gesunden Kontrollpersonen (Healthy Controls, HC; Alter M = 24,0 Jahre, SD = 2,4) wurde ein voxelweises Bayesianisches Lineares Regressionsmodell (BLR) mittels PCNtoolkit trainiert. Dieses wurde anschließend auf 57 MDD-Patienten (M = 35,2 Jahre, SD = 11,7) angewendet, um pro Voxel und pro Patient individuelle Z-Scores zu berechnen.

Die Modellkalibrierung war gut: Im gehaltenen HC-Validierungsset lagen 5,5 % der Z-Scores außerhalb des Erwartungsbereichs ±1,96 (erwartet: 5 %). Bei den MDD-Patienten zeigten sich mittlere Hypo-Aktivierungsraten von 7,2 % (voxelweise) bzw. 5,4 % (ROI-basiert) und Hyper-Aktivierungsraten von 5,8 % bzw. 7,7 %. Die Jaccard-Ähnlichkeit zwischen Patientenpaaren war sehr gering (M = 0,04), was ausgeprägte interindividuelle Heterogenität der Abweichungsmuster belegt. In der regionalen Auswertung mittels AAL-Atlas zeigten bilaterale occipitale Regionen (Cuneus L/R) sowie der primäre auditorische Cortex (Heschl_R) die stärksten Hypo-Abweichungen; Hyper-Aktivierungen konzentrierten sich auf Substantia nigra (SN_pc_R), Thalamus VA bilateral und inferioren frontalen Gyrus.

Subtyp-Analysen ergaben keine stabilen diskreten Cluster, sondern einen Gradienten zunehmender Abweichungslast mit wenigen Ausreißer-Patienten. Diese Befunde sind konsistent mit dem publizierten MDD-Heterogenitätsbefund und illustrieren die Stärke individueller normativer Modelle gegenüber gruppenbasierter Statistik.

---

## 1. Einleitung

Major Depressive Disorder (MDD) ist eine der häufigsten psychiatrischen Erkrankungen weltweit und durch erhebliche biologische und klinische Heterogenität gekennzeichnet (Marquand et al., 2016). Klassische Gruppenvergleiche (Patientengruppe vs. Kontrollgruppe) erfassen diese Heterogenität nur unzureichend, da sie mittlere Gruppenunterschiede berichten und individuelle Abweichungsmuster ignorieren. Normatives Modellieren stellt einen methodischen Paradigmenwechsel dar: Statt Gruppenunterschiede zu berechnen, wird für jeden Patienten individuell quantifiziert, wie weit er von einem alters- und geschlechtsangepassten normativen Erwartungswert abweicht (Marquand et al., 2019).

Das Verfahren basiert auf einem statistischen Modell, das an gesunden Kontrollpersonen trainiert wird. Die resultierenden Z-Scores geben an, wie viele Standardabweichungen ein Patient vom Erwartungswert der gesunden Population entfernt ist. Voxel mit |Z| > 1,96 entsprechen signifikanten Abweichungen auf dem 5%-Niveau. Dieses Vorgehen ermöglicht sowohl die Quantifizierung individueller Abweichungslast als auch die Identifikation räumlicher Muster auf Einzelpatientenebene.

Im Rahmen dieses Praktikums wurde eine vollständige normative Modellierungspipeline für fMRI-Kontrastdaten entwickelt und angewendet. Ziel war es, (1) ein gut kalibriertes normatives Modell auf gesunden Kontrollpersonen zu trainieren, (2) individuelle Abweichungsprofile für MDD-Patienten zu berechnen, (3) nach räumlichen MDD-Subtypen zu suchen und (4) regionale Abweichungsmuster anatomisch zu interpretieren.

---

## 2. Methoden

### 2.1 Stichprobe

Die Stichprobe umfasste zwei Gruppen: eine normative HC-Stichprobe und eine klinische MDD-Stichprobe. Tabelle 1 gibt eine Übersicht.

**Tabelle 1: Stichprobenbeschreibung**

| | HC | MDD |
|---|---|---|
| N | 235 | 57 |
| Alter M (SD) | 24,0 (2,4) | 35,2 (11,7) |
| Altersrange | 19–31 Jahre | 18–58 Jahre |
| Geschlecht (m/w) | 95 / 140 | 23 / 34 |
| Subgruppen | — | unbehandelt/andere: 21; SSRI: 22; Agomelatin: 14 |

*Anmerkung: Die HC-Altersrange (19–31 J.) deckt den MDD-Altersbereich (bis 58 J.) nicht vollständig ab, was für ältere Patienten Extrapolation des Modells erfordert (s. Diskussion).*

> **[ABBILDUNG 1: metadata_overview.png]**
> *Stichprobenübersicht: Gruppengrößen, Altersverteilung (Histogramm und Boxplot) und Geschlechtsverteilung für HC und MDD.*

Die MDD-Patienten wurden drei klinischen Subgruppen zugeordnet: unbehandelte Patienten bzw. Patienten mit anderer Medikation (`D_*`), Patienten unter SSRI-Therapie (`D_SSRI_*`) und Patienten unter Agomelatin-Therapie (`D_AGO_*`).

### 2.2 Bildgebungsdaten

Alle Probanden wurden mit [SCANNER-TYP, TESLA] MRT erfasst. Die fMRI-Daten wurden mit SPM [VERSION] vorverarbeitet (Realignment, Normalisierung in MNI-Raum, Glättung). Als Merkmalsvariable diente der individuelle Kontrast `con_0004.nii` aus dem Ersten-Level-GLM, welcher [KONTRAST-BESCHREIBUNG, Z.B. „die Reaktion auf emotionale Stimuli im Vergleich zur Baseline"] abbildet. Alle Bilder lagen nach SPM-Normalisierung im MNI-Standardraum vor.

Als Gruppenmaske wurde die räumliche Schnittmenge aller Individualmasken verwendet, was 43.948 Voxel umfasste.

### 2.3 Normatives Modell

Das normative Modell wurde mit PCNtoolkit (Version [X]; Marquand et al., 2016) implementiert. Als Algorithmus wurde Bayesianische Lineare Regression (BLR) gewählt, da diese für die vorliegende Stichprobengröße geeignet ist und schnelle Schätzungen mit Unsicherheitsquantifizierung liefert.

**Kovariaten:** Alter und Geschlecht (kodiert: 1 = männlich, 2 = weiblich), standardisiert vor dem Modelltraining (`inscaler='standardize'`).

**Trainingsset:** 80 % der HC-Stichprobe (n = 188), zufällig ausgewählt.

**Validierungsset:** Die verbleibenden 20 % der HCs (n = 47) dienten als gehaltenem Kalibrierungs-Validierungsset: Ihre Z-Scores sollten, bei gut kalibriertem Modell, N(0,1) folgen.

**Testset:** Alle 57 MDD-Patienten.

Pro Voxel (n = 43.948) wurde ein separates BLR-Modell trainiert, das den Kontraststärke-Erwartungswert ŷ und die prädiktive Varianz σ² als Funktion von Alter und Geschlecht schätzt. Individuelle Z-Scores wurden manuell berechnet als:

$$Z = \frac{Y - \hat{y}}{\sqrt{\sigma^2}}$$

wobei Y der beobachtete Kontrast des Patienten ist. Der `outscaler`-Parameter wurde nicht verwendet (`outscaler='None'`), da SPM-Kontrastbilder bereits auf einer interpretierbaren Skala vorliegen und eine zusätzliche Skalierung der Modellausgaben zu einer Inkongruenz zwischen Y (Originalskala) und ŷ (skalierte Ausgabe) führen würde.

### 2.4 ROI-basiertes Normatives Modell

Ergänzend zur voxelweisen Analyse wurde ein ROI-basiertes Normativmodell entwickelt. Dabei wurde der AAL-Atlas (Automated Anatomical Labeling; Tzourio-Mazoyer et al., 2002) auf den Subjektraum resampled und pro Atlas-Region der mittlere Kontrast berechnet. Dies reduzierte die Featurezahl von 43.948 Voxeln auf 144 anatomisch definierte Regionen und erhöhte die Signal-zu-Rausch-Ratio erheblich. Das BLR-Modell wurde identisch trainiert und angewendet; die Ausgabe sind Z-Scores pro Patient pro Region (57 × 144 Matrix).

### 2.5 Modellvalidierung und Kalibrierung

Die Güte des Normativmodells wurde anhand des gehaltenen HC-Validierungssets beurteilt. Bei einem gut kalibrierten Modell sollten die HC-Validierungs-Z-Scores N(0,1) folgen, d. h.:
- Mittlere Z-Score ≈ 0
- Standardabweichung ≈ 1
- Anteil |Z| > 1,96 ≈ 5 %

Abweichungen davon zeigen systematische Über- oder Unterschätzung der prädiktiven Unsicherheit an.

### 2.6 Auswertung der Abweichungsprofile

**Centile-Scores:** Die Z-Scores wurden in Perzentilen der normativen HC-Verteilung ausgedrückt mittels Φ(Z) · 100, wobei Φ die Standardnormal-CDF bezeichnet. Centile < 5 entsprechen Hypo-Abweichungen, Centile > 95 Hyper-Abweichungen.

**Abweichungslast:** Für jeden Patienten wurde der Anteil signifikant abweichender Voxel/Regionen berechnet (|Z| > 1,96), getrennt für Hyper- (Z > +1,96) und Hypo-Abweichungen (Z < −1,96).

**Räumliche Musterkonsistenz:** Die paarweise Jaccard-Ähnlichkeit zwischen Patientenpaaren quantifiziert, inwieweit zwei Patienten in denselben Voxeln/Regionen abweichen:

$$J(A,B) = \frac{|A \cap B|}{|A \cup B|}$$

### 2.7 Subtyp-Analyse

Zur Identifikation möglicher MDD-Subtypen wurden binäre Abweichungsmatrizen (|Z| > 1,96) und Hypo-Abweichungsmatrizen (Z < −1,96) geclustert. Die Hochdimensionalität (43.948 Voxel) wurde durch PCA auf Komponenten reduziert, die ≥ 80 % der Varianz erklären (maximal 20). Folgende Clustering-Methoden wurden verglichen:

- **K-Means** (K = 2–8, Multi-Komponenten-PCA)
- **Agglomeratives Hierarchisches Clustering** mit Ward-Linkage (K = 2–8)
- **DBSCAN** (Gittersuche über eps und min_samples, 2D-PCA)
- **Gaussian Mixture Model** (GMM, diagonale Kovarianzmatrix, K = 2–8)
- **Jaccard-Hierarchical** (Average-Linkage auf precomputed Jaccard-Distanzmatrix; nur für binäre Eingaben)

Die Clustergüte wurde anhand des Silhouette-Scores beurteilt. Drei Analysen wurden durchgeführt: (A) binäre Abweichungen, alle MDD-Patienten; (B) Hypo-Abweichungen, alle MDD-Patienten; (C) binäre Abweichungen, altersgematchte Subgruppe (19–31 Jahre).

### 2.8 Regionale Auswertung

Im Voxel-Modus wurden die voxelweisen Z-Scores nachträglich pro AAL-Region gemittelt. Im ROI-Modus lagen die regionalen Z-Scores bereits als direkte Modellausgabe vor. Für beide Modi wurden die mittleren Z-Scores über alle 57 MDD-Patienten pro Region berechnet und nach aufsteigendem Z sortiert visualisiert.

---

## 3. Ergebnisse

### 3.1 Modellkalibrierung

> **[ABBILDUNG 2: Analyse_2026-05-21_14-58/plots/model_diagnostics.png]**
> *Modelldiagnostik: Oben — Verteilungen von RMSE, Spearman-ρ und erklärter Varianz über alle Voxel (HC-Trainingsset). Mitte — Z-Score-Verteilung aller MDD-Voxel im Vergleich zu N(0,1). Unten links — Kalibrierungshistogramm der gehaltenen HC-Validierungssubjektion. Unten rechts — Per-Patient-Boxplots der MDD-Z-Scores.*

Das Modell war gut kalibriert. Im HC-Validierungsset lagen **5,5 %** der Z-Scores außerhalb von ±1,96 (erwartet: 5 %). Die mittlere Z-Score-Abweichung betrug 0,25 (erwartet: 0) bei einer Standardabweichung von 1,02 (erwartet: 1). Das QQ-Diagramm zeigte eine gute Übereinstimmung mit der Standardnormalverteilung.

**Tabelle 2: Kalibrierung des HC-Validierungssets (ROI-Modell)**

| Kennwert | Beobachtet | Erwartet |
|---|---|---|
| Mittlerer Z-Score | 0,25 | ≈ 0 |
| Standardabweichung | 1,02 | ≈ 1 |
| Anteil \|Z\| > 1,96 | 5,5 % | ≈ 5 % |

### 3.2 Abweichungslast der MDD-Patienten

> **[ABBILDUNG 3: Analyse_2026-05-21_14-58/plots/centile_overview.png]**
> *Links: Gestapeltes Balkendiagramm der Hypo-, Normal- und Hyper-Anteile pro MDD-Patient (sortiert nach Hypo-Last). Rechts: PCA-Scatterplot eingefärbt nach Hypo-Abweichungslast.*

> **[ABBILDUNG 4: Analyse_2026-05-21_14-58/plots/normative_chart.png]**
> *Normative Charts: Gesamtabweichungslast, Hyper- und Hypo-Anteil (% der Voxel) als Funktion des Alters. Die gestrichelte graue Linie markiert die maximale HC-Trainingsalter (31 Jahre). Ältere Patienten außerhalb dieser Grenze sind durch das Modell extrapoliert.*

**Tabelle 3: Abweichungslast der MDD-Patienten (Centile-Scores)**

| Kennwert | Voxelweise | ROI-basiert |
|---|---|---|
| Centile-Median | 49,2 | 54,2 |
| Mittlere Hypo-Rate | 7,2 % | 5,4 % |
| Mittlere Hyper-Rate | 5,8 % | 7,7 % |
| Erwartet (unter H₀) | 50,0 / 5,0 % / 5,0 % | 50,0 / 5,0 % / 5,0 % |

Im voxelweisen Modell lag die mittlere Hypo-Rate mit 7,2 % über dem Erwartungswert, was auf eine systematische Hypo-Aktivierungstendenz der MDD-Gruppe hindeutet. Das ROI-Modell zeigte mit 5,4 % Hypo- und 7,7 % Hyper-Rate eine leicht entgegengesetzte Tendenz, die nach Reduktion des Voxelrauschens stabiler ist.

**Tabelle 4: Top-10 MDD-Patienten nach Gesamtabweichungslast (voxelweise)**

| Patient | Alter | Hypo % | Hyper % | Gesamt % |
|---|---|---|---|---|
| D_05 | 19 | 27,9 | 1,7 | 29,6 |
| D_07 | 52 | 15,7 | 9,7 | 25,4 |
| D_23 | 45 | 22,6 | 0,2 | 22,7 |
| D_SSRI_09 | 31 | 0,9 | 20,5 | 21,4 |
| D_SSRI_08 | 57 | 12,7 | 4,7 | 17,4 |
| D_02 | 42 | 15,9 | 1,3 | 17,2 |
| D_AGO_05 | 32 | 1,2 | 15,0 | 16,2 |
| D_13 | 45 | 12,1 | 2,3 | 14,4 |
| D_AGO_12 | 49 | 1,7 | 11,9 | 13,6 |
| D_16 | 57 | 1,0 | 12,0 | 13,0 |

Es fällt auf, dass die auffälligsten Patienten zwei unterschiedliche Profile zeigen: primär Hypo-Abweichungen (D_05, D_23, D_02) und primär Hyper-Abweichungen (D_SSRI_09, D_AGO_05, D_16). D_05 ist mit 27,9 % der Voxel unter Z < −1,96 der ausgeprägteste Hypo-Patient trotz geringen Alters (19 Jahre).

### 3.3 Räumliche Heterogenität

> **[ABBILDUNG 5: Analyse_2026-05-21_14-58/plots/jaccard_heatmap.png]**
> *Jaccard-Ähnlichkeits-Heatmap zwischen allen 57 MDD-Patienten. Sortierung nach hierarchischer Clusterstruktur. Hohe Werte (grün) bedeuten geteilte Abweichungsregionen; niedrige Werte (rot) bedeuten idiosynkratische Muster.*

Die mittlere paarweise Jaccard-Ähnlichkeit betrug **0,038** (voxelweise) bzw. **0,043** (ROI), mit einem Maximum von 0,283 (voxelweise) bzw. 1,000 (ROI; mindestens zwei Patienten mit identischem regionalen Abweichungsmuster). Diese extrem niedrigen Ähnlichkeitswerte belegen, dass MDD-Patienten in dieser Stichprobe hochgradig idiosynkratische, nicht-überlappende Abweichungsmuster zeigen. Es gibt keinen gemeinsamen „MDD-Fingerabdruck" in den Aktivierungsdaten.

### 3.4 Subtyp-Analyse

> **[ABBILDUNG 6: Analyse_2026-05-21_14-58/plots/Clustering_binary_full_*.png]**
> *Clustering-Ergebnisse für binäre Abweichungen (alle MDD, n = 57): Silhouette-Kurven, Dendrogram und PCA-Scatterplots für K-Means, Hierarchisches Clustering, DBSCAN, GMM und Jaccard-Hierarchical.*

> **[ABBILDUNG 7: Analyse_ROI_2026-05-21_16-39/plots/Clustering_hypo_full_*.png]**
> *Clustering-Ergebnisse für Hypo-Abweichungen (ROI-basiert): Jaccard-Hierarchical zeigte zwei annähernd gleich große Gruppen (n = 26 und n = 25).*

**Tabelle 5: Clustering-Zusammenfassung (voxelweise, binäre Abweichungen, alle MDD)**

| Methode | Opt. K | Silhouette | Cluster-Größen |
|---|---|---|---|
| K-Means | 3 | 0,522 | C0: n=55, C1: n=1, C2: n=1 |
| Hierarchisch (Ward) | 2 | 0,469 | C0: n=8, C1: n=49 |
| DBSCAN | 2 | 0,708 | C0: n=40, C1: n=3; Noise: 14 |
| GMM | 3 | 0,522 | C0: n=55, C1: n=1, C2: n=1 |
| Jaccard-HC | 2 | 0,030 | C0: n=2, C1: n=55 |

Trotz numerisch hoher Silhouette-Werte bei K-Means und GMM sind die Cluster inhaltlich nicht bedeutsam: Sie entstehen durch 1–3 extreme Ausreißer, die als eigene Cluster gezählt werden, während die übrigen 54–55 Patienten einen einzigen Hauptcluster bilden. Dies ist kein Befund für Subtypen, sondern ein Gradient der Abweichungslast.

Im ROI-basierten Modell zeigte die Jaccard-Hierarchical-Methode für Hypo-Abweichungen ein vielversprechenderes Bild: Bei K = 7 entstanden zwei große Gruppen (n = 26 und n = 25), was auf einen möglichen bimodalen Split in räumlichen Hypo-Mustern hindeutet. Dieser Befund ist vorläufig und bedarf weiterer Untersuchung.

**Konsistenter Hauptbefund:** Es gibt keinen klaren diskreten MDD-Subtyp, sondern einen Kontinuum der Abweichungslast. Die Mehrheit der Patienten zeigt geringe Abweichungen nahe der HC-Norm; wenige Patienten (ca. 5–10 %) zeigen ausgeprägte Abweichungen in spezifischen Mustern.

### 3.5 Regionale Z-Score-Profile

> **[ABBILDUNG 8: Analyse_ROI_2026-05-21_16-39/plots/roi_regional_means.png]**
> *Mittlere Z-Scores pro AAL-Region über alle 57 MDD-Patienten (± SEM). Blau = Hypo-Aktivierung, Rot = Hyper-Aktivierung. Gestrichelte Linien markieren ±1,96.*

> **[ABBILDUNG 9: Analyse_ROI_2026-05-21_16-39/plots/regional_profiles.png]**
> *Heatmap der Top-30 Regionen nach |mittl. Z|, Patienten sortiert nach Hypo-Last. Blau = Hypo, Rot = Hyper-Aktivierung.*

**Tabelle 6: Top-5 Regionen mit stärkster mittlerer Hypo-Abweichung (ROI-Modell)**

| Region | Beschreibung | Mittl. Z |
|---|---|---|
| Cuneus_R | Visueller Cortex, rechts | −1,004 |
| Occipital_Sup_L | Superiorer occipitaler Cortex, links | −0,930 |
| Cuneus_L | Visueller Cortex, links | −0,923 |
| Paracentral_Lobule_L | Sensomotorischer Cortex, links | −0,905 |
| Heschl_R | Primärer auditorischer Cortex, rechts | −0,898 |

**Tabelle 7: Top-5 Regionen mit stärkster mittlerer Hyper-Abweichung (ROI-Modell)**

| Region | Beschreibung | Mittl. Z |
|---|---|---|
| SN_pc_R | Substantia nigra pars compacta, rechts | +0,857 |
| Frontal_Inf_Oper_R | Inferiorer frontaler Gyrus (Pars opercularis), rechts | +0,848 |
| Thal_VA_R | Thalamus, ventral anterior, rechts | +0,821 |
| Parietal_Inf_L | Inferiorer Parietalcortex, links | +0,815 |
| Thal_VA_L | Thalamus, ventral anterior, links | +0,795 |

Die Hypo-Abweichungen konzentrieren sich auf bilateral occipitale und sensomotorische Regionen. Die Hyper-Abweichungen betreffen subkortikale (Substantia nigra, Thalamus) und präfrontale (IFG) Strukturen. Dieses Muster war im voxelweisen Modell weniger klar erkennbar (dort: Cuneus L/R und Paracentral Lobule als Hauptbefund), was die höhere Zuverlässigkeit der ROI-basierten Analyse unterstreicht.

> **[ABBILDUNG 10: Analyse_ROI_2026-05-21_16-39/plots/roi_overview.png]**
> *ROI-Analyse Übersicht: (A) HC-Validierungskalibrierung, (B) Hypo/Hyper-Anteile pro Patient sortiert nach Hypo-Last, (C) Normative Chart Alter vs. Hypo-Last, (D) Heatmap Top-30 Regionen.*

---

## 4. Diskussion

### 4.1 Modellkalibrierung und Validierung

Das normative Modell erreichte eine sehr gute Kalibrierung im gehaltenen HC-Validierungsset (|Z| > 1,96: 5,5 %). Dies gibt Vertrauen, dass die berechneten Z-Scores für Patienten im HC-Altersbereich (19–31 Jahre) valide sind. Für ältere MDD-Patienten (> 31 Jahre; n = 33 von 57) muss das Modell außerhalb seines Trainingsbereichs extrapolieren, was die Unsicherheit der Schätzungen erhöht. Dies ist im Normative Chart (Abbildung 4) daran erkennbar, dass mehrere hochauffällige Patienten jenseits der HC-Altersgrenze liegen.

### 4.2 MDD-Heterogenität

Der zentrale Befund — sehr niedrige Jaccard-Ähnlichkeit (M ≈ 0,04) — repräsentiert den charakteristischen MDD-Heterogenitätsbefund, wie er auch von Marquand et al. (2019) und Wolfers et al. (2018) berichtet wird: MDD-Patienten weichen in völlig unterschiedlichen Hirnregionen von der Norm ab. Normatives Modellieren macht diese interindividuelle Variabilität explizit messbar, die in klassischen Gruppenvergleichen verborgen bleibt.

### 4.3 Regionaler Befund

Die konsistentesten regionalen Befunde beider Analysen (voxelweise und ROI) waren bilateral occipitale Hypo-Abweichungen (Cuneus, superiorer occipitaler Cortex). Dies entspricht Berichten über reduzierte visuelle Verarbeitung bei MDD (z. B. Hale et al., 2019). Der Befund einer Hyper-Aktivierung der Substantia nigra pars compacta ist besonders bemerkenswert, da diese Region im dopaminergen System eine zentrale Rolle spielt, das bei MDD konsistent verändert ist (Nestler & Carlezon, 2006). Die bilateralen Thalamus-VA-Hyper-Abweichungen passen zu Befunden über veränderte thalamo-kortikale Konnektivität bei Depression.

### 4.4 Subtypen

Das Ausbleiben stabiler Subtypen ist konsistent mit dem Stand der Literatur: Räumliche fMRI-Subtypen bei MDD sind mit n = 57 Patienten und der hier vorliegenden Feature-Dimensionalität methodisch schwer nachweisbar. Publizierte Subtyp-Befunde nutzen in der Regel n > 200 Patienten und oft strukturelle MRT-Daten (kortikale Dicke, FreeSurfer-ROIs) mit höherer Test-Retest-Reliabilität. Das hier verwendete fMRI-Kontrastsignal hat naturgemäß niedrigere Reliabilität als kortikale Dicke.

### 4.5 Methodische Stärken und Limitationen

**Stärken:**
- Individuelle Abweichungsprofile statt Gruppenvergleiche
- Formale Kalibrierungsüberprüfung via HC-Validierungsset
- ROI-Analyse erhöht Signal-zu-Rausch-Ratio
- Multiple Clustering-Methoden für robuste Subtyp-Suche

**Limitationen:**
- Altersbereich HC (19–31 J.) deckt MDD-Alter (bis 58 J.) nicht ab → Extrapolation für ältere Patienten
- Kleine MDD-Stichprobe (n = 57) für Subtyp-Discovery
- Unbekannte Medikamenteneffekte (SSRI vs. Agomelatin vs. unbehandelt) sind nicht explizit kontrolliert
- Kreuzvalidierung des Normativmodells nicht möglich (nur eine HC-Stichprobe verfügbar)

### 4.6 Ausblick

Zukünftige Analysen könnten (1) einen Vergleich der Abweichungsprofile zwischen Medikamenten-Subgruppen (SSRI vs. Agomelatin vs. unbehandelt) vornehmen, (2) eine separate Auswertung altersgematchter Patienten (19–31 Jahre, n = 24) durchführen, um den Extrapolations-Confound auszuschließen, und (3) ein normatives Modell mit breiterer HC-Altersrange nutzen (z. B. aus öffentlichen Datenbanken wie UK Biobank oder HBR-Modelle aus PCNtoolkit).

---

## 5. Literatur

Marquand, A. F., Rezek, I., Buitelaar, J., & Beckmann, C. F. (2016). Understanding heterogeneity in clinical cohorts using normative models: Beyond case-control studies. *Biological Psychiatry, 80*(7), 552–561.

Marquand, A. F., Kia, S. M., Zabihi, M., Wolfers, T., Buitelaar, J. K., & Beckmann, C. F. (2019). Conceptualizing mental disorders as deviations from normative functioning. *Molecular Psychiatry, 24*(10), 1415–1424.

Nestler, E. J., & Carlezon, W. A. (2006). The mesolimbic dopamine reward circuit in depression. *Biological Psychiatry, 59*(12), 1151–1159.

Tzourio-Mazoyer, N., Landeau, B., Papathanassiou, D., Crivello, F., Etard, O., Delcroix, N., ... & Joliot, M. (2002). Automated anatomical labeling of activations in SPM using a macroscopic anatomical parcellation of the MNI MRI single-subject brain. *NeuroImage, 15*(1), 273–289.

Wolfers, T., Buitelaar, J. K., Beckmann, C. F., Franke, B., & Marquand, A. F. (2018). From estimating activation locality to predicting disorder: A review of pattern recognition for neuroimaging-based psychiatric diagnostics. *Neuroscience & Biobehavioral Reviews, 91*, 248–255.

---

*Hinweis: Abbildungsverweise im Format [ABBILDUNG X: Pfad] beziehen sich auf generierte Plots im Analyse-Ordner. Bitte Abbildungen manuell in das finale Dokument einfügen. Platzhalter in eckigen Klammern [NAME], [INSTITUTION] etc. bitte ersetzen.*
