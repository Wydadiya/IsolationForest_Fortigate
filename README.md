# Détection d'anomalies sur des logs réseau FortiGate (Isolation Forest)

## 1. Objectif du projet
Ce dépôt contient le code développé dans le cadre de mon stage d'été pour l'exploration, le prétraitement et la détection non supervisée d'anomalies réseau à partir de logs de trafic FortiGate (approche par **Isolation Forest** avec validation par injection synthétique et calibration de seuil).

---

## 2. Confidentialité et données exclues
Conformément aux contraintes de confidentialité de l'entreprise d'accueil, **aucune donnée réelle n'est incluse dans ce dépôt** (logs bruts, fichiers intermédiaires `.parquet`/`.csv`/`.xlsx`, matrices `.npy`, rapports générés et scripts contenant des adresses IP en dur sont exclus via `.gitignore`).

Les chemins de lecture/écriture dans les scripts pointent vers l'environnement local d'origine et devront être adaptés si le pipeline est réexécuté sur d'autres données compatibles.

---

## 3. Structure du dépôt

### A. Pipeline principal (`Onyva/`)
C'est le cœur du projet (préparation des sessions, modélisation, validation et évaluation finale) :

1. **Prétraitement & Feature Engineering**
   - `consolidation.py` : consolidation des événements en unité d'observation (sessions).
   - `context.py` : calcul des variables contextuelles temporelles par source.
   - `features.py` : encodage fréquentiel et pipeline de transformation (`sklearn`).
   - `run_pipeline.py` : exécution complète de la préparation (mappings et preprocessing appris uniquement sur le jeu d'entraînement, puis appliqués au test).
   - `split_data.py` : découpage temporel du jeu d'entraînement en `train` (80 %) et `validation` (20 %).

2. **Modélisation, injection synthétique & calibration**
   - `isolation_forest_baseline.py` / `isolation_forest_tuning.py` / `stability_test.py` : modèle baseline Isolation Forest, recherche d'hyperparamètres et tests de stabilité.
   - `injection_design.py`, `injection_candidates.py`, `injection.py`, `injection_synthetique_corrige.py` : génération d'anomalies synthétiques contrôlées pour évaluer la capacité de détection sans labels réels.
   - `evaluate_injection.py`, `evaluate_injectionv2.py`, `evaluer_injections.py` : évaluation des modèles sur les scénarios injectés.
   - `score_distribution_analysis.py`, `threshold_calibration.py`, `calibrate_if300_threshold.py` : analyse des distributions de scores et calibration du seuil sur le jeu de validation.

3. **Évaluation finale & audit**
   - `final_test_traffic2.py` : évaluation du modèle figé et du seuil calibré sur le jeu de test indépendant.
   - `ips_evaluation.py` : comparaison descriptive avec les alertes IPS.
   - `audit_final.py` : audit de cohérence du pipeline.
   - `investigateTraffic2Anomalie.py`, `traffic2HotWindowsAnalysis.py`, `traffic2TemporalAnalysis.py`, `traffic2TemporalAnalysisv2.py` : scripts d'analyse post-détection sur les fenêtres temporelles atypiques.

---

### B. Scripts d'exploration et de préparation (racine et `Traffic_data/`)
Ces scripts ont servi en amont à analyser la structure des exports FortiGate et à valider les choix méthodologiques :
- **Parsing & profilage initial** : `parserGeneral.py`, `profilerTr.py`, `profilerVPN.py`, `analyse_traffic.py`, `Traffic_data/investigate_traffic_exports.py`.
- **Filtrage, choix des données & vérifications** : `file_investigate.py`, `choix_data.py`, `choix_data2.py`, `verify_choix_data.py`, `verify_data.py`, `verify_doute.py`, `filtrage.py`, `profilage_apres_filtrage.py`, `verification_approfondie.py`.
- **Étude des colonnes, `logid`, temps et unité d'observation** : `triage_colonnes_web.py`, `eda_interne_externe.py`, `diagnostic_eventtime.py`, `logid.py`, `logid_analyse.py`, `logid_analyse2.py`, `unite_observation1.py` à `unite_observation4.py`, `v3_unite.py`.

---

## 4. Dépendances principales
- Python 3.x
- `pandas`, `numpy`, `scikit-learn`, `pyarrow`
