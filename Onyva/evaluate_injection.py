
"""
========================================================================
EVALUATION DU BENCHMARK D'INJECTION SYNTHETIQUE
========================================================================

OBJECTIF
--------
Comparer les deux finalistes Isolation Forest sur les 12 benchmarks
synthétiques construits à partir de la VALIDATION.

FINALISTES
----------
1. IF_200_1024_1.0
   n_estimators=200
   max_samples=1024
   max_features=1.0

2. IF_300_256_1.0
   n_estimators=300
   max_samples=256
   max_features=1.0

PROTOCOLE
---------
- X_train uniquement pour entraîner les modèles
- X_val original NON utilisé pour le tuning ici
- X_test NON chargé
- 4 scénarios
- 3 sévérités
- 12 jeux synthétiques
- labels synthétiques = vérité terrain de l'injection uniquement

METRIQUES
---------
- ROC-AUC
- PR-AUC
- Precision
- Recall
- F1
- Detection Rate

IMPORTANT
---------
Isolation Forest :
    decision_function élevé  = plus normal
    decision_function faible  = plus anomal

Pour les métriques AUC, on utilise donc :
    anomaly_score = -decision_function()

Pour predict :
    -1 = anomalie
    +1 = normal

SORTIES
-------
data_filtered/injection/evaluation_results.csv
data_filtered/injection/evaluation_summary.csv
data_filtered/injection/evaluation_by_scenario.csv
data_filtered/injection/evaluation_by_severity.csv
data_filtered/injection/evaluation_models_comparison.csv
data_filtered/injection/evaluation_summary.json

X_test n'est jamais chargé.
========================================================================
"""

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ======================================================================
# 0. CONFIGURATION
# ======================================================================

BASE_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
)

DATA_DIR = BASE_DIR / "data_filtered"
SPLITS_DIR = DATA_DIR / "splits"
INJECTION_DIR = DATA_DIR / "injection"


# ----------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------

X_TRAIN_PATH = SPLITS_DIR / "X_train.npy"


# ----------------------------------------------------------------------
# Configurations finalistes
# ----------------------------------------------------------------------

MODELS = {
    "IF_200_1024_1.0": {
        "n_estimators": 200,
        "max_samples": 1024,
        "max_features": 1.0,
    },

    "IF_300_256_1.0": {
        "n_estimators": 300,
        "max_samples": 256,
        "max_features": 1.0,
    },
}


# ----------------------------------------------------------------------
# Scénarios
# ----------------------------------------------------------------------

SCENARIOS = [
    "SCAN_RECONNAISSANCE",
    "BURST_ACTIVITE",
    "VOLUME_ANORMAL",
    "UPLOAD_EXFILTRATION_LIKE",
]

SEVERITIES = [
    "LOW",
    "MEDIUM",
    "HIGH",
]


# ----------------------------------------------------------------------
# Sorties
# ----------------------------------------------------------------------

RESULTS_PATH = (
    INJECTION_DIR / "evaluation_results.csv"
)

SUMMARY_PATH = (
    INJECTION_DIR / "evaluation_summary.csv"
)

SCENARIO_PATH = (
    INJECTION_DIR / "evaluation_by_scenario.csv"
)

SEVERITY_PATH = (
    INJECTION_DIR / "evaluation_by_severity.csv"
)

MODEL_COMPARISON_PATH = (
    INJECTION_DIR / "evaluation_models_comparison.csv"
)

JSON_PATH = (
    INJECTION_DIR / "evaluation_summary.json"
)


# ======================================================================
# 1. UTILITAIRES
# ======================================================================

def find_injection_file(
    scenario,
    severity,
    kind,
):
    """
    Recherche flexible du fichier correspondant.

    On accepte plusieurs conventions de nommage pour éviter de dépendre
    d'un seul nom exact généré par injection.py.
    """

    candidates = []

    if kind == "X":
        patterns = [
            f"X_{scenario}_{severity}.npy",
            f"X_{scenario.lower()}_{severity.lower()}.npy",
            f"*{scenario}*{severity}*.npy",
        ]

    elif kind == "Y":
        patterns = [
            f"y_{scenario}_{severity}.npy",
            f"Y_{scenario}_{severity}.npy",
            f"labels_{scenario}_{severity}.npy",
            f"labels_{scenario.lower()}_{severity.lower()}.npy",
            f"*y*{scenario}*{severity}*.npy",
            f"*label*{scenario}*{severity}*.npy",
        ]

    else:
        raise ValueError("kind doit être X ou Y")

    for pattern in patterns:

        matches = list(
            INJECTION_DIR.glob(pattern)
        )

        if matches:
            candidates.extend(matches)

    # Suppression des doublons
    candidates = list(dict.fromkeys(candidates))

    if not candidates:
        return None

    # Si plusieurs fichiers correspondent, prendre le nom le plus précis.
    candidates.sort(
        key=lambda p: len(p.name)
    )

    return candidates[0]


def load_dataset(
    scenario,
    severity,
):
    """
    Charge X synthétique + labels synthétiques.
    """

    x_path = find_injection_file(
        scenario,
        severity,
        "X",
    )

    y_path = find_injection_file(
        scenario,
        severity,
        "Y",
    )

    if x_path is None:
        raise FileNotFoundError(
            f"Impossible de trouver X pour "
            f"{scenario} / {severity}"
        )

    if y_path is None:
        raise FileNotFoundError(
            f"Impossible de trouver les labels pour "
            f"{scenario} / {severity}"
        )

    X = np.load(x_path)
    y = np.load(y_path)

    return X, y, x_path, y_path


def evaluate_predictions(
    y_true,
    anomaly_scores,
    predictions,
):
    """
    Calcule les métriques.

    anomaly_scores :
        score élevé = plus anomal

    predictions :
        -1 = anomalie
        +1 = normal
    """

    y_pred = (
        predictions == -1
    ).astype(int)

    # --------------------------------------------------------------
    # AUC
    # --------------------------------------------------------------

    if len(np.unique(y_true)) >= 2:

        roc_auc = roc_auc_score(
            y_true,
            anomaly_scores,
        )

        pr_auc = average_precision_score(
            y_true,
            anomaly_scores,
        )

    else:

        roc_auc = np.nan
        pr_auc = np.nan

    # --------------------------------------------------------------
    # Classification
    # --------------------------------------------------------------

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    # --------------------------------------------------------------
    # Matrice de confusion
    # --------------------------------------------------------------

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    detection_rate = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "detection_rate": float(detection_rate),
        "false_positive_rate": float(false_positive_rate),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ======================================================================
# 2. VERIFICATION DES FICHIERS
# ======================================================================

print("=" * 78)
print("EVALUATION DU BENCHMARK D'INJECTION SYNTHETIQUE")
print("=" * 78)

print(
    """
PROTOCOLE :
- X_train utilisé pour entraîner les modèles
- X_test NON chargé
- X_val original NON chargé
- 2 finalistes
- 4 scénarios
- 3 niveaux de sévérité
- 12 benchmarks synthétiques
"""
)


if not X_TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"X_train introuvable : {X_TRAIN_PATH}"
    )

if not INJECTION_DIR.exists():
    raise FileNotFoundError(
        f"Dossier injection introuvable : {INJECTION_DIR}"
    )

print(
    f"[OK] X_train.npy : {X_TRAIN_PATH}"
)

print(
    f"[OK] Dossier injection : {INJECTION_DIR}"
)


# ======================================================================
# 3. CHARGEMENT DU TRAIN
# ======================================================================

print("\n" + "=" * 78)
print("1. CHARGEMENT DU TRAIN")
print("=" * 78)

X_train = np.load(X_TRAIN_PATH)

print(
    f"X_train : {X_train.shape}"
)

if X_train.ndim != 2:
    raise ValueError(
        "X_train doit être une matrice 2D."
    )

if not np.isfinite(X_train).all():
    raise ValueError(
        "X_train contient NaN ou Inf."
    )

print(
    "[OK] X_train sans NaN/Inf"
)

print(
    "[OK] X_test NON chargé"
)


# ======================================================================
# 4. VERIFICATION DES 12 DATASETS
# ======================================================================

print("\n" + "=" * 78)
print("2. VERIFICATION DES 12 BENCHMARKS")
print("=" * 78)

datasets = {}

for scenario in SCENARIOS:

    print(
        f"\n[{scenario}]"
    )

    for severity in SEVERITIES:

        X, y, x_path, y_path = load_dataset(
            scenario,
            severity,
        )

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X/y non alignés : "
                f"{scenario}/{severity} : "
                f"X={X.shape[0]}, y={y.shape[0]}"
            )

        if X.shape[1] != X_train.shape[1]:
            raise ValueError(
                f"Nombre de features incorrect : "
                f"{scenario}/{severity} : "
                f"X={X.shape[1]}, "
                f"Train={X_train.shape[1]}"
            )

        if not np.isfinite(X).all():
            raise ValueError(
                f"NaN/Inf dans "
                f"{scenario}/{severity}"
            )

        unique_labels = np.unique(y)

        if not set(unique_labels).issubset({0, 1}):
            raise ValueError(
                f"Labels inattendus dans "
                f"{scenario}/{severity} : "
                f"{unique_labels}"
            )

        n_anomalies = int(
            (y == 1).sum()
        )

        n_normal = int(
            (y == 0).sum()
        )

        datasets[
            (scenario, severity)
        ] = {
            "X": X,
            "y": y,
            "x_path": str(x_path),
            "y_path": str(y_path),
        }

        print(
            f"  {severity:<7} "
            f"X={X.shape} "
            f"normal={n_normal:,} "
            f"anomaly={n_anomalies:,}"
        )


print(
    "\n[OK] Les 12 benchmarks sont valides."
)


# ======================================================================
# 5. ENTRAINEMENT + EVALUATION
# ======================================================================

print("\n" + "=" * 78)
print("3. ENTRAINEMENT DES FINALISTES")
print("=" * 78)

all_results = []


for model_name, params in MODELS.items():

    print("\n" + "-" * 78)
    print(
        f"MODELE : {model_name}"
    )
    print("-" * 78)

    print(
        f"n_estimators = {params['n_estimators']}"
    )

    print(
        f"max_samples  = {params['max_samples']}"
    )

    print(
        f"max_features = {params['max_features']}"
    )

    # --------------------------------------------------------------
    # Entraînement
    # --------------------------------------------------------------

    model = IsolationForest(
        n_estimators=params["n_estimators"],
        max_samples=params["max_samples"],
        max_features=params["max_features"],
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train)

    print(
        "[OK] Modèle entraîné sur X_train uniquement."
    )

    # --------------------------------------------------------------
    # Evaluation des 12 datasets
    # --------------------------------------------------------------

    for scenario in SCENARIOS:

        for severity in SEVERITIES:

            dataset = datasets[
                (scenario, severity)
            ]

            X = dataset["X"]
            y = dataset["y"]

            # decision_function :
            # élevé = normal
            # faible = anomal
            decision_scores = (
                model.decision_function(X)
            )

            # Pour nos métriques :
            # élevé = anomal
            anomaly_scores = (
                -decision_scores
            )

            predictions = (
                model.predict(X)
            )

            metrics = evaluate_predictions(
                y_true=y,
                anomaly_scores=anomaly_scores,
                predictions=predictions,
            )

            result = {
                "model": model_name,
                "scenario": scenario,
                "severity": severity,
                "n_total": int(len(y)),
                "n_anomalies": int((y == 1).sum()),
                "anomaly_prevalence": float(
                    (y == 1).mean()
                ),
                **metrics,
            }

            all_results.append(result)

            print(
                f"{scenario:<30} "
                f"{severity:<7} "
                f"PR-AUC={metrics['pr_auc']:.4f} "
                f"ROC-AUC={metrics['roc_auc']:.4f} "
                f"Recall={metrics['recall']:.4f} "
                f"F1={metrics['f1']:.4f}"
            )


# ======================================================================
# 6. DATAFRAME COMPLET
# ======================================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    RESULTS_PATH,
    index=False,
)

print("\n" + "=" * 78)
print("4. RESULTATS COMPLETS")
print("=" * 78)

print(
    f"[OK] {RESULTS_PATH}"
)


# ======================================================================
# 7. MOYENNE PAR SCENARIO
# ======================================================================

scenario_summary = (
    results_df
    .groupby(
        ["model", "scenario"],
        as_index=False,
    )
    .agg(
        mean_roc_auc=(
            "roc_auc",
            "mean",
        ),
        mean_pr_auc=(
            "pr_auc",
            "mean",
        ),
        mean_precision=(
            "precision",
            "mean",
        ),
        mean_recall=(
            "recall",
            "mean",
        ),
        mean_f1=(
            "f1",
            "mean",
        ),
        mean_detection_rate=(
            "detection_rate",
            "mean",
        ),
        mean_false_positive_rate=(
            "false_positive_rate",
            "mean",
        ),
    )
)

scenario_summary.to_csv(
    SCENARIO_PATH,
    index=False,
)

print(
    f"[OK] {SCENARIO_PATH}"
)


# ======================================================================
# 8. MOYENNE PAR SEVERITE
# ======================================================================

severity_summary = (
    results_df
    .groupby(
        ["model", "severity"],
        as_index=False,
    )
    .agg(
        mean_roc_auc=(
            "roc_auc",
            "mean",
        ),
        mean_pr_auc=(
            "pr_auc",
            "mean",
        ),
        mean_precision=(
            "precision",
            "mean",
        ),
        mean_recall=(
            "recall",
            "mean",
        ),
        mean_f1=(
            "f1",
            "mean",
        ),
        mean_detection_rate=(
            "detection_rate",
            "mean",
        ),
        mean_false_positive_rate=(
            "false_positive_rate",
            "mean",
        ),
    )
)

severity_summary.to_csv(
    SEVERITY_PATH,
    index=False,
)

print(
    f"[OK] {SEVERITY_PATH}"
)


# ======================================================================
# 9. COMPARAISON GLOBALE DES MODELES
# ======================================================================

model_comparison = (
    results_df
    .groupby(
        "model",
        as_index=False,
    )
    .agg(
        mean_roc_auc=(
            "roc_auc",
            "mean",
        ),
        mean_pr_auc=(
            "pr_auc",
            "mean",
        ),
        mean_precision=(
            "precision",
            "mean",
        ),
        mean_recall=(
            "recall",
            "mean",
        ),
        mean_f1=(
            "f1",
            "mean",
        ),
        mean_detection_rate=(
            "detection_rate",
            "mean",
        ),
        mean_false_positive_rate=(
            "false_positive_rate",
            "mean",
        ),
    )
)


# ----------------------------------------------------------------------
# Score global de comparaison
# ----------------------------------------------------------------------
#
# On donne davantage de poids au PR-AUC car le benchmark est
# déséquilibré : 1500 anomalies sur 14222 sessions.
#
# Ce score sert uniquement au classement exploratoire.
# La décision finale sera basée sur l'ensemble des métriques
# et la cohérence comportementale.
# ----------------------------------------------------------------------

model_comparison["global_benchmark_score"] = (
    0.40 * model_comparison["mean_pr_auc"]
    +
    0.25 * model_comparison["mean_roc_auc"]
    +
    0.20 * model_comparison["mean_f1"]
    +
    0.15 * model_comparison["mean_detection_rate"]
)

model_comparison = (
    model_comparison
    .sort_values(
        "global_benchmark_score",
        ascending=False,
    )
    .reset_index(drop=True)
)

model_comparison.to_csv(
    MODEL_COMPARISON_PATH,
    index=False,
)

print(
    f"[OK] {MODEL_COMPARISON_PATH}"
)


# ======================================================================
# 10. AFFICHAGE GLOBAL
# ======================================================================

print("\n" + "=" * 78)
print("5. COMPARAISON GLOBALE")
print("=" * 78)

display_columns = [
    "model",
    "mean_pr_auc",
    "mean_roc_auc",
    "mean_precision",
    "mean_recall",
    "mean_f1",
    "mean_detection_rate",
    "mean_false_positive_rate",
    "global_benchmark_score",
]

print(
    model_comparison[
        display_columns
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ======================================================================
# 11. ANALYSE PAR SCENARIO
# ======================================================================

print("\n" + "=" * 78)
print("6. PERFORMANCE PAR SCENARIO")
print("=" * 78)

for scenario in SCENARIOS:

    print(
        f"\n[{scenario}]"
    )

    subset = (
        scenario_summary[
            scenario_summary["scenario"]
            == scenario
        ]
        .sort_values(
            "mean_pr_auc",
            ascending=False,
        )
    )

    print(
        subset[
            [
                "model",
                "mean_pr_auc",
                "mean_roc_auc",
                "mean_recall",
                "mean_f1",
                "mean_detection_rate",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


# ======================================================================
# 12. ANALYSE PAR SEVERITE
# ======================================================================

print("\n" + "=" * 78)
print("7. PERFORMANCE PAR SEVERITE")
print("=" * 78)

for severity in SEVERITIES:

    print(
        f"\n[{severity}]"
    )

    subset = (
        severity_summary[
            severity_summary["severity"]
            == severity
        ]
        .sort_values(
            "mean_pr_auc",
            ascending=False,
        )
    )

    print(
        subset[
            [
                "model",
                "mean_pr_auc",
                "mean_roc_auc",
                "mean_recall",
                "mean_f1",
                "mean_detection_rate",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


# ======================================================================
# 13. MEILLEUR MODELE PAR METRIQUE
# ======================================================================

print("\n" + "=" * 78)
print("8. MEILLEUR MODELE PAR METRIQUE")
print("=" * 78)

for metric in [
    "mean_pr_auc",
    "mean_roc_auc",
    "mean_precision",
    "mean_recall",
    "mean_f1",
    "mean_detection_rate",
]:

    best_row = (
        model_comparison
        .sort_values(
            metric,
            ascending=False,
        )
        .iloc[0]
    )

    print(
        f"{metric:<25} "
        f"{best_row['model']:<20} "
        f"{best_row[metric]:.4f}"
    )


# ======================================================================
# 14. VERIFICATIONS METHODOLOGIQUES
# ======================================================================

print("\n" + "=" * 78)
print("9. CONTROLES METHODOLOGIQUES")
print("=" * 78)

print(
    "[OK] X_train utilisé pour l'entraînement."
)

print(
    "[OK] X_test jamais chargé."
)

print(
    "[OK] X_val original jamais modifié."
)

print(
    "[OK] Les 12 benchmarks synthétiques ont été évalués."
)

print(
    "[OK] Labels = labels synthétiques d'injection."
)

print(
    "[OK] anomaly_score = -decision_function()."
)

print(
    "[OK] predict() : -1 = anomalie."
)


# ======================================================================
# 15. JSON
# ======================================================================

best_model = (
    model_comparison
    .iloc[0]["model"]
)

json_summary = {
    "protocol": {
        "x_train_used": True,
        "x_test_loaded": False,
        "x_val_original_modified": False,
        "n_models": len(MODELS),
        "n_scenarios": len(SCENARIOS),
        "n_severities": len(SEVERITIES),
        "n_benchmarks": (
            len(SCENARIOS)
            * len(SEVERITIES)
        ),
    },

    "models": MODELS,

    "best_model_by_global_benchmark_score": (
        str(best_model)
    ),

    "results": (
        model_comparison
        .to_dict(
            orient="records"
        )
    ),
}

with open(
    JSON_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        json_summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ======================================================================
# 16. FIN
# ======================================================================

print("\n" + "=" * 78)
print("EVALUATION TERMINEE")
print("=" * 78)

print(
    f"\nRésultats détaillés :\n"
    f"{RESULTS_PATH}"
)

print(
    f"\nComparaison modèles :\n"
    f"{MODEL_COMPARISON_PATH}"
)

print(
    f"\nRésumé JSON :\n"
    f"{JSON_PATH}"
)

print(
    "\nIMPORTANT : "
    "Traffic2 n'a pas été utilisé."
)

print(
    "\nProchaine étape : "
    "examiner les résultats avant de figer le modèle final."
)

print("=" * 78)
