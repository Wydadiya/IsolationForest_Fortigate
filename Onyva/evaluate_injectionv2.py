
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
- X_val original NON utilisé pour les injections ici
- X_test NON chargé
- 4 scénarios
- 3 sévérités
- 12 jeux synthétiques
- labels synthétiques = vérité terrain de l'injection uniquement

METRIQUES
---------
AUC :
- ROC-AUC
- PR-AUC

Classification au seuil NATIF Isolation Forest :
- Precision
- Recall
- F1
- Detection Rate
- False Positive Rate

IMPORTANT
---------
Isolation Forest :

    decision_function élevé  = plus normal
    decision_function faible  = plus anomal

Pour les métriques AUC :

    anomaly_score = -decision_function()

Pour predict() :

    -1 = anomalie
    +1 = normal

IMPORTANT METHODOLOGIQUE
------------------------
Les métriques Precision / Recall / F1 / Detection Rate obtenues avec
model.predict() utilisent le seuil NATIF d'Isolation Forest.

Elles sont donc distinctes du seuil opérationnel du projet.

Pour le modèle final IF_200_1024_1.0, le seuil opérationnel calibré
sur validation est :

    0.133472

Ce seuil n'est PAS appliqué automatiquement à IF_300_256_1.0.

Pour comparer les deux modèles au niveau opérationnel, chaque modèle
doit disposer de son propre seuil calibré sur validation.

Ce script ne recalcule PAS ces seuils et ne charge PAS X_val.

SCORE GLOBAL
------------
Le score global sert uniquement au classement EXPLORATOIRE.

Il utilise :

    45 % PR-AUC
    30 % ROC-AUC
    25 % F1

Le Detection Rate n'est pas ajouté séparément car :

    Detection Rate = Recall

Ainsi, on évite de compter deux fois la même métrique.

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
# Finalistes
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
# Seuils opérationnels
# ----------------------------------------------------------------------
#
# IMPORTANT :
#
# IF_200 possède déjà le seuil calibré sur validation :
#
#     0.133472
#
# Pour IF_300, on ne réutilise PAS ce seuil.
#
# On laisse None tant que son seuil n'a pas été calibré séparément.
#
# Ces seuils ne sont PAS utilisés pour le score global actuel.
# Ils sont préparés pour une future évaluation opérationnelle.
# ----------------------------------------------------------------------

OPERATIONAL_THRESHOLDS = {

    "IF_200_1024_1.0": 0.133472,

    "IF_300_256_1.0": None,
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


# ----------------------------------------------------------------------
# Sévérités
# ----------------------------------------------------------------------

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

    Plusieurs conventions de nommage sont acceptées.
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

        raise ValueError(
            "kind doit être X ou Y"
        )

    for pattern in patterns:

        matches = list(
            INJECTION_DIR.glob(pattern)
        )

        if matches:

            candidates.extend(matches)

    # --------------------------------------------------------------
    # Suppression des doublons
    # --------------------------------------------------------------

    candidates = list(
        dict.fromkeys(candidates)
    )

    if not candidates:

        return None

    # --------------------------------------------------------------
    # Nom le plus précis
    # --------------------------------------------------------------

    candidates.sort(
        key=lambda p: len(p.name)
    )

    return candidates[0]


# ======================================================================
# 2. CHARGEMENT D'UN DATASET
# ======================================================================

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

    return (
        X,
        y,
        x_path,
        y_path,
    )


# ======================================================================
# 3. EVALUATION DES SCORES
# ======================================================================

def evaluate_auc(
    y_true,
    anomaly_scores,
):
    """
    Calcule uniquement les métriques AUC.

    anomaly_scores :
        score élevé = plus anomal
    """

    if len(np.unique(y_true)) < 2:

        return {
            "roc_auc": np.nan,
            "pr_auc": np.nan,
        }

    roc_auc = roc_auc_score(
        y_true,
        anomaly_scores,
    )

    pr_auc = average_precision_score(
        y_true,
        anomaly_scores,
    )

    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
    }


# ======================================================================
# 4. EVALUATION CLASSIFICATION
# ======================================================================

def evaluate_classification(
    y_true,
    y_pred,
):
    """
    Calcule les métriques de classification.

    y_true :
        0 = normal
        1 = anomalie

    y_pred :
        0 = normal
        1 = anomalie
    """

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

        "precision": float(precision),

        "recall": float(recall),

        "f1": float(f1),

        "detection_rate": float(
            detection_rate
        ),

        "false_positive_rate": float(
            false_positive_rate
        ),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "tp": int(tp),
    }


# ======================================================================
# 5. EVALUATION AU SEUIL NATIF
# ======================================================================

def evaluate_native_threshold(
    model,
    X,
    y,
):
    """
    Evaluation avec le seuil NATIF d'Isolation Forest.

    model.predict(X) :

        -1 = anomalie
        +1 = normal
    """

    predictions = model.predict(X)

    y_pred = (
        predictions == -1
    ).astype(int)

    return evaluate_classification(
        y_true=y,
        y_pred=y_pred,
    )


# ======================================================================
# 6. EVALUATION AU SEUIL OPERATIONNEL
# ======================================================================

def evaluate_operational_threshold(
    anomaly_scores,
    y,
    threshold,
):
    """
    Evaluation avec un seuil d'anomalie explicite.

    Règle :

        score >= threshold
            => anomalie

        score < threshold
            => normal
    """

    if threshold is None:

        return {

            "precision": np.nan,

            "recall": np.nan,

            "f1": np.nan,

            "detection_rate": np.nan,

            "false_positive_rate": np.nan,

            "tn": np.nan,

            "fp": np.nan,

            "fn": np.nan,

            "tp": np.nan,
        }

    y_pred = (
        anomaly_scores >= threshold
    ).astype(int)

    return evaluate_classification(
        y_true=y,
        y_pred=y_pred,
    )


# ======================================================================
# 7. AFFICHAGE INITIAL
# ======================================================================

print("=" * 78)

print(
    "EVALUATION DU BENCHMARK "
    "D'INJECTION SYNTHETIQUE"
)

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

AUC :
- anomaly_score = -decision_function()

Classification native :
- model.predict()
- -1 = anomalie
- +1 = normal

Classification opérationnelle :
- score >= seuil => anomalie
"""
)


# ======================================================================
# 8. VERIFICATION DES CHEMINS
# ======================================================================

if not X_TRAIN_PATH.exists():

    raise FileNotFoundError(
        f"X_train introuvable : "
        f"{X_TRAIN_PATH}"
    )


if not INJECTION_DIR.exists():

    raise FileNotFoundError(
        f"Dossier injection introuvable : "
        f"{INJECTION_DIR}"
    )


print(
    f"[OK] X_train.npy : "
    f"{X_TRAIN_PATH}"
)

print(
    f"[OK] Dossier injection : "
    f"{INJECTION_DIR}"
)


# ======================================================================
# 9. CHARGEMENT DU TRAIN
# ======================================================================

print("\n" + "=" * 78)

print(
    "1. CHARGEMENT DU TRAIN"
)

print("=" * 78)


X_train = np.load(
    X_TRAIN_PATH
)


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

print(
    "[OK] X_val original NON chargé"
)


# ======================================================================
# 10. VERIFICATION DES 12 DATASETS
# ======================================================================

print("\n" + "=" * 78)

print(
    "2. VERIFICATION DES 12 BENCHMARKS"
)

print("=" * 78)


datasets = {}


for scenario in SCENARIOS:

    print(
        f"\n[{scenario}]"
    )

    for severity in SEVERITIES:

        X, y, x_path, y_path = (
            load_dataset(
                scenario,
                severity,
            )
        )

        # ----------------------------------------------------------
        # Dimensions
        # ----------------------------------------------------------

        if X.shape[0] != y.shape[0]:

            raise ValueError(
                f"X/y non alignés : "
                f"{scenario}/{severity} : "
                f"X={X.shape[0]}, "
                f"y={y.shape[0]}"
            )

        if X.shape[1] != X_train.shape[1]:

            raise ValueError(
                f"Nombre de features incorrect : "
                f"{scenario}/{severity} : "
                f"X={X.shape[1]}, "
                f"Train={X_train.shape[1]}"
            )

        # ----------------------------------------------------------
        # NaN / Inf
        # ----------------------------------------------------------

        if not np.isfinite(X).all():

            raise ValueError(
                f"NaN/Inf dans "
                f"{scenario}/{severity}"
            )

        # ----------------------------------------------------------
        # Labels
        # ----------------------------------------------------------

        unique_labels = np.unique(y)

        if not set(
            unique_labels
        ).issubset({0, 1}):

            raise ValueError(
                f"Labels inattendus dans "
                f"{scenario}/{severity} : "
                f"{unique_labels}"
            )

        # ----------------------------------------------------------
        # Comptage
        # ----------------------------------------------------------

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
            f"anomaly={n_anomalies:,} "
            f"prevalence={n_anomalies / len(y):.4f}"
        )


print(
    "\n[OK] Les 12 benchmarks sont valides."
)


# ======================================================================
# 11. ENTRAINEMENT + EVALUATION
# ======================================================================

print("\n" + "=" * 78)

print(
    "3. ENTRAINEMENT DES FINALISTES"
)

print("=" * 78)


all_results = []


for model_name, params in MODELS.items():

    print("\n" + "-" * 78)

    print(
        f"MODELE : {model_name}"
    )

    print("-" * 78)

    print(
        f"n_estimators = "
        f"{params['n_estimators']}"
    )

    print(
        f"max_samples  = "
        f"{params['max_samples']}"
    )

    print(
        f"max_features = "
        f"{params['max_features']}"
    )

    operational_threshold = (
        OPERATIONAL_THRESHOLDS[
            model_name
        ]
    )

    if operational_threshold is None:

        print(
            "[INFO] Seuil opérationnel : "
            "NON CALIBRE"
        )

    else:

        print(
            "[INFO] Seuil opérationnel : "
            f"{operational_threshold:.6f}"
        )

    # --------------------------------------------------------------
    # Entraînement
    # --------------------------------------------------------------

    model = IsolationForest(

        n_estimators=params[
            "n_estimators"
        ],

        max_samples=params[
            "max_samples"
        ],

        max_features=params[
            "max_features"
        ],

        contamination="auto",

        random_state=42,

        n_jobs=-1,
    )


    model.fit(
        X_train
    )


    print(
        "[OK] Modèle entraîné "
        "sur X_train uniquement."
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


            # ------------------------------------------------------
            # Score Isolation Forest
            # ------------------------------------------------------

            decision_scores = (
                model.decision_function(X)
            )


            # Plus élevé = plus anomal
            anomaly_scores = (
                -decision_scores
            )


            # ------------------------------------------------------
            # AUC
            # ------------------------------------------------------

            auc_metrics = evaluate_auc(

                y_true=y,

                anomaly_scores=(
                    anomaly_scores
                ),
            )


            # ------------------------------------------------------
            # Classification seuil NATIF
            # ------------------------------------------------------

            native_metrics = (
                evaluate_native_threshold(

                    model=model,

                    X=X,

                    y=y,
                )
            )


            # ------------------------------------------------------
            # Classification seuil OPERATIONNEL
            # ------------------------------------------------------

            operational_metrics = (
                evaluate_operational_threshold(

                    anomaly_scores=(
                        anomaly_scores
                    ),

                    y=y,

                    threshold=(
                        operational_threshold
                    ),
                )
            )


            # ------------------------------------------------------
            # Résultat
            # ------------------------------------------------------

            result = {

                "model": model_name,

                "scenario": scenario,

                "severity": severity,

                "n_total": int(
                    len(y)
                ),

                "n_anomalies": int(
                    (y == 1).sum()
                ),

                "anomaly_prevalence": float(
                    (y == 1).mean()
                ),

                "operational_threshold": (
                    operational_threshold
                    if operational_threshold
                    is not None
                    else np.nan
                ),

                # ------------------------------
                # AUC
                # ------------------------------

                "roc_auc": (
                    auc_metrics[
                        "roc_auc"
                    ]
                ),

                "pr_auc": (
                    auc_metrics[
                        "pr_auc"
                    ]
                ),

                # ------------------------------
                # Native threshold
                # ------------------------------

                "native_precision": (
                    native_metrics[
                        "precision"
                    ]
                ),

                "native_recall": (
                    native_metrics[
                        "recall"
                    ]
                ),

                "native_f1": (
                    native_metrics[
                        "f1"
                    ]
                ),

                "native_detection_rate": (
                    native_metrics[
                        "detection_rate"
                    ]
                ),

                "native_false_positive_rate": (
                    native_metrics[
                        "false_positive_rate"
                    ]
                ),

                "native_tn": (
                    native_metrics["tn"]
                ),

                "native_fp": (
                    native_metrics["fp"]
                ),

                "native_fn": (
                    native_metrics["fn"]
                ),

                "native_tp": (
                    native_metrics["tp"]
                ),

                # ------------------------------
                # Operational threshold
                # ------------------------------

                "operational_precision": (
                    operational_metrics[
                        "precision"
                    ]
                ),

                "operational_recall": (
                    operational_metrics[
                        "recall"
                    ]
                ),

                "operational_f1": (
                    operational_metrics[
                        "f1"
                    ]
                ),

                "operational_detection_rate": (
                    operational_metrics[
                        "detection_rate"
                    ]
                ),

                "operational_false_positive_rate": (
                    operational_metrics[
                        "false_positive_rate"
                    ]
                ),

                "operational_tn": (
                    operational_metrics["tn"]
                ),

                "operational_fp": (
                    operational_metrics["fp"]
                ),

                "operational_fn": (
                    operational_metrics["fn"]
                ),

                "operational_tp": (
                    operational_metrics["tp"]
                ),
            }


            all_results.append(
                result
            )


            # ------------------------------------------------------
            # Affichage
            # ------------------------------------------------------

            print(

                f"{scenario:<30} "

                f"{severity:<7} "

                f"PR-AUC="
                f"{auc_metrics['pr_auc']:.4f} "

                f"ROC-AUC="
                f"{auc_metrics['roc_auc']:.4f} "

                f"Native Recall="
                f"{native_metrics['recall']:.4f} "

                f"Native F1="
                f"{native_metrics['f1']:.4f}"
            )


# ======================================================================
# 12. DATAFRAME COMPLET
# ======================================================================

results_df = pd.DataFrame(
    all_results
)


results_df.to_csv(
    RESULTS_PATH,
    index=False,
)


print("\n" + "=" * 78)

print(
    "4. RESULTATS COMPLETS"
)

print("=" * 78)

print(
    f"[OK] {RESULTS_PATH}"
)


# ======================================================================
# 13. MOYENNE PAR SCENARIO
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

        mean_native_precision=(
            "native_precision",
            "mean",
        ),

        mean_native_recall=(
            "native_recall",
            "mean",
        ),

        mean_native_f1=(
            "native_f1",
            "mean",
        ),

        mean_native_detection_rate=(
            "native_detection_rate",
            "mean",
        ),

        mean_native_false_positive_rate=(
            "native_false_positive_rate",
            "mean",
        ),

        mean_operational_precision=(
            "operational_precision",
            "mean",
        ),

        mean_operational_recall=(
            "operational_recall",
            "mean",
        ),

        mean_operational_f1=(
            "operational_f1",
            "mean",
        ),

        mean_operational_detection_rate=(
            "operational_detection_rate",
            "mean",
        ),

        mean_operational_false_positive_rate=(
            "operational_false_positive_rate",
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
# 14. MOYENNE PAR SEVERITE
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

        mean_native_precision=(
            "native_precision",
            "mean",
        ),

        mean_native_recall=(
            "native_recall",
            "mean",
        ),

        mean_native_f1=(
            "native_f1",
            "mean",
        ),

        mean_native_detection_rate=(
            "native_detection_rate",
            "mean",
        ),

        mean_native_false_positive_rate=(
            "native_false_positive_rate",
            "mean",
        ),

        mean_operational_precision=(
            "operational_precision",
            "mean",
        ),

        mean_operational_recall=(
            "operational_recall",
            "mean",
        ),

        mean_operational_f1=(
            "operational_f1",
            "mean",
        ),

        mean_operational_detection_rate=(
            "operational_detection_rate",
            "mean",
        ),

        mean_operational_false_positive_rate=(
            "operational_false_positive_rate",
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
# 15. COMPARAISON GLOBALE DES MODELES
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

        mean_native_precision=(
            "native_precision",
            "mean",
        ),

        mean_native_recall=(
            "native_recall",
            "mean",
        ),

        mean_native_f1=(
            "native_f1",
            "mean",
        ),

        mean_native_detection_rate=(
            "native_detection_rate",
            "mean",
        ),

        mean_native_false_positive_rate=(
            "native_false_positive_rate",
            "mean",
        ),

        mean_operational_precision=(
            "operational_precision",
            "mean",
        ),

        mean_operational_recall=(
            "operational_recall",
            "mean",
        ),

        mean_operational_f1=(
            "operational_f1",
            "mean",
        ),

        mean_operational_detection_rate=(
            "operational_detection_rate",
            "mean",
        ),

        mean_operational_false_positive_rate=(
            "operational_false_positive_rate",
            "mean",
        ),
    )
)


# ======================================================================
# 16. SCORE GLOBAL EXPLORATOIRE
# ======================================================================
#
# IMPORTANT :
#
# Detection Rate = Recall.
#
# On ne met donc PAS les deux dans le score.
#
# Pondération :
#
# 45 % PR-AUC
# 30 % ROC-AUC
# 25 % F1 natif
#
# Le score est uniquement destiné au classement exploratoire.
# ======================================================================

model_comparison[
    "global_benchmark_score"
] = (

    0.45
    * model_comparison[
        "mean_pr_auc"
    ]

    +

    0.30
    * model_comparison[
        "mean_roc_auc"
    ]

    +

    0.25
    * model_comparison[
        "mean_native_f1"
    ]
)


model_comparison = (

    model_comparison

    .sort_values(
        "global_benchmark_score",
        ascending=False,
    )

    .reset_index(
        drop=True
    )
)


model_comparison.to_csv(
    MODEL_COMPARISON_PATH,
    index=False,
)


print(
    f"[OK] {MODEL_COMPARISON_PATH}"
)


# ======================================================================
# 17. RESUME SIMPLE
# ======================================================================

summary_df = model_comparison[
    [
        "model",

        "mean_pr_auc",

        "mean_roc_auc",

        "mean_native_precision",

        "mean_native_recall",

        "mean_native_f1",

        "mean_native_detection_rate",

        "mean_native_false_positive_rate",

        "mean_operational_precision",

        "mean_operational_recall",

        "mean_operational_f1",

        "mean_operational_detection_rate",

        "mean_operational_false_positive_rate",

        "global_benchmark_score",
    ]
]


summary_df.to_csv(
    SUMMARY_PATH,
    index=False,
)


# ======================================================================
# 18. AFFICHAGE GLOBAL
# ======================================================================

print("\n" + "=" * 78)

print(
    "5. COMPARAISON GLOBALE"
)

print("=" * 78)


display_columns = [

    "model",

    "mean_pr_auc",

    "mean_roc_auc",

    "mean_native_precision",

    "mean_native_recall",

    "mean_native_f1",

    "mean_native_detection_rate",

    "mean_native_false_positive_rate",

    "global_benchmark_score",
]


print(

    model_comparison[
        display_columns
    ].to_string(

        index=False,

        float_format=lambda x:
        f"{x:.4f}",
    )
)


# ======================================================================
# 19. ANALYSE PAR SCENARIO
# ======================================================================

print("\n" + "=" * 78)

print(
    "6. PERFORMANCE PAR SCENARIO"
)

print("=" * 78)


for scenario in SCENARIOS:

    print(
        f"\n[{scenario}]"
    )


    subset = (

        scenario_summary[

            scenario_summary[
                "scenario"
            ]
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

                "mean_native_recall",

                "mean_native_f1",

                "mean_native_detection_rate",
            ]

        ].to_string(

            index=False,

            float_format=lambda x:
            f"{x:.4f}",
        )
    )


# ======================================================================
# 20. ANALYSE PAR SEVERITE
# ======================================================================

print("\n" + "=" * 78)

print(
    "7. PERFORMANCE PAR SEVERITE"
)

print("=" * 78)


for severity in SEVERITIES:

    print(
        f"\n[{severity}]"
    )


    subset = (

        severity_summary[

            severity_summary[
                "severity"
            ]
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

                "mean_native_recall",

                "mean_native_f1",

                "mean_native_detection_rate",
            ]

        ].to_string(

            index=False,

            float_format=lambda x:
            f"{x:.4f}",
        )
    )


# ======================================================================
# 21. MEILLEUR MODELE PAR METRIQUE
# ======================================================================

print("\n" + "=" * 78)

print(
    "8. MEILLEUR MODELE PAR METRIQUE"
)

print("=" * 78)


for metric in [

    "mean_pr_auc",

    "mean_roc_auc",

    "mean_native_precision",

    "mean_native_recall",

    "mean_native_f1",

    "mean_native_detection_rate",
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

        f"{metric:<35} "

        f"{best_row['model']:<20} "

        f"{best_row[metric]:.4f}"
    )


# ======================================================================
# 22. INFORMATION SUR LES SEUILS
# ======================================================================

print("\n" + "=" * 78)

print(
    "9. SEUILS OPERATIONNELS"
)

print("=" * 78)


for model_name in MODELS:

    threshold = (
        OPERATIONAL_THRESHOLDS[
            model_name
        ]
    )


    if threshold is None:

        print(

            f"{model_name:<25} "
            f"NON CALIBRE"
        )

    else:

        print(

            f"{model_name:<25} "
            f"{threshold:.6f}"
        )


print(
    """
IMPORTANT :

Le seuil 0.133472 appartient au protocole
de validation de IF_200_1024_1.0.

Il n'est pas utilisé pour IF_300_256_1.0.

Pour une comparaison opérationnelle équitable,
IF_300 doit recevoir son propre seuil calibré
sur validation.
"""
)


# ======================================================================
# 23. CONTROLES METHODOLOGIQUES
# ======================================================================

print("\n" + "=" * 78)

print(
    "10. CONTROLES METHODOLOGIQUES"
)

print("=" * 78)


print(
    "[OK] X_train utilisé pour l'entraînement."
)


print(
    "[OK] X_test jamais chargé."
)


print(
    "[OK] X_val original jamais chargé."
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
    "[OK] AUC calculées avec le score continu."
)


print(
    "[OK] Classification native calculée avec predict()."
)


print(
    "[OK] Detection Rate = Recall."
)


print(
    "[OK] Le score global ne compte pas deux fois Recall."
)


print(
    "[OK] IF_300 n'utilise pas automatiquement "
    "le seuil 0.133472."
)


# ======================================================================
# 24. JSON
# ======================================================================

best_model = (

    model_comparison

    .iloc[0][
        "model"
    ]
)


json_summary = {

    "protocol": {

        "x_train_used": True,

        "x_test_loaded": False,

        "x_val_original_modified": False,

        "n_models": len(
            MODELS
        ),

        "n_scenarios": len(
            SCENARIOS
        ),

        "n_severities": len(
            SEVERITIES
        ),

        "n_benchmarks": (
            len(SCENARIOS)
            * len(SEVERITIES)
        ),

        "auc_score_definition":
            "-decision_function()",

        "native_classification":
            "model.predict()",

        "operational_rule":
            "anomaly_score >= threshold",
    },


    "models": MODELS,


    "operational_thresholds": {

        model_name: (

            float(threshold)

            if threshold is not None

            else None
        )

        for model_name, threshold
        in OPERATIONAL_THRESHOLDS.items()
    },


    "global_score_definition": {

        "pr_auc_weight": 0.45,

        "roc_auc_weight": 0.30,

        "native_f1_weight": 0.25,

        "note":
            "Exploratory ranking only",
    },


    "best_model_by_global_benchmark_score":
        str(best_model),


    "results":
        model_comparison.to_dict(
            orient="records"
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
# 25. FIN
# ======================================================================

print("\n" + "=" * 78)

print(
    "EVALUATION TERMINEE"
)

print("=" * 78)


print(
    f"\nRésultats détaillés :\n"
    f"{RESULTS_PATH}"
)


print(
    f"\nRésumé :\n"
    f"{SUMMARY_PATH}"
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
    "\nIMPORTANT : "
    "Les métriques AUC sont directement comparables "
    "entre les deux modèles."
)


print(
    "\nIMPORTANT : "
    "Les métriques native_* utilisent le seuil interne "
    "d'Isolation Forest."
)


print(
    "\nIMPORTANT : "
    "Les métriques operational_* ne sont renseignées "
    "que pour les modèles disposant d'un seuil calibré."
)


print(
    "\nProchaine étape : "
    "calibrer séparément le seuil de IF_300 sur validation "
    "si l'on souhaite une comparaison opérationnelle."
)


print("=" * 78)
