
"""
========================================================================
CALIBRATION DU SEUIL D'ANOMALIE SUR LA VALIDATION
========================================================================

OBJECTIF
--------
Comparer les deux finalistes Isolation Forest en contrôlant explicitement
le taux de faux positifs sur la VALIDATION PROPRE.

FINALISTES
----------
1. IF_200_1024_1.0
2. IF_300_256_1.0

PROTOCOLE
---------
TRAIN :
    utilisé pour entraîner Isolation Forest

VALIDATION PROPRE :
    utilisée uniquement pour calibrer le seuil

BENCHMARKS SYNTHETIQUES :
    utilisés ensuite pour mesurer la détection

TEST :
    NON chargé

SEUILS ETUDIES
--------------
FPR cible :
    1 %
    2 %
    5 %

IMPORTANT
---------
On n'utilise plus le seuil natif predict() d'Isolation Forest.

On calcule :

    anomaly_score = -decision_function(X)

Puis le seuil est déterminé à partir de la distribution des scores
sur la validation propre.

Exemple :

    seuil_95 = quantile(score_validation, 0.95)

signifie que 5 % des sessions normales de validation seraient classées
comme anomalies.

========================================================================
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


# ======================================================================
# 0. CHEMINS
# ======================================================================

BASE_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
)

DATA_DIR = BASE_DIR / "data_filtered"
SPLITS_DIR = DATA_DIR / "splits"
INJECTION_DIR = DATA_DIR / "injection"


X_TRAIN_PATH = (
    SPLITS_DIR / "X_train.npy"
)

X_VAL_PATH = (
    SPLITS_DIR / "X_val.npy"
)


# ======================================================================
# 1. MODELES
# ======================================================================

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


# ======================================================================
# 2. SCENARIOS
# ======================================================================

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


# ======================================================================
# 3. FPR CIBLES
# ======================================================================

TARGET_FPRS = [
    0.01,
    0.02,
    0.05,
]


# ======================================================================
# 4. SORTIES
# ======================================================================

RESULTS_PATH = (
    INJECTION_DIR
    / "threshold_calibration_results.csv"
)

SUMMARY_PATH = (
    INJECTION_DIR
    / "threshold_calibration_summary.csv"
)

THRESHOLDS_PATH = (
    INJECTION_DIR
    / "thresholds_by_model.csv"
)

JSON_PATH = (
    INJECTION_DIR
    / "threshold_calibration_summary.json"
)


# ======================================================================
# 5. UTILITAIRE : RECHERCHE DES FICHIERS D'INJECTION
# ======================================================================

def find_injection_file(
    scenario,
    severity,
    kind,
):

    if kind == "X":

        patterns = [
            f"X_{scenario}_{severity}.npy",
            f"*X*{scenario}*{severity}*.npy",
        ]

    elif kind == "Y":

        patterns = [
            f"y_{scenario}_{severity}.npy",
            f"Y_{scenario}_{severity}.npy",
            f"labels_{scenario}_{severity}.npy",
            f"*label*{scenario}*{severity}*.npy",
            f"*y*{scenario}*{severity}*.npy",
        ]

    else:

        raise ValueError(
            "kind doit être X ou Y"
        )

    matches = []

    for pattern in patterns:

        matches.extend(
            INJECTION_DIR.glob(pattern)
        )

    matches = list(
        dict.fromkeys(matches)
    )

    if not matches:
        return None

    matches.sort(
        key=lambda p: len(p.name)
    )

    return matches[0]


# ======================================================================
# 6. CHARGEMENT TRAIN + VALIDATION
# ======================================================================

print("=" * 78)
print("CALIBRATION DU SEUIL D'ANOMALIE")
print("=" * 78)

print(
    """
PROTOCOLE :
- Train pour entraîner Isolation Forest
- Validation propre pour calibrer le seuil
- 12 benchmarks synthétiques pour évaluer
- Traffic2 NON chargé
"""
)


X_train = np.load(
    X_TRAIN_PATH
)

X_val = np.load(
    X_VAL_PATH
)


print("\n" + "=" * 78)
print("1. DONNEES")
print("=" * 78)

print(
    f"X_train : {X_train.shape}"
)

print(
    f"X_val   : {X_val.shape}"
)


if X_train.shape[1] != X_val.shape[1]:

    raise ValueError(
        "Train et Validation n'ont pas "
        "le même nombre de features."
    )


if not np.isfinite(X_train).all():

    raise ValueError(
        "X_train contient NaN/Inf."
    )


if not np.isfinite(X_val).all():

    raise ValueError(
        "X_val contient NaN/Inf."
    )


print(
    "[OK] Train et Validation valides."
)


# ======================================================================
# 7. CHARGEMENT DES BENCHMARKS
# ======================================================================

datasets = {}


print("\n" + "=" * 78)
print("2. CHARGEMENT DES BENCHMARKS")
print("=" * 78)


for scenario in SCENARIOS:

    for severity in SEVERITIES:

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
                f"X introuvable : "
                f"{scenario}/{severity}"
            )

        if y_path is None:

            raise FileNotFoundError(
                f"Labels introuvables : "
                f"{scenario}/{severity}"
            )

        X = np.load(x_path)
        y = np.load(y_path)

        if X.shape[0] != y.shape[0]:

            raise ValueError(
                f"X/y non alignés : "
                f"{scenario}/{severity}"
            )

        datasets[
            (scenario, severity)
        ] = {
            "X": X,
            "y": y,
        }


print(
    "[OK] 12 benchmarks chargés."
)


# ======================================================================
# 8. FONCTION D'EVALUATION
# ======================================================================

def evaluate_threshold(
    y_true,
    anomaly_scores,
    threshold,
):

    # --------------------------------------------------------------
    # Score >= seuil => anomalie
    # --------------------------------------------------------------

    y_pred = (
        anomaly_scores >= threshold
    ).astype(int)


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
    # Confusion matrix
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
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "detection_rate": detection_rate,
        "false_positive_rate": false_positive_rate,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ======================================================================
# 9. ENTRAINEMENT ET CALIBRATION
# ======================================================================

all_results = []
threshold_records = []


for model_name, params in MODELS.items():

    print("\n" + "=" * 78)
    print(
        f"MODELE : {model_name}"
    )
    print("=" * 78)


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


    model.fit(
        X_train
    )


    print(
        "[OK] Modèle entraîné."
    )


    # --------------------------------------------------------------
    # Scores de validation propre
    # --------------------------------------------------------------

    validation_scores = (
        -model.decision_function(
            X_val
        )
    )


    print(
        f"Score validation min : "
        f"{validation_scores.min():.6f}"
    )

    print(
        f"Score validation median : "
        f"{np.median(validation_scores):.6f}"
    )

    print(
        f"Score validation max : "
        f"{validation_scores.max():.6f}"
    )


    # --------------------------------------------------------------
    # Calibration des seuils
    # --------------------------------------------------------------

    model_thresholds = {}


    for target_fpr in TARGET_FPRS:

        # Si FPR cible = 1 %, on place le seuil au 99e percentile.
        quantile = 1.0 - target_fpr

        threshold = float(
            np.quantile(
                validation_scores,
                quantile,
            )
        )


        model_thresholds[
            target_fpr
        ] = threshold


        threshold_records.append(
            {
                "model": model_name,
                "target_fpr": target_fpr,
                "threshold": threshold,
            }
        )


        print(
            f"FPR cible={target_fpr:.0%} "
            f"-> seuil={threshold:.6f}"
        )


    # --------------------------------------------------------------
    # Evaluation des 12 benchmarks
    # --------------------------------------------------------------

    for target_fpr, threshold in model_thresholds.items():

        for scenario in SCENARIOS:

            for severity in SEVERITIES:

                dataset = datasets[
                    (scenario, severity)
                ]

                X = dataset["X"]
                y = dataset["y"]


                # --------------------------------------------------
                # Anomaly score
                # --------------------------------------------------

                anomaly_scores = (
                    -model.decision_function(X)
                )


                # --------------------------------------------------
                # AUC : indépendante du seuil
                # --------------------------------------------------

                roc_auc = roc_auc_score(
                    y,
                    anomaly_scores,
                )

                pr_auc = average_precision_score(
                    y,
                    anomaly_scores,
                )


                # --------------------------------------------------
                # Métriques au seuil calibré
                # --------------------------------------------------

                metrics = evaluate_threshold(
                    y_true=y,
                    anomaly_scores=anomaly_scores,
                    threshold=threshold,
                )


                result = {
                    "model": model_name,
                    "target_fpr": target_fpr,
                    "threshold": threshold,
                    "scenario": scenario,
                    "severity": severity,
                    "n_total": len(y),
                    "n_anomalies": int(
                        (y == 1).sum()
                    ),
                    "roc_auc": roc_auc,
                    "pr_auc": pr_auc,
                    **metrics,
                }


                all_results.append(
                    result
                )


                print(
                    f"{target_fpr:.0%} | "
                    f"{scenario:<30} | "
                    f"{severity:<7} | "
                    f"Recall={metrics['recall']:.4f} | "
                    f"F1={metrics['f1']:.4f} | "
                    f"FPR={metrics['false_positive_rate']:.4f}"
                )


# ======================================================================
# 10. SAUVEGARDE DES SEUILS
# ======================================================================

thresholds_df = pd.DataFrame(
    threshold_records
)

thresholds_df.to_csv(
    THRESHOLDS_PATH,
    index=False,
)


# ======================================================================
# 11. RESULTATS COMPLETS
# ======================================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    RESULTS_PATH,
    index=False,
)


# ======================================================================
# 12. RESUME PAR MODELE + FPR
# ======================================================================

summary_df = (
    results_df
    .groupby(
        [
            "model",
            "target_fpr",
        ],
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


summary_df.to_csv(
    SUMMARY_PATH,
    index=False,
)


# ======================================================================
# 13. AFFICHAGE DU RESUME
# ======================================================================

print("\n" + "=" * 78)
print("3. RESUME DES RESULTATS")
print("=" * 78)


print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ======================================================================
# 14. COMPARAISON PAR SCENARIO
# ======================================================================

print("\n" + "=" * 78)
print("4. PERFORMANCE PAR SCENARIO")
print("=" * 78)


scenario_summary = (
    results_df
    .groupby(
        [
            "model",
            "target_fpr",
            "scenario",
        ],
        as_index=False,
    )
    .agg(
        mean_pr_auc=(
            "pr_auc",
            "mean",
        ),
        mean_roc_auc=(
            "roc_auc",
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


for target_fpr in TARGET_FPRS:

    print(
        f"\nFPR cible = {target_fpr:.0%}"
    )

    subset = scenario_summary[
        scenario_summary["target_fpr"]
        == target_fpr
    ]

    print(
        subset[
            [
                "model",
                "scenario",
                "mean_pr_auc",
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
# 15. MEILLEUR MODELE SELON PR-AUC
# ======================================================================

print("\n" + "=" * 78)
print("5. COMPARAISON DES FINALISTES")
print("=" * 78)


for target_fpr in TARGET_FPRS:

    subset = summary_df[
        summary_df["target_fpr"]
        == target_fpr
    ].copy()


    subset = subset.sort_values(
        "mean_pr_auc",
        ascending=False,
    )


    best = subset.iloc[0]


    print(
        f"\nFPR cible {target_fpr:.0%} :"
    )

    print(
        f"  Meilleur PR-AUC : "
        f"{best['model']}"
    )

    print(
        f"  PR-AUC moyen : "
        f"{best['mean_pr_auc']:.4f}"
    )

    print(
        f"  Recall moyen : "
        f"{best['mean_recall']:.4f}"
    )

    print(
        f"  F1 moyen : "
        f"{best['mean_f1']:.4f}"
    )


# ======================================================================
# 16. JSON
# ======================================================================

json_summary = {
    "protocol": {
        "test_loaded": False,
        "validation_used_for_threshold_calibration": True,
        "n_models": len(MODELS),
        "n_scenarios": len(SCENARIOS),
        "n_severities": len(SEVERITIES),
        "target_fprs": TARGET_FPRS,
    },

    "models": MODELS,

    "thresholds": (
        thresholds_df
        .to_dict(
            orient="records"
        )
    ),

    "summary": (
        summary_df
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
# 17. CONTROLES
# ======================================================================

print("\n" + "=" * 78)
print("6. CONTROLES FINAUX")
print("=" * 78)

print(
    "[OK] Seuils calibrés uniquement sur Validation propre."
)

print(
    "[OK] Train utilisé uniquement pour entraîner les modèles."
)

print(
    "[OK] 12 benchmarks synthétiques évalués."
)

print(
    "[OK] Traffic2 NON chargé."
)

print(
    "[OK] Aucun fichier original modifié."
)

print(
    "\nFichiers générés :"
)

print(
    f"  {RESULTS_PATH}"
)

print(
    f"  {SUMMARY_PATH}"
)

print(
    f"  {THRESHOLDS_PATH}"
)

print(
    f"  {JSON_PATH}"
)

print("\n" + "=" * 78)
print("CALIBRATION TERMINEE")
print("=" * 78)
