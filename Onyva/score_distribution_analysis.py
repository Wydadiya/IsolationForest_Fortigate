# -*- coding: utf-8 -*-

"""
========================================================================
ANALYSE DES DISTRIBUTIONS DE SCORES - ISOLATION FOREST
========================================================================

Objectif :
    Comprendre pourquoi certaines anomalies synthétiques présentent
    une ROC-AUC / PR-AUC intéressante mais un recall faible lorsque
    le seuil est calibré pour contrôler le FPR.

Protocole :
    - X_train : utilisé uniquement pour entraîner Isolation Forest
    - X_val   : validation propre
    - Benchmarks synthétiques : utilisés uniquement pour l'analyse
    - X_test / Traffic2 : NON CHARGE

Modèle :
    IF_200_1024_1.0

Sorties :
    data_filtered/injection/
        score_distribution_summary.csv
        score_distribution_by_scenario.csv
        score_threshold_crossing.csv
        score_distribution_summary.json

    data_filtered/injection/plots/
        score_distributions_all.png
        score_distributions_by_scenario.png
        score_boxplots.png
        score_cdf_by_scenario.png
        score_separation_by_scenario.png
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score


# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(r"D:\A_ENSIAS\Stage\Stage d'été\Onyva")

DATA_DIR = BASE_DIR / "data_filtered"
SPLIT_DIR = DATA_DIR / "splits"
INJECTION_DIR = DATA_DIR / "injection"

OUTPUT_DIR = INJECTION_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

X_TRAIN_PATH = SPLIT_DIR / "X_train.npy"
X_VAL_PATH = SPLIT_DIR / "X_val.npy"

# ---------------------------------------------------------------------------
# Modèle finaliste retenu pour cette analyse
# ---------------------------------------------------------------------------

MODEL_NAME = "IF_200_1024_1.0"

MODEL_PARAMS = {
    "n_estimators": 200,
    "max_samples": 1024,
    "max_features": 1.0,
    "random_state": 42,
    "contamination": "auto",
    "n_jobs": -1,
}

SEVERITIES = ["LOW", "MEDIUM", "HIGH"]

SCENARIOS = [
    "SCAN_RECONNAISSANCE",
    "BURST_ACTIVITE",
    "VOLUME_ANORMAL",
    "UPLOAD_EXFILTRATION_LIKE",
]

TARGET_FPRS = [0.01, 0.02, 0.05]

RANDOM_STATE = 42

warnings.filterwarnings("ignore")


# ============================================================================
# UTILITAIRES
# ============================================================================

def find_benchmark_files():
    """
    Recherche les fichiers X + labels des 12 benchmarks.

    Le script ne suppose pas un nom exact unique.
    Il cherche les fichiers produits précédemment par injection.py.
    """

    benchmark_files = []

    for scenario in SCENARIOS:
        for severity in SEVERITIES:

            scenario_lower = scenario.lower()
            severity_lower = severity.lower()

            candidates_x = sorted(
                INJECTION_DIR.glob("*.npy")
            )

            candidates_y = sorted(
                INJECTION_DIR.glob("*.npy")
            )

            x_candidates = []
            y_candidates = []

            for path in candidates_x:

                name = path.name.lower()

                if scenario_lower in name and severity_lower in name:

                    if (
                        "x_" in name
                        or name.startswith("x")
                        or "benchmark" in name
                        or "injection" in name
                    ):
                        x_candidates.append(path)

                    if (
                        "y_" in name
                        or "label" in name
                        or "labels" in name
                    ):
                        y_candidates.append(path)

            # ---------------------------------------------------------------
            # Si la convention de nommage précédente est du type :
            # X_injection_SCAN_RECONNAISSANCE_LOW.npy
            # y_injection_SCAN_RECONNAISSANCE_LOW.npy
            # ---------------------------------------------------------------

            explicit_x = [
                INJECTION_DIR / f"X_injection_{scenario}_{severity}.npy",
                INJECTION_DIR / f"X_{scenario}_{severity}.npy",
                INJECTION_DIR / f"X_injected_{scenario}_{severity}.npy",
                INJECTION_DIR / f"X_benchmark_{scenario}_{severity}.npy",
            ]

            explicit_y = [
                INJECTION_DIR / f"y_injection_{scenario}_{severity}.npy",
                INJECTION_DIR / f"y_{scenario}_{severity}.npy",
                INJECTION_DIR / f"y_injected_{scenario}_{severity}.npy",
                INJECTION_DIR / f"y_benchmark_{scenario}_{severity}.npy",
            ]

            x_path = next(
                (p for p in explicit_x if p.exists()),
                None
            )

            y_path = next(
                (p for p in explicit_y if p.exists()),
                None
            )

            # ---------------------------------------------------------------
            # Recherche plus large si nécessaire
            # ---------------------------------------------------------------

            if x_path is None and x_candidates:
                x_path = x_candidates[0]

            if y_path is None and y_candidates:
                y_path = y_candidates[0]

            if x_path is None or y_path is None:

                print(
                    f"[WARNING] Benchmark introuvable : "
                    f"{scenario} / {severity}"
                )

                continue

            benchmark_files.append(
                {
                    "scenario": scenario,
                    "severity": severity,
                    "x_path": x_path,
                    "y_path": y_path,
                }
            )

    return benchmark_files


def percentile_dict(values):
    """
    Statistiques principales d'une distribution de scores.
    """

    values = np.asarray(values, dtype=float)

    return {
        "n": int(len(values)),
        "min": float(np.min(values)),
        "q50": float(np.quantile(values, 0.50)),
        "q90": float(np.quantile(values, 0.90)),
        "q95": float(np.quantile(values, 0.95)),
        "q99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def get_threshold_from_clean_scores(clean_scores, target_fpr):
    """
    Calibre un seuil à partir de la validation propre.

    Si target_fpr = 0.01 :
        environ 1% des observations propres doivent être
        considérées comme anomalies.

    Score élevé = plus anomalie.
    """

    clean_scores = np.asarray(clean_scores)

    threshold = np.quantile(
        clean_scores,
        1.0 - target_fpr
    )

    return float(threshold)


def summarize_scores(
    normal_scores,
    anomaly_scores,
    scenario,
    severity,
):
    """
    Produit les statistiques de séparation entre normal et anomalie.
    """

    normal_scores = np.asarray(normal_scores)
    anomaly_scores = np.asarray(anomaly_scores)

    roc_auc = roc_auc_score(
        np.concatenate(
            [
                np.zeros(len(normal_scores)),
                np.ones(len(anomaly_scores)),
            ]
        ),
        np.concatenate(
            [
                normal_scores,
                anomaly_scores,
            ]
        ),
    )

    pr_auc = average_precision_score(
        np.concatenate(
            [
                np.zeros(len(normal_scores)),
                np.ones(len(anomaly_scores)),
            ]
        ),
        np.concatenate(
            [
                normal_scores,
                anomaly_scores,
            ]
        ),
    )

    normal_stats = percentile_dict(normal_scores)
    anomaly_stats = percentile_dict(anomaly_scores)

    # ---------------------------------------------------------------
    # Différence de médiane
    # ---------------------------------------------------------------

    median_shift = (
        anomaly_stats["q50"]
        - normal_stats["q50"]
    )

    # ---------------------------------------------------------------
    # Séparation relative
    # ---------------------------------------------------------------

    normal_q95 = normal_stats["q95"]

    anomaly_q50 = anomaly_stats["q50"]

    if normal_q95 != 0:

        median_vs_normal_q95 = (
            anomaly_q50 / normal_q95
        )

    else:

        median_vs_normal_q95 = np.nan

    return {
        "scenario": scenario,
        "severity": severity,

        "normal_n": normal_stats["n"],
        "anomaly_n": anomaly_stats["n"],

        "normal_min": normal_stats["min"],
        "normal_q50": normal_stats["q50"],
        "normal_q90": normal_stats["q90"],
        "normal_q95": normal_stats["q95"],
        "normal_q99": normal_stats["q99"],
        "normal_max": normal_stats["max"],
        "normal_mean": normal_stats["mean"],
        "normal_std": normal_stats["std"],

        "anomaly_min": anomaly_stats["min"],
        "anomaly_q50": anomaly_stats["q50"],
        "anomaly_q90": anomaly_stats["q90"],
        "anomaly_q95": anomaly_stats["q95"],
        "anomaly_q99": anomaly_stats["q99"],
        "anomaly_max": anomaly_stats["max"],
        "anomaly_mean": anomaly_stats["mean"],
        "anomaly_std": anomaly_stats["std"],

        "median_shift": median_shift,
        "anomaly_median_vs_normal_q95": median_vs_normal_q95,

        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
    }


# ============================================================================
# CHARGEMENT
# ============================================================================

print("=" * 78)
print("ANALYSE DES DISTRIBUTIONS DE SCORES")
print("=" * 78)

print()
print("PROTOCOLE :")
print("- X_train : utilisé uniquement pour entraîner Isolation Forest")
print("- X_val   : validation propre")
print("- Benchmarks synthétiques : analyse")
print("- X_test / Traffic2 : NON chargé")
print()


# ============================================================================
# 1. DONNEES
# ============================================================================

print("=" * 78)
print("1. DONNEES")
print("=" * 78)

X_train = np.load(X_TRAIN_PATH)
X_val = np.load(X_VAL_PATH)

print(f"X_train : {X_train.shape}")
print(f"X_val   : {X_val.shape}")

if X_train.shape[1] != X_val.shape[1]:
    raise ValueError(
        "X_train et X_val n'ont pas le même nombre de features."
    )

print("[OK] Données valides.")


# ============================================================================
# 2. ENTRAINEMENT
# ============================================================================

print()
print("=" * 78)
print("2. ENTRAINEMENT DU MODELE")
print("=" * 78)

print(f"Modèle : {MODEL_NAME}")

model = IsolationForest(
    **MODEL_PARAMS
)

model.fit(X_train)

print("[OK] Isolation Forest entraîné.")


# ============================================================================
# 3. SCORES VALIDATION PROPRE
# ============================================================================

print()
print("=" * 78)
print("3. SCORES VALIDATION PROPRE")
print("=" * 78)

# decision_function :
# plus élevé = plus normal
#
# On inverse :
# anomaly_score = -decision_function
#
# plus élevé = plus anomalie

val_scores = -model.decision_function(X_val)

print(
    f"min    = {val_scores.min():.6f}"
)

print(
    f"median = {np.median(val_scores):.6f}"
)

print(
    f"q90    = {np.quantile(val_scores, 0.90):.6f}"
)

print(
    f"q95    = {np.quantile(val_scores, 0.95):.6f}"
)

print(
    f"q99    = {np.quantile(val_scores, 0.99):.6f}"
)

print(
    f"max    = {val_scores.max():.6f}"
)


# ============================================================================
# 4. SEUILS
# ============================================================================

print()
print("=" * 78)
print("4. SEUILS DE REFERENCE")
print("=" * 78)

thresholds = {}

for target_fpr in TARGET_FPRS:

    threshold = get_threshold_from_clean_scores(
        val_scores,
        target_fpr
    )

    thresholds[target_fpr] = threshold

    print(
        f"FPR cible = {target_fpr:.0%} "
        f"-> seuil = {threshold:.6f}"
    )


# ============================================================================
# 5. BENCHMARKS
# ============================================================================

print()
print("=" * 78)
print("5. CHARGEMENT DES BENCHMARKS")
print("=" * 78)

benchmark_files = find_benchmark_files()

print(
    f"[OK] {len(benchmark_files)} benchmarks trouvés."
)

expected_benchmarks = len(SCENARIOS) * len(SEVERITIES)

if len(benchmark_files) != expected_benchmarks:

    raise RuntimeError(
        f"Nombre de benchmarks incorrect : "
        f"{len(benchmark_files)} / {expected_benchmarks}"
    )


# ============================================================================
# 6. SCORES DES BENCHMARKS
# ============================================================================

print()
print("=" * 78)
print("6. CALCUL DES SCORES")
print("=" * 78)

all_results = []
threshold_results = []

benchmark_score_cache = {}

for benchmark in benchmark_files:

    scenario = benchmark["scenario"]
    severity = benchmark["severity"]

    x_path = benchmark["x_path"]
    y_path = benchmark["y_path"]

    print()
    print(
        f"{scenario:32s} | {severity:6s}"
    )

    X_bench = np.load(x_path)
    y_bench = np.load(y_path)

    print(
        f"  X : {X_bench.shape}"
    )

    print(
        f"  y : {y_bench.shape}"
    )

    if len(X_bench) != len(y_bench):

        raise ValueError(
            f"Taille X/y incompatible pour "
            f"{scenario} {severity}"
        )

    # ---------------------------------------------------------------
    # Vérification des labels
    # ---------------------------------------------------------------

    unique_labels = np.unique(y_bench)

    if not set(unique_labels).issubset({0, 1}):

        raise ValueError(
            f"Labels inattendus : {unique_labels}"
        )

    # ---------------------------------------------------------------
    # Scores
    # ---------------------------------------------------------------

    scores = -model.decision_function(X_bench)

    benchmark_score_cache[
        (scenario, severity)
    ] = scores

    normal_scores = scores[y_bench == 0]
    anomaly_scores = scores[y_bench == 1]

    # ---------------------------------------------------------------
    # Statistiques
    # ---------------------------------------------------------------

    result = summarize_scores(
        normal_scores=normal_scores,
        anomaly_scores=anomaly_scores,
        scenario=scenario,
        severity=severity,
    )

    all_results.append(result)

    # ---------------------------------------------------------------
    # Dépassement des seuils
    # ---------------------------------------------------------------

    for target_fpr, threshold in thresholds.items():

        normal_predictions = (
            normal_scores >= threshold
        )

        anomaly_predictions = (
            anomaly_scores >= threshold
        )

        fpr = np.mean(
            normal_predictions
        )

        recall = np.mean(
            anomaly_predictions
        )

        threshold_results.append(
            {
                "scenario": scenario,
                "severity": severity,
                "target_fpr": target_fpr,
                "threshold": threshold,

                "normal_n": len(normal_scores),
                "anomaly_n": len(anomaly_scores),

                "normal_above_threshold": int(
                    normal_predictions.sum()
                ),

                "anomaly_above_threshold": int(
                    anomaly_predictions.sum()
                ),

                "observed_fpr": float(fpr),
                "observed_recall": float(recall),

                "normal_q95": float(
                    np.quantile(
                        normal_scores,
                        0.95
                    )
                ),

                "anomaly_q50": float(
                    np.quantile(
                        anomaly_scores,
                        0.50
                    )
                ),

                "anomaly_q90": float(
                    np.quantile(
                        anomaly_scores,
                        0.90
                    )
                ),

                "anomaly_q95": float(
                    np.quantile(
                        anomaly_scores,
                        0.95
                    )
                ),

                "anomaly_q99": float(
                    np.quantile(
                        anomaly_scores,
                        0.99
                    )
                ),
            }
        )

    print(
        f"  ROC-AUC : {result['roc_auc']:.4f}"
    )

    print(
        f"  PR-AUC  : {result['pr_auc']:.4f}"
    )

    print(
        f"  Normal Q95 : "
        f"{result['normal_q95']:.6f}"
    )

    print(
        f"  Anomaly Q50 : "
        f"{result['anomaly_q50']:.6f}"
    )

    print(
        f"  Anomaly Q95 : "
        f"{result['anomaly_q95']:.6f}"
    )


# ============================================================================
# 7. DATAFRAMES
# ============================================================================

summary_df = pd.DataFrame(
    all_results
)

threshold_df = pd.DataFrame(
    threshold_results
)

# ============================================================================
# 8. ANALYSE PAR SCENARIO
# ============================================================================

scenario_rows = []

for scenario in SCENARIOS:

    subset = summary_df[
        summary_df["scenario"] == scenario
    ].copy()

    scenario_rows.append(
        {
            "scenario": scenario,

            "mean_roc_auc": subset[
                "roc_auc"
            ].mean(),

            "mean_pr_auc": subset[
                "pr_auc"
            ].mean(),

            "low_roc_auc": subset.loc[
                subset["severity"] == "LOW",
                "roc_auc"
            ].iloc[0],

            "medium_roc_auc": subset.loc[
                subset["severity"] == "MEDIUM",
                "roc_auc"
            ].iloc[0],

            "high_roc_auc": subset.loc[
                subset["severity"] == "HIGH",
                "roc_auc"
            ].iloc[0],

            "low_pr_auc": subset.loc[
                subset["severity"] == "LOW",
                "pr_auc"
            ].iloc[0],

            "medium_pr_auc": subset.loc[
                subset["severity"] == "MEDIUM",
                "pr_auc"
            ].iloc[0],

            "high_pr_auc": subset.loc[
                subset["severity"] == "HIGH",
                "pr_auc"
            ].iloc[0],
        }
    )

scenario_df = pd.DataFrame(
    scenario_rows
)


# ============================================================================
# 9. AFFICHAGE
# ============================================================================

print()
print("=" * 78)
print("7. RESUME DES DISTRIBUTIONS")
print("=" * 78)

display_columns = [
    "scenario",
    "severity",
    "normal_q50",
    "normal_q95",
    "normal_q99",
    "anomaly_q50",
    "anomaly_q95",
    "anomaly_q99",
    "roc_auc",
    "pr_auc",
]

print(
    summary_df[
        display_columns
    ].to_string(index=False)
)


print()
print("=" * 78)
print("8. SEUILS VS DISTRIBUTIONS")
print("=" * 78)

for target_fpr in TARGET_FPRS:

    print()
    print(
        f"FPR CIBLE = {target_fpr:.0%}"
    )

    subset = threshold_df[
        threshold_df["target_fpr"] == target_fpr
    ]

    cols = [
        "scenario",
        "severity",
        "threshold",
        "anomaly_q50",
        "anomaly_q90",
        "anomaly_q95",
        "anomaly_q99",
        "observed_recall",
    ]

    print(
        subset[cols].to_string(
            index=False
        )
    )


# ============================================================================
# 10. GRAPHIQUE GLOBAL
# ============================================================================

print()
print("=" * 78)
print("9. GENERATION DES GRAPHIQUES")
print("=" * 78)


# ---------------------------------------------------------------------------
# Graphique 1 : distributions globales par scénario / sévérité
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(14, 8)
)

normal_scores_for_plot = val_scores

ax.hist(
    normal_scores_for_plot,
    bins=80,
    density=True,
    alpha=0.45,
    label="Validation normale",
)

for scenario in SCENARIOS:

    for severity in SEVERITIES:

        scores = benchmark_score_cache[
            (scenario, severity)
        ]

        anomaly_scores = scores[
            np.load(
                next(
                    b["y_path"]
                    for b in benchmark_files
                    if b["scenario"] == scenario
                    and b["severity"] == severity
                )
            ) == 1
        ]

        ax.hist(
            anomaly_scores,
            bins=60,
            density=True,
            histtype="step",
            linewidth=1.5,
            label=f"{scenario} - {severity}",
        )

ax.set_title(
    "Distribution des scores d'anomalie"
)

ax.set_xlabel(
    "Anomaly score (-decision_function)"
)

ax.set_ylabel(
    "Densité"
)

ax.legend(
    fontsize=7,
    loc="upper right",
)

ax.grid(
    alpha=0.25
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "score_distributions_all.png",
    dpi=200,
)

plt.close(fig)


# ---------------------------------------------------------------------------
# Graphique 2 : distributions par scénario
# ---------------------------------------------------------------------------

for scenario in SCENARIOS:

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    ax.hist(
        val_scores,
        bins=80,
        density=True,
        alpha=0.45,
        label="Validation normale",
    )

    for severity in SEVERITIES:

        scores = benchmark_score_cache[
            (scenario, severity)
        ]

        # retrouver labels
        benchmark = next(
            b for b in benchmark_files
            if b["scenario"] == scenario
            and b["severity"] == severity
        )

        y = np.load(
            benchmark["y_path"]
        )

        anomaly_scores = scores[
            y == 1
        ]

        ax.hist(
            anomaly_scores,
            bins=60,
            density=True,
            histtype="step",
            linewidth=2,
            label=severity,
        )

    # Seuils
    for target_fpr, threshold in thresholds.items():

        ax.axvline(
            threshold,
            linestyle="--",
            linewidth=1.5,
            label=f"Seuil FPR {target_fpr:.0%}",
        )

    ax.set_title(
        f"Distribution des scores - {scenario}"
    )

    ax.set_xlabel(
        "Anomaly score"
    )

    ax.set_ylabel(
        "Densité"
    )

    ax.legend(
        fontsize=8
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    filename = (
        "score_distribution_"
        + scenario.lower()
        + ".png"
    )

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
    )

    plt.close(fig)


# ============================================================================
# 11. BOXPLOTS
# ============================================================================

for scenario in SCENARIOS:

    data = [
        val_scores
    ]

    labels = [
        "NORMAL"
    ]

    for severity in SEVERITIES:

        scores = benchmark_score_cache[
            (scenario, severity)
        ]

        benchmark = next(
            b for b in benchmark_files
            if b["scenario"] == scenario
            and b["severity"] == severity
        )

        y = np.load(
            benchmark["y_path"]
        )

        data.append(
            scores[y == 1]
        )

        labels.append(
            severity
        )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.boxplot(
        data,
        labels=labels,
        showfliers=False,
    )

    ax.set_title(
        f"Comparaison des scores - {scenario}"
    )

    ax.set_ylabel(
        "Anomaly score"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    filename = (
        "score_boxplot_"
        + scenario.lower()
        + ".png"
    )

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
    )

    plt.close(fig)


# ============================================================================
# 12. CDF
# ============================================================================

for scenario in SCENARIOS:

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    sorted_normal = np.sort(
        val_scores
    )

    y_normal = np.arange(
        1,
        len(sorted_normal) + 1
    ) / len(sorted_normal)

    ax.plot(
        sorted_normal,
        y_normal,
        linewidth=2,
        label="Validation normale",
    )

    for severity in SEVERITIES:

        scores = benchmark_score_cache[
            (scenario, severity)
        ]

        benchmark = next(
            b for b in benchmark_files
            if b["scenario"] == scenario
            and b["severity"] == severity
        )

        y = np.load(
            benchmark["y_path"]
        )

        anomaly_scores = np.sort(
            scores[y == 1]
        )

        y_anomaly = np.arange(
            1,
            len(anomaly_scores) + 1
        ) / len(anomaly_scores)

        ax.plot(
            anomaly_scores,
            y_anomaly,
            linewidth=2,
            label=f"Anomalies {severity}",
        )

    for target_fpr, threshold in thresholds.items():

        ax.axvline(
            threshold,
            linestyle="--",
            linewidth=1.3,
            label=f"Seuil {target_fpr:.0%}",
        )

    ax.set_title(
        f"CDF des scores - {scenario}"
    )

    ax.set_xlabel(
        "Anomaly score"
    )

    ax.set_ylabel(
        "Proportion cumulée"
    )

    ax.legend(
        fontsize=8
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    filename = (
        "score_cdf_"
        + scenario.lower()
        + ".png"
    )

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
    )

    plt.close(fig)


# ============================================================================
# 13. SCORE DE SEPARATION
# ============================================================================

fig, ax = plt.subplots(
    figsize=(12, 7)
)

for scenario in SCENARIOS:

    subset = summary_df[
        summary_df["scenario"] == scenario
    ].copy()

    subset = subset.set_index(
        "severity"
    )

    values = [
        subset.loc["LOW", "roc_auc"],
        subset.loc["MEDIUM", "roc_auc"],
        subset.loc["HIGH", "roc_auc"],
    ]

    ax.plot(
        SEVERITIES,
        values,
        marker="o",
        linewidth=2,
        label=scenario,
    )

ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1.2,
    label="ROC-AUC = 0.5",
)

ax.set_title(
    "Evolution du pouvoir de discrimination avec la sévérité"
)

ax.set_xlabel(
    "Sévérité de l'injection"
)

ax.set_ylabel(
    "ROC-AUC"
)

ax.grid(
    alpha=0.25
)

ax.legend(
    fontsize=8
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "score_separation_by_scenario.png",
    dpi=200,
)

plt.close(fig)


# ============================================================================
# 14. SAUVEGARDE CSV
# ============================================================================

summary_path = (
    INJECTION_DIR /
    "score_distribution_summary.csv"
)

scenario_path = (
    INJECTION_DIR /
    "score_distribution_by_scenario.csv"
)

threshold_path = (
    INJECTION_DIR /
    "score_threshold_crossing.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)

scenario_df.to_csv(
    scenario_path,
    index=False,
)

threshold_df.to_csv(
    threshold_path,
    index=False,
)


# ============================================================================
# 15. JSON
# ============================================================================

json_summary = {
    "model": MODEL_NAME,

    "model_parameters": MODEL_PARAMS,

    "protocol": {
        "x_train_loaded": True,
        "x_val_loaded": True,
        "x_test_loaded": False,
        "traffic2_loaded": False,
        "synthetic_benchmarks_used": True,
    },

    "thresholds": {
        f"{int(fpr * 100)}%": threshold
        for fpr, threshold
        in thresholds.items()
    },

    "validation_score_distribution":
        percentile_dict(val_scores),

    "scenario_results":
        all_results,

    "scenario_summary":
        scenario_df.to_dict(
            orient="records"
        ),
}


json_path = (
    INJECTION_DIR /
    "score_distribution_summary.json"
)

with open(
    json_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        json_summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================================
# 16. CONTROLES FINAUX
# ============================================================================

print()
print("=" * 78)
print("10. CONTROLES FINAUX")
print("=" * 78)

print(
    "[OK] Isolation Forest entraîné uniquement sur X_train."
)

print(
    "[OK] Distribution normale calculée sur X_val propre."
)

print(
    "[OK] 12 benchmarks synthétiques analysés."
)

print(
    "[OK] X_test / Traffic2 NON chargé."
)

print(
    "[OK] Aucun fichier original modifié."
)

print()
print("Fichiers CSV :")

print(
    f"  {summary_path}"
)

print(
    f"  {scenario_path}"
)

print(
    f"  {threshold_path}"
)

print()
print("JSON :")

print(
    f"  {json_path}"
)

print()
print("Graphiques :")

print(
    f"  {OUTPUT_DIR}"
)

print()
print("=" * 78)
print("ANALYSE TERMINEE")
print("=" * 78)