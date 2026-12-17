import os
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from scipy.stats import spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = "data_filtered"

SPLIT_DIR = os.path.join(BASE_DIR, "splits")
OUTPUT_DIR = os.path.join(BASE_DIR, "isolation_forest_tuning")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# CHARGEMENT
# IMPORTANT : PAS DE X_TEST
# ============================================================

X_train = np.load(
    os.path.join(SPLIT_DIR, "X_train.npy")
)

X_val = np.load(
    os.path.join(SPLIT_DIR, "X_val.npy")
)

train_sessions = pd.read_parquet(
    os.path.join(SPLIT_DIR, "train_sessions.parquet")
)

val_sessions = pd.read_parquet(
    os.path.join(SPLIT_DIR, "validation_sessions.parquet")
)

feature_names = pd.read_csv(
    os.path.join(SPLIT_DIR, "feature_names.csv")
)


print("=" * 70)
print("ISOLATION FOREST - TUNING")
print("=" * 70)

print(f"X_train : {X_train.shape}")
print(f"X_val   : {X_val.shape}")

print("\nAucun X_test chargé.")


# ============================================================
# CONFIGURATIONS À TESTER
# ============================================================

CONFIGS = [
    {
        "name": "IF_100_256_1.0",
        "n_estimators": 100,
        "max_samples": 256,
        "max_features": 1.0,
    },
    {
        "name": "IF_200_256_1.0",
        "n_estimators": 200,
        "max_samples": 256,
        "max_features": 1.0,
    },
    {
        "name": "IF_300_256_1.0",
        "n_estimators": 300,
        "max_samples": 256,
        "max_features": 1.0,
    },
    {
        "name": "IF_200_512_1.0",
        "n_estimators": 200,
        "max_samples": 512,
        "max_features": 1.0,
    },
    {
        "name": "IF_200_1024_1.0",
        "n_estimators": 200,
        "max_samples": 1024,
        "max_features": 1.0,
    },
    {
        "name": "IF_200_256_0.8",
        "n_estimators": 200,
        "max_samples": 256,
        "max_features": 0.8,
    },
    {
        "name": "IF_200_256_0.6",
        "n_estimators": 200,
        "max_samples": 256,
        "max_features": 0.6,
    },
]


# ============================================================
# FONCTION DE SCORE
# ============================================================

def anomaly_score(model, X):
    """
    Plus le score est élevé,
    plus l'observation est considérée comme anormale.
    """
    return -model.score_samples(X)


# ============================================================
# EVALUATION D'UNE CONFIGURATION
# ============================================================

def evaluate_configuration(config):

    print("\n" + "-" * 70)
    print(config["name"])
    print("-" * 70)

    model = IsolationForest(
        n_estimators=config["n_estimators"],
        max_samples=config["max_samples"],
        max_features=config["max_features"],
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    train_scores = anomaly_score(model, X_train)
    val_scores = anomaly_score(model, X_val)

    # --------------------------------------------------------
    # Statistiques
    # --------------------------------------------------------

    train_q = np.percentile(
        train_scores,
        [1, 5, 25, 50, 75, 95, 99]
    )

    val_q = np.percentile(
        val_scores,
        [1, 5, 25, 50, 75, 95, 99]
    )

    print("\nTrain quantiles:")
    print(train_q)

    print("\nValidation quantiles:")
    print(val_q)

    # --------------------------------------------------------
    # Différence de distribution
    # --------------------------------------------------------

    train_median = np.median(train_scores)
    val_median = np.median(val_scores)

    median_shift = abs(
        val_median - train_median
    )

    train_std = np.std(train_scores)

    normalized_shift = (
        median_shift / train_std
        if train_std > 0
        else np.nan
    )

    # --------------------------------------------------------
    # Corrélation des scores
    # --------------------------------------------------------
    #
    # On ne peut pas comparer directement Train et Validation
    # observation par observation car ce ne sont pas les mêmes
    # sessions.
    #
    # On mesure donc surtout la stabilité de la distribution
    # et, plus tard, la stabilité entre plusieurs seeds.
    # --------------------------------------------------------

    results = {
        "name": config["name"],
        "n_estimators": config["n_estimators"],
        "max_samples": config["max_samples"],
        "max_features": config["max_features"],

        "train_mean": np.mean(train_scores),
        "train_std": np.std(train_scores),
        "train_median": np.median(train_scores),

        "val_mean": np.mean(val_scores),
        "val_std": np.std(val_scores),
        "val_median": np.median(val_scores),

        "median_shift": median_shift,
        "normalized_median_shift": normalized_shift,

        "train_q01": train_q[0],
        "train_q05": train_q[1],
        "train_q25": train_q[2],
        "train_q50": train_q[3],
        "train_q75": train_q[4],
        "train_q95": train_q[5],
        "train_q99": train_q[6],

        "val_q01": val_q[0],
        "val_q05": val_q[1],
        "val_q25": val_q[2],
        "val_q50": val_q[3],
        "val_q75": val_q[4],
        "val_q95": val_q[5],
        "val_q99": val_q[6],
    }

    # Sauvegarde des scores uniquement Train/Validation
    pd.DataFrame({
        "anomaly_score": train_scores
    }).to_parquet(
        os.path.join(
            OUTPUT_DIR,
            f"{config['name']}_train_scores.parquet"
        )
    )

    pd.DataFrame({
        "anomaly_score": val_scores
    }).to_parquet(
        os.path.join(
            OUTPUT_DIR,
            f"{config['name']}_val_scores.parquet"
        )
    )

    return results


# ============================================================
# TUNING
# ============================================================

all_results = []

for config in CONFIGS:

    result = evaluate_configuration(config)

    all_results.append(result)


# ============================================================
# TABLEAU FINAL
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="normalized_median_shift"
)

print("\n")
print("=" * 70)
print("RESULTATS DU TUNING")
print("=" * 70)

print(
    results_df[
        [
            "name",
            "n_estimators",
            "max_samples",
            "max_features",
            "train_median",
            "val_median",
            "normalized_median_shift",
        ]
    ].to_string(index=False)
)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "tuning_results.csv"
    ),
    index=False
)

print("\nRésultats sauvegardés dans :")
print(
    os.path.join(
        OUTPUT_DIR,
        "tuning_results.csv"
    )
)