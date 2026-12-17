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
OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "isolation_forest_tuning",
    "stability"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# CHARGEMENT
# IMPORTANT : PAS DE TEST
# ============================================================

X_train = np.load(
    os.path.join(SPLIT_DIR, "X_train.npy")
)

X_val = np.load(
    os.path.join(SPLIT_DIR, "X_val.npy")
)

print("=" * 70)
print("ISOLATION FOREST - STABILITY TEST")
print("=" * 70)

print(f"X_train : {X_train.shape}")
print(f"X_val   : {X_val.shape}")
print("X_test  : NON CHARGE")


# ============================================================
# CONFIGURATIONS
# ============================================================

CONFIGS = [
    {
        "name": "IF_200_1024_1.0",
        "n_estimators": 200,
        "max_samples": 1024,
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
]


SEEDS = [42, 123, 456, 789]


# ============================================================
# SCORE
# ============================================================

def anomaly_score(model, X):
    return -model.score_samples(X)


# ============================================================
# TEST DE STABILITE
# ============================================================

all_results = []


for config in CONFIGS:

    print("\n")
    print("=" * 70)
    print(config["name"])
    print("=" * 70)

    train_scores = {}
    val_scores = {}

    # --------------------------------------------------------
    # Entraînement avec plusieurs seeds
    # --------------------------------------------------------

    for seed in SEEDS:

        print(f"Seed {seed}...")

        model = IsolationForest(
            n_estimators=config["n_estimators"],
            max_samples=config["max_samples"],
            max_features=config["max_features"],
            contamination="auto",
            random_state=seed,
            n_jobs=-1
        )

        model.fit(X_train)

        train_scores[seed] = anomaly_score(
            model,
            X_train
        )

        val_scores[seed] = anomaly_score(
            model,
            X_val
        )

    # --------------------------------------------------------
    # Comparaison des seeds
    # --------------------------------------------------------

    seed_pairs = []

    for i in range(len(SEEDS)):
        for j in range(i + 1, len(SEEDS)):

            seed_a = SEEDS[i]
            seed_b = SEEDS[j]

            corr_train, _ = spearmanr(
                train_scores[seed_a],
                train_scores[seed_b]
            )

            corr_val, _ = spearmanr(
                val_scores[seed_a],
                val_scores[seed_b]
            )

            seed_pairs.append({
                "configuration": config["name"],
                "seed_a": seed_a,
                "seed_b": seed_b,
                "spearman_train": corr_train,
                "spearman_val": corr_val
            })

    pairs_df = pd.DataFrame(seed_pairs)

    # --------------------------------------------------------
    # Moyennes
    # --------------------------------------------------------

    mean_train_corr = pairs_df["spearman_train"].mean()
    min_train_corr = pairs_df["spearman_train"].min()

    mean_val_corr = pairs_df["spearman_val"].mean()
    min_val_corr = pairs_df["spearman_val"].min()

    print("\nStabilité des scores :")

    print(
        f"Train - Spearman moyen : {mean_train_corr:.6f}"
    )

    print(
        f"Train - Spearman minimum : {min_train_corr:.6f}"
    )

    print(
        f"Validation - Spearman moyen : {mean_val_corr:.6f}"
    )

    print(
        f"Validation - Spearman minimum : {min_val_corr:.6f}"
    )

    all_results.append({
        "configuration": config["name"],
        "train_spearman_mean": mean_train_corr,
        "train_spearman_min": min_train_corr,
        "val_spearman_mean": mean_val_corr,
        "val_spearman_min": min_val_corr
    })

    pairs_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{config['name']}_seed_pairs.csv"
        ),
        index=False
    )


# ============================================================
# RESULTATS FINAUX
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="val_spearman_mean",
    ascending=False
)

print("\n")
print("=" * 70)
print("RESULTATS FINAUX - STABILITE")
print("=" * 70)

print(
    results_df.to_string(index=False)
)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "stability_results.csv"
    ),
    index=False
)

print("\nRésultats sauvegardés dans :")
print(
    os.path.join(
        OUTPUT_DIR,
        "stability_results.csv"
    )
)