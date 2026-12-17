from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
)

SPLIT_DIR = (
    BASE_DIR
    / "data_filtered"
    / "splits"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data_filtered"
    / "isolation_forest"
)


# ============================================================
# PARAMÈTRES BASELINE
# ============================================================

N_ESTIMATORS = 200
MAX_SAMPLES = 256
MAX_FEATURES = 1.0
RANDOM_STATE = 42


# ============================================================
# CHARGEMENT
# ============================================================

def load_data():

    X_train = np.load(
        SPLIT_DIR / "X_train.npy"
    )

    X_val = np.load(
        SPLIT_DIR / "X_val.npy"
    )

    X_test = np.load(
        SPLIT_DIR / "X_test.npy"
    )

    train_sessions = pd.read_parquet(
        SPLIT_DIR / "train_sessions.parquet"
    )

    val_sessions = pd.read_parquet(
        SPLIT_DIR / "validation_sessions.parquet"
    )

    test_sessions = pd.read_parquet(
        SPLIT_DIR / "test_sessions.parquet"
    )

    feature_names = pd.read_csv(
        SPLIT_DIR / "feature_names.csv"
    )

    return (
        X_train,
        X_val,
        X_test,
        train_sessions,
        val_sessions,
        test_sessions,
        feature_names,
    )


# ============================================================
# CONTRÔLES
# ============================================================

def check_data(
    X_train,
    X_val,
    X_test,
    feature_names,
):

    print("=" * 70)
    print("CONTRÔLE DES DONNÉES")
    print("=" * 70)

    print(
        f"X_train : {X_train.shape}"
    )

    print(
        f"X_val   : {X_val.shape}"
    )

    print(
        f"X_test  : {X_test.shape}"
    )

    print(
        f"Features : {len(feature_names)}"
    )

    if X_train.shape[1] != len(feature_names):
        raise ValueError(
            "Nombre de features incohérent."
        )

    if X_val.shape[1] != X_train.shape[1]:
        raise ValueError(
            "Train et Validation n'ont pas le même nombre de features."
        )

    if X_test.shape[1] != X_train.shape[1]:
        raise ValueError(
            "Train et Test n'ont pas le même nombre de features."
        )

    for name, X in [
        ("TRAIN", X_train),
        ("VALIDATION", X_val),
        ("TEST", X_test),
    ]:

        if np.isnan(X).any():
            raise ValueError(
                f"{name}: NaN détecté."
            )

        if np.isinf(X).any():
            raise ValueError(
                f"{name}: Inf détecté."
            )

    print("\nContrôles OK.")


# ============================================================
# ENTRAÎNEMENT
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("ISOLATION FOREST — BASELINE")
    print("=" * 70)

    (
        X_train,
        X_val,
        X_test,
        train_sessions,
        val_sessions,
        test_sessions,
        feature_names,
    ) = load_data()

    check_data(
        X_train,
        X_val,
        X_test,
        feature_names,
    )

    # ========================================================
    # MODÈLE
    # ========================================================

    print("\n" + "=" * 70)
    print("PARAMÈTRES")
    print("=" * 70)

    print(
        f"n_estimators  = {N_ESTIMATORS}"
    )

    print(
        f"max_samples   = {MAX_SAMPLES}"
    )

    print(
        f"max_features  = {MAX_FEATURES}"
    )

    print(
        f"random_state  = {RANDOM_STATE}"
    )

    print(
        "contamination = non utilisée pour le calcul des scores"
    )

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples=MAX_SAMPLES,
        max_features=MAX_FEATURES,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # ========================================================
    # APPRENTISSAGE
    # ========================================================

    print("\n" + "=" * 70)
    print("ENTRAÎNEMENT")
    print("=" * 70)

    model.fit(X_train)

    print("Isolation Forest entraînée.")

    # ========================================================
    # SCORES
    # ========================================================

    print("\n" + "=" * 70)
    print("CALCUL DES SCORES")
    print("=" * 70)

    train_score = -model.score_samples(
        X_train
    )

    val_score = -model.score_samples(
        X_val
    )

    test_score = -model.score_samples(
        X_test
    )

    # ========================================================
    # STATISTIQUES
    # ========================================================

    def print_score_stats(
        name,
        scores,
    ):

        print(f"\n{name}")

        print(
            f"min    : {np.min(scores):.6f}"
        )

        print(
            f"q01    : {np.quantile(scores, 0.01):.6f}"
        )

        print(
            f"q05    : {np.quantile(scores, 0.05):.6f}"
        )

        print(
            f"q25    : {np.quantile(scores, 0.25):.6f}"
        )

        print(
            f"median : {np.median(scores):.6f}"
        )

        print(
            f"q75    : {np.quantile(scores, 0.75):.6f}"
        )

        print(
            f"q95    : {np.quantile(scores, 0.95):.6f}"
        )

        print(
            f"q99    : {np.quantile(scores, 0.99):.6f}"
        )

        print(
            f"max    : {np.max(scores):.6f}"
        )

    print_score_stats(
        "TRAIN",
        train_score,
    )

    print_score_stats(
        "VALIDATION",
        val_score,
    )

    print_score_stats(
        "TEST",
        test_score,
    )

    # ========================================================
    # COMPARAISON DES DISTRIBUTIONS
    # ========================================================

    print("\n" + "=" * 70)
    print("COMPARAISON DES SCORES")
    print("=" * 70)

    print(
        "\nMédianes :"
    )

    print(
        f"TRAIN      : {np.median(train_score):.6f}"
    )

    print(
        f"VALIDATION : {np.median(val_score):.6f}"
    )

    print(
        f"TEST       : {np.median(test_score):.6f}"
    )

    print(
        "\nQ95 :"
    )

    print(
        f"TRAIN      : {np.quantile(train_score, 0.95):.6f}"
    )

    print(
        f"VALIDATION : {np.quantile(val_score, 0.95):.6f}"
    )

    print(
        f"TEST       : {np.quantile(test_score, 0.95):.6f}"
    )

    # ========================================================
    # SAUVEGARDE DES SCORES
    # ========================================================

    print("\n" + "=" * 70)
    print("SAUVEGARDE")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_results = train_sessions.copy()
    train_results["anomaly_score"] = train_score

    val_results = val_sessions.copy()
    val_results["anomaly_score"] = val_score

    test_results = test_sessions.copy()
    test_results["anomaly_score"] = test_score

    train_results.to_parquet(
        OUTPUT_DIR / "train_scores.parquet",
        index=False
    )

    val_results.to_parquet(
        OUTPUT_DIR / "validation_scores.parquet",
        index=False
    )

    test_results.to_parquet(
        OUTPUT_DIR / "test_scores.parquet",
        index=False
    )

    print(
        f"Résultats sauvegardés dans : {OUTPUT_DIR}"
    )

    print("\n" + "=" * 70)
    print("BASELINE TERMINÉE")
    print("=" * 70)


if __name__ == "__main__":
    main()