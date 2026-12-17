from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


# ============================================================
# CHEMINS REELS DU PROJET
# ============================================================

BASE_DIR = Path(".")

TRAIN_SESSIONS = (
    BASE_DIR
    / "data_filtered"
    / "processed"
    / "train_sessions_features.parquet"
)

X_VAL_PATH = (
    BASE_DIR
    / "data_filtered"
    / "splits"
    / "X_val.npy"
)

OUTPUT_JSON = BASE_DIR / "if300_threshold_calibration.json"


# ============================================================
# PARAMETRES IF300
# ============================================================

IF_PARAMS = {
    "n_estimators": 300,
    "max_samples": 256,
    "max_features": 1.0,
    "contamination": "auto",
    "random_state": 42,
    "n_jobs": -1,
}


# ============================================================
# CONFIGURATION DU SEUIL
# ============================================================

# Même protocole que celui utilisé pour IF200 :
# seuil = Q99 des anomaly scores sur validation propre.

CALIBRATION_QUANTILE = 0.99

# Seuil IF200 déjà calibré
IF200_THRESHOLD = 0.133472


# ============================================================
# VERIFICATION
# ============================================================

def check_paths():

    print("=" * 70)
    print("VERIFICATION DES FICHIERS")
    print("=" * 70)

    paths = {
        "train_sessions_features": TRAIN_SESSIONS,
        "X_val": X_VAL_PATH,
    }

    missing = []

    for name, path in paths.items():

        if path.exists():
            print(f"OK       {name:30s} -> {path}")
        else:
            print(f"MISSING  {name:30s} -> {path}")
            missing.append(path)

    if missing:

        print("\nFichiers manquants :")

        for path in missing:
            print(f"  - {path}")

        raise FileNotFoundError(
            "\nImpossible de continuer : fichiers nécessaires absents."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("CALIBRATION DU SEUIL - ISOLATION FOREST IF300")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Vérification
    # --------------------------------------------------------

    check_paths()

    # --------------------------------------------------------
    # 2. Chargement TRAIN
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("[1/5] CHARGEMENT DES DONNEES TRAIN")
    print("=" * 70)

    train_df = pd.read_parquet(TRAIN_SESSIONS)

    print(f"Train dataframe : {train_df.shape}")

    # --------------------------------------------------------
    # 3. Chargement VALIDATION
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("[2/5] CHARGEMENT DE LA VALIDATION")
    print("=" * 70)

    X_val = np.load(X_VAL_PATH)

    print(f"X_val : {X_val.shape}")

    # --------------------------------------------------------
    # 4. Construire X_train
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("[3/5] PREPARATION DE X_TRAIN")
    print("=" * 70)

    # Le parquet contient les features finales utilisées
    # pour l'entraînement.

    X_train = train_df.to_numpy(dtype=np.float64)

    print(f"X_train : {X_train.shape}")

    # --------------------------------------------------------
    # Vérifications
    # --------------------------------------------------------

    print("\nVérifications :")

    if X_train.ndim != 2:
        raise ValueError(
            f"X_train doit être 2D. Shape obtenue : {X_train.shape}"
        )

    if X_val.ndim != 2:
        raise ValueError(
            f"X_val doit être 2D. Shape obtenue : {X_val.shape}"
        )

    if X_train.shape[1] != X_val.shape[1]:

        raise ValueError(
            "Le nombre de features est différent entre TRAIN et VALIDATION :\n"
            f"  X_train : {X_train.shape[1]}\n"
            f"  X_val   : {X_val.shape[1]}"
        )

    if not np.isfinite(X_train).all():

        raise ValueError(
            "X_train contient des NaN ou des valeurs infinies."
        )

    if not np.isfinite(X_val).all():

        raise ValueError(
            "X_val contient des NaN ou des valeurs infinies."
        )

    print(f"Nombre de features : {X_train.shape[1]}")
    print("NaN / inf TRAIN : OK")
    print("NaN / inf VAL   : OK")

    if X_train.shape[1] != 37:

        print(
            f"\nATTENTION : on attendait 37 features, "
            f"mais on en trouve {X_train.shape[1]}."
        )

    else:

        print("37 features : OK")

    # --------------------------------------------------------
    # 5. Entraînement IF300
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("[4/5] ENTRAINEMENT IF300")
    print("=" * 70)

    print("\nParamètres :")

    for key, value in IF_PARAMS.items():
        print(f"  {key:20s}: {value}")

    model = IsolationForest(**IF_PARAMS)

    model.fit(X_train)

    print("\nIF300 entraîné avec succès.")

    # --------------------------------------------------------
    # 6. Scores validation
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("[5/5] CALIBRATION DU SEUIL")
    print("=" * 70)

    # sklearn :
    #
    # decision_function élevé = plus normal
    # decision_function faible = plus anormal
    #
    # Convention du projet :
    #
    # anomaly_score élevé = plus anormal
    #
    # Donc :
    #
    # anomaly_score = -decision_function()

    decision_scores = model.decision_function(X_val)

    anomaly_scores = -decision_scores

    # --------------------------------------------------------
    # Quantiles
    # --------------------------------------------------------

    q90 = np.quantile(anomaly_scores, 0.90)
    q95 = np.quantile(anomaly_scores, 0.95)
    q99 = np.quantile(anomaly_scores, 0.99)
    q995 = np.quantile(anomaly_scores, 0.995)
    q999 = np.quantile(anomaly_scores, 0.999)

    threshold = q99

    # --------------------------------------------------------
    # Nombre de sessions détectées
    # --------------------------------------------------------

    predicted_anomaly = anomaly_scores >= threshold

    n_anomalies = int(predicted_anomaly.sum())

    anomaly_rate = n_anomalies / len(anomaly_scores)

    # --------------------------------------------------------
    # Affichage
    # --------------------------------------------------------

    print("\nDistribution des anomaly scores :")

    print(f"  Minimum : {anomaly_scores.min():.6f}")
    print(f"  Q90     : {q90:.6f}")
    print(f"  Q95     : {q95:.6f}")
    print(f"  Q99     : {q99:.6f}")
    print(f"  Q99.5   : {q995:.6f}")
    print(f"  Q99.9   : {q999:.6f}")
    print(f"  Maximum : {anomaly_scores.max():.6f}")

    # --------------------------------------------------------
    # SEUIL FINAL
    # --------------------------------------------------------

    print("\n" + "-" * 70)

    print(
        f"SEUIL IF300 = Q99 = {threshold:.6f}"
    )

    print("-" * 70)

    print("\nApplication du seuil à la validation :")

    print(f"  Total validation      : {len(anomaly_scores)}")
    print(f"  Sessions détectées    : {n_anomalies}")
    print(f"  Taux de détection     : {anomaly_rate * 100:.4f}%")

    # --------------------------------------------------------
    # Comparaison IF200
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("COMPARAISON IF200 / IF300")
    print("=" * 70)

    print(f"IF200 threshold : {IF200_THRESHOLD:.6f}")
    print(f"IF300 threshold : {threshold:.6f}")

    difference = threshold - IF200_THRESHOLD

    print(f"Différence      : {difference:+.6f}")

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    results = {

        "model": "IF300",

        "parameters": IF_PARAMS,

        "calibration_method": "Q99_clean_validation",

        "calibration_quantile": CALIBRATION_QUANTILE,

        "threshold": float(threshold),

        "validation_size": int(len(anomaly_scores)),

        "validation_flagged": n_anomalies,

        "validation_flagged_rate": float(anomaly_rate),

        "score_statistics": {

            "min": float(anomaly_scores.min()),

            "q90": float(q90),

            "q95": float(q95),

            "q99": float(q99),

            "q99_5": float(q995),

            "q99_9": float(q999),

            "max": float(anomaly_scores.max()),
        },

        "reference_if200_threshold": IF200_THRESHOLD,
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )

    print("\nRésultat sauvegardé dans :")

    print(f"  {OUTPUT_JSON}")

    # --------------------------------------------------------
    # Résumé final
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CALIBRATION TERMINEE")
    print("=" * 70)

    print(
        f"\n>>> SEUIL OPERATIONNEL IF300 : {threshold:.6f}"
    )

    print(
        "\nCe seuil est maintenant calibré sur la validation propre."
    )

    print(
        "Il ne faut PAS le recalibrer avec les données synthétiques "
        "ou avec Traffic2."
    )


if __name__ == "__main__":
    main()