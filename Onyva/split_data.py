from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\A_ENSIAS\Stage\Stage d'été\Onyva")

PROCESSED_DIR = BASE_DIR / "data_filtered" / "processed"
OUTPUT_DIR = BASE_DIR / "data_filtered" / "splits"

TRAIN_SESSIONS_FILE = PROCESSED_DIR / "train_sessions_features.parquet"
TEST_SESSIONS_FILE = PROCESSED_DIR / "test_sessions_features.parquet"

X_TRAIN_FILE = PROCESSED_DIR / "X_train.npy"
X_TEST_FILE = PROCESSED_DIR / "X_test.npy"

FEATURE_NAMES_FILE = PROCESSED_DIR / "feature_names.csv"


# ============================================================
# PARAMÈTRE DU SPLIT
# ============================================================

# 80 % des sessions temporelles de Traffic1 -> TRAIN
# 20 % -> VALIDATION
TRAIN_RATIO = 0.80


# ============================================================
# FONCTIONS DE CONTRÔLE
# ============================================================

def check_required_files():
    files = [
        TRAIN_SESSIONS_FILE,
        TEST_SESSIONS_FILE,
        X_TRAIN_FILE,
        X_TEST_FILE,
        FEATURE_NAMES_FILE,
    ]

    missing = [str(path) for path in files if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Fichiers manquants :\n" +
            "\n".join(missing)
        )


def check_datetime_column(df, name):
    if "session_start_time" not in df.columns:
        raise ValueError(
            f"{name}: colonne 'session_start_time' absente."
        )

    df["session_start_time"] = pd.to_datetime(
        df["session_start_time"],
        errors="coerce",
        utc=True
    )

    n_invalid = df["session_start_time"].isna().sum()

    if n_invalid > 0:
        raise ValueError(
            f"{name}: {n_invalid} timestamps invalides."
        )

    return df


def check_alignment(df, X, name):
    if len(df) != len(X):
        raise ValueError(
            f"{name}: désalignement entre sessions et matrice.\n"
            f"Sessions : {len(df)}\n"
            f"Matrice  : {len(X)}"
        )


# ============================================================
# CHARGEMENT
# ============================================================

def main():

    print("=" * 70)
    print("SPLIT TEMPOREL TRAIN / VALIDATION / TEST")
    print("=" * 70)

    check_required_files()

    print("\n1. CHARGEMENT")

    train_sessions = pd.read_parquet(TRAIN_SESSIONS_FILE)
    test_sessions = pd.read_parquet(TEST_SESSIONS_FILE)

    X_traffic1 = np.load(X_TRAIN_FILE)
    X_traffic2 = np.load(X_TEST_FILE)

    feature_names = pd.read_csv(FEATURE_NAMES_FILE)

    print(f"Traffic1 sessions : {len(train_sessions):,}")
    print(f"Traffic2 sessions : {len(test_sessions):,}")

    print(f"X Traffic1 : {X_traffic1.shape}")
    print(f"X Traffic2 : {X_traffic2.shape}")

    # --------------------------------------------------------
    # Contrôle du nombre de features
    # --------------------------------------------------------

    n_features = len(feature_names)

    if X_traffic1.shape[1] != n_features:
        raise ValueError(
            "Nombre de features incohérent pour Traffic1."
        )

    if X_traffic2.shape[1] != n_features:
        raise ValueError(
            "Nombre de features incohérent pour Traffic2."
        )

    # --------------------------------------------------------
    # Contrôle alignement sessions / matrices
    # --------------------------------------------------------

    check_alignment(
        train_sessions,
        X_traffic1,
        "Traffic1"
    )

    check_alignment(
        test_sessions,
        X_traffic2,
        "Traffic2"
    )

    # --------------------------------------------------------
    # Dates
    # --------------------------------------------------------

    train_sessions = check_datetime_column(
        train_sessions,
        "Traffic1"
    )

    test_sessions = check_datetime_column(
        test_sessions,
        "Traffic2"
    )

    # ========================================================
    # ORDRE TEMPOREL
    # ========================================================

    print("\n2. CONTRÔLE DE L'ORDRE TEMPOREL")

    # Le pipeline de génération avait normalement déjà trié
    # les sessions par session_start_time.
    # On vérifie néanmoins explicitement.

    traffic1_ordered = train_sessions[
        "session_start_time"
    ].is_monotonic_increasing

    traffic2_ordered = test_sessions[
        "session_start_time"
    ].is_monotonic_increasing

    print(
        f"Traffic1 déjà chronologique : {traffic1_ordered}"
    )

    print(
        f"Traffic2 déjà chronologique : {traffic2_ordered}"
    )

    # Pour éviter toute hypothèse sur l'ordre actuel,
    # on reconstruit explicitement l'ordre temporel.

    train_order = np.argsort(
        train_sessions["session_start_time"].values,
        kind="stable"
    )

    test_order = np.argsort(
        test_sessions["session_start_time"].values,
        kind="stable"
    )

    train_sessions = train_sessions.iloc[
        train_order
    ].reset_index(drop=True)

    X_traffic1 = X_traffic1[train_order]

    test_sessions = test_sessions.iloc[
        test_order
    ].reset_index(drop=True)

    X_traffic2 = X_traffic2[test_order]

    # ========================================================
    # DATES DES PÉRIODES
    # ========================================================

    print("\n3. PÉRIODES TEMPORELLES")

    t1_start = train_sessions["session_start_time"].min()
    t1_end = train_sessions["session_start_time"].max()

    t2_start = test_sessions["session_start_time"].min()
    t2_end = test_sessions["session_start_time"].max()

    print(f"Traffic1 : {t1_start} -> {t1_end}")
    print(f"Traffic2 : {t2_start} -> {t2_end}")

    if t2_start <= t1_end:
        print(
            "\nATTENTION : Traffic2 commence avant la fin de Traffic1."
        )
    else:
        print(
            "\nOK : Traffic2 est entièrement postérieur à Traffic1."
        )

    # ========================================================
    # SPLIT TEMPOREL TRAFFIC1
    # ========================================================

    print("\n4. SPLIT TRAFFIC1")

    n_total = len(train_sessions)

    split_index = int(n_total * TRAIN_RATIO)

    if split_index <= 0 or split_index >= n_total:
        raise ValueError(
            "TRAIN_RATIO produit un split invalide."
        )

    train_sessions_split = train_sessions.iloc[
        :split_index
    ].copy()

    val_sessions = train_sessions.iloc[
        split_index:
    ].copy()

    X_train = X_traffic1[
        :split_index
    ]

    X_val = X_traffic1[
        split_index:
    ]

    print(
        f"TRAIN      : {len(train_sessions_split):,} sessions"
    )

    print(
        f"VALIDATION : {len(val_sessions):,} sessions"
    )

    print(
        f"TEST FINAL : {len(test_sessions):,} sessions"
    )

    # ========================================================
    # VÉRIFICATION DES FRONTIÈRES TEMPORELLES
    # ========================================================

    print("\n5. CONTRÔLE DES FRONTIÈRES TEMPORELLES")

    train_end = train_sessions_split[
        "session_start_time"
    ].max()

    val_start = val_sessions[
        "session_start_time"
    ].min()

    val_end = val_sessions[
        "session_start_time"
    ].max()

    test_start = test_sessions[
        "session_start_time"
    ].min()

    print(f"Fin TRAIN       : {train_end}")
    print(f"Début VALIDATION: {val_start}")
    print(f"Fin VALIDATION  : {val_end}")
    print(f"Début TEST      : {test_start}")

    if train_end >= val_start:
        raise ValueError(
            "FUITE TEMPORELLE : TRAIN et VALIDATION se chevauchent."
        )

    if val_end >= test_start:
        raise ValueError(
            "FUITE TEMPORELLE : VALIDATION et TEST se chevauchent."
        )

    print("\nOK : aucune intersection temporelle entre les périodes.")

    # ========================================================
    # CONTRÔLE MATRICES
    # ========================================================

    print("\n6. CONTRÔLE DES MATRICES")

    print(f"X_train : {X_train.shape}")
    print(f"X_val   : {X_val.shape}")
    print(f"X_test  : {X_traffic2.shape}")

    print(
        f"\nNombre de features : {X_train.shape[1]}"
    )

    if not (
        X_train.shape[1]
        == X_val.shape[1]
        == X_traffic2.shape[1]
    ):
        raise ValueError(
            "Le nombre de features diffère entre les jeux."
        )

    # --------------------------------------------------------
    # NaN / Inf
    # --------------------------------------------------------

    print("\n7. CONTRÔLE NaN / Inf")

    for name, X in [
        ("TRAIN", X_train),
        ("VALIDATION", X_val),
        ("TEST", X_traffic2),
    ]:

        nan_count = np.isnan(X).sum()
        inf_count = np.isinf(X).sum()

        print(
            f"{name:<12} NaN={nan_count:<8} Inf={inf_count}"
        )

        if nan_count != 0 or inf_count != 0:
            raise ValueError(
                f"{name}: NaN ou Inf détecté."
            )

    # ========================================================
    # SAUVEGARDE
    # ========================================================

    print("\n8. SAUVEGARDE")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Matrices
    np.save(
        OUTPUT_DIR / "X_train.npy",
        X_train
    )

    np.save(
        OUTPUT_DIR / "X_val.npy",
        X_val
    )

    np.save(
        OUTPUT_DIR / "X_test.npy",
        X_traffic2
    )

    # Sessions correspondantes
    train_sessions_split.to_parquet(
        OUTPUT_DIR / "train_sessions.parquet",
        index=False
    )

    val_sessions.to_parquet(
        OUTPUT_DIR / "validation_sessions.parquet",
        index=False
    )

    test_sessions.to_parquet(
        OUTPUT_DIR / "test_sessions.parquet",
        index=False
    )

    # Feature names
    feature_names.to_csv(
        OUTPUT_DIR / "feature_names.csv",
        index=False
    )

    # ========================================================
    # RÉSUMÉ FINAL
    # ========================================================

    print("\n" + "=" * 70)
    print("SPLIT TERMINÉ AVEC SUCCÈS")
    print("=" * 70)

    print("\nTRAIN")
    print(
        f"Sessions : {len(train_sessions_split):,}"
    )
    print(
        f"Période  : {train_sessions_split['session_start_time'].min()}"
        f" -> "
        f"{train_sessions_split['session_start_time'].max()}"
    )

    print("\nVALIDATION")
    print(
        f"Sessions : {len(val_sessions):,}"
    )
    print(
        f"Période  : {val_sessions['session_start_time'].min()}"
        f" -> "
        f"{val_sessions['session_start_time'].max()}"
    )

    print("\nTEST FINAL")
    print(
        f"Sessions : {len(test_sessions):,}"
    )
    print(
        f"Période  : {test_sessions['session_start_time'].min()}"
        f" -> "
        f"{test_sessions['session_start_time'].max()}"
    )

    print("\nFichiers créés dans :")
    print(OUTPUT_DIR)

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()