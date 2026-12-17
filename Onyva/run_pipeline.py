"""
Pipeline principal :

1. Chargement des parquet bruts
2. Consolidation des sessions
3. Ajout des features de contexte
4. Feature engineering
5. Préprocessing sklearn
6. Contrôles
7. Sauvegarde

Important :
Tous les mappings et le preprocessing sont appris uniquement
sur Traffic1 (TRAIN), puis appliqués à Traffic2 (TEST).
"""

import os
import sys

import numpy as np
import pandas as pd


# ===========================================================================
# IMPORTS
# ===========================================================================

sys.path.insert(
    0,
    os.path.dirname(
        os.path.abspath(__file__)
    ),
)

from consolidation import consolidate_sessions

from context import add_context_features

from features import (
    build_frequency_maps,
    apply_feature_engineering,
    build_preprocessor,
)


# ===========================================================================
# CHEMINS
# ===========================================================================

DATA_DIR = (
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
    r"\data_filtered"
)

TRAIN_RAW_PATH = os.path.join(
    DATA_DIR,
    "Traffic1_VDOM_WEB.parquet",
)

TEST_RAW_PATH = os.path.join(
    DATA_DIR,
    "Traffic2_VDOM_WEB.parquet",
)

OUTPUT_DIR = os.path.join(
    DATA_DIR,
    "processed",
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)


# ===========================================================================
# MAIN
# ===========================================================================

def main():

    # =======================================================================
    # 1. CHARGEMENT
    # =======================================================================

    print("=" * 70)
    print("1. CHARGEMENT DES DONNÉES BRUTES")
    print("=" * 70)

    train_raw = pd.read_parquet(
        TRAIN_RAW_PATH
    )

    test_raw = pd.read_parquet(
        TEST_RAW_PATH
    )

    print(
        f"TRAIN brut : {len(train_raw):,} lignes"
    )

    print(
        f"TEST  brut : {len(test_raw):,} lignes"
    )

    # =======================================================================
    # 2. CONSOLIDATION
    # =======================================================================

    print("\n" + "=" * 70)
    print("2. CONSOLIDATION DES SESSIONS")
    print("=" * 70)

    train_sessions = consolidate_sessions(
        train_raw
    )

    test_sessions = consolidate_sessions(
        test_raw
    )

    print(
        f"TRAIN sessions : {len(train_sessions):,}"
    )

    print(
        f"TEST  sessions : {len(test_sessions):,}"
    )

    # =======================================================================
    # 3. CONTEXTE
    # =======================================================================

    print("\n" + "=" * 70)
    print("3. AJOUT DES FEATURES DE CONTEXTE")
    print("=" * 70)

    train_context = add_context_features(
        train_sessions
    )

    test_context = add_context_features(
        test_sessions
    )

    print(
        "Contexte ajouté : 10s / 30s"
    )

    # =======================================================================
    # 4. FEATURE ENGINEERING
    # =======================================================================

    print("\n" + "=" * 70)
    print("4. FEATURE ENGINEERING")
    print("=" * 70)

    # IMPORTANT :
    # Les mappings sont appris UNIQUEMENT sur TRAIN.

    (
        service_freq,
        dstport_freq,
        unknown_service_freq,
    ) = build_frequency_maps(
        train_context
    )

    train_features = apply_feature_engineering(
        train_context,
        service_freq,
        dstport_freq,
        unknown_service_freq,
    )

    test_features = apply_feature_engineering(
        test_context,
        service_freq,
        dstport_freq,
        unknown_service_freq,
    )

    print("\n" + "=" * 70)
    print("AUDIT FINAL DES FEATURES")
    print("=" * 70)

    print(f"\nNombre de features TRAIN : {train_features.shape[1]}")
    print(f"Nombre de features TEST  : {test_features.shape[1]}")

    print("\n--- FEATURES ---")
    for i, col in enumerate(train_features.columns, start=1):
        print(f"{i:02d}. {col}")

    print("\n--- COLONNES DIFFERENTES ---")
    train_cols = set(train_features.columns)
    test_cols = set(test_features.columns)

    print("Uniquement TRAIN :", sorted(train_cols - test_cols))
    print("Uniquement TEST  :", sorted(test_cols - train_cols))

    print("\n--- TYPES ---")
    print(train_features.dtypes.value_counts())

    print("\n--- NaN / Inf ---")
    print("NaN TRAIN :", train_features.isna().sum().sum())
    print("NaN TEST  :", test_features.isna().sum().sum())

    print(
        "Inf TRAIN :",
        np.isinf(train_features.select_dtypes(include=np.number)).sum().sum()
    )

    print(
        "Inf TEST  :",
        np.isinf(test_features.select_dtypes(include=np.number)).sum().sum()
    )

    print(
        f"TRAIN features shape : "
        f"{train_features.shape}"
    )

    print(
        f"TEST  features shape : "
        f"{test_features.shape}"
    )

    # =======================================================================
    # 5. CONTRÔLE DES COLONNES
    # =======================================================================

    print("\n" + "=" * 70)
    print("5. CONTRÔLE DES COLONNES")
    print("=" * 70)

    train_cols = set(
        train_features.columns
    )

    test_cols = set(
        test_features.columns
    )

    only_test = sorted(
        test_cols - train_cols
    )

    only_train = sorted(
        train_cols - test_cols
    )

    print(
        "Colonnes uniquement TEST :",
        only_test,
    )

    print(
        "Colonnes uniquement TRAIN :",
        only_train,
    )

    # Une différence est acceptable si elle correspond
    # uniquement à une colonne d'évaluation comme 'attack'.
    #
    # Mais aucune feature destinée au modèle ne doit être
    # présente uniquement dans TEST.

    forbidden_test_only = {
        "duration",
        "sentbyte",
        "rcvdbyte",
        "sentpkt",
        "rcvdpkt",
        "src_sessions_10s",
        "src_sessions_30s",
        "src_unique_dstip_10s",
        "src_unique_dstip_30s",
        "src_unique_dstport_10s",
        "src_unique_dstport_30s",
        "session_recent_share",
        "upload_ratio_10s",
        "upload_ratio_30s",
        "dstport_freq",
        "dstport_missing",
        "service_rarity",
    }

    unexpected_test_only = (
        set(only_test)
        & forbidden_test_only
    )

    assert not unexpected_test_only, (
        "Features présentes uniquement dans TEST : "
        f"{unexpected_test_only}"
    )

    # =======================================================================
    # 6. SAUVEGARDE DES SESSIONS ENRICHIES
    # =======================================================================

    print("\n" + "=" * 70)
    print("6. SAUVEGARDE DES SESSIONS ENRICHIES")
    print("=" * 70)

    train_features.to_parquet(
        os.path.join(
            OUTPUT_DIR,
            "train_sessions_features.parquet",
        ),
        index=False,
    )

    test_features.to_parquet(
        os.path.join(
            OUTPUT_DIR,
            "test_sessions_features.parquet",
        ),
        index=False,
    )

    print(
        f"Sauvegardé dans : {OUTPUT_DIR}"
    )

    # =======================================================================
    # 7. PREPROCESSING
    # =======================================================================

    print("\n" + "=" * 70)
    print("7. PREPROCESSING")
    print("=" * 70)

    preprocessor = build_preprocessor()

    # FIT UNIQUEMENT SUR TRAIN
    X_train = preprocessor.fit_transform(
        train_features
    )

    # TRANSFORM UNIQUEMENT SUR TEST
    X_test = preprocessor.transform(
        test_features
    )

    print(
        f"X_train shape : {X_train.shape}"
    )

    print(
        f"X_test  shape : {X_test.shape}"
    )

    # =======================================================================
    # 8. CONTROLES NUMERIQUES
    # =======================================================================

    print("\n" + "=" * 70)
    print("8. CONTRÔLES NUMÉRIQUES")
    print("=" * 70)

    print(
        f"NaN train : {np.isnan(X_train).sum()}"
    )

    print(
        f"NaN test  : {np.isnan(X_test).sum()}"
    )

    print(
        f"Inf train : {np.isinf(X_train).sum()}"
    )

    print(
        f"Inf test  : {np.isinf(X_test).sum()}"
    )

    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()

    assert not np.isinf(X_train).any()
    assert not np.isinf(X_test).any()

    assert (
        X_train.shape[1]
        ==
        X_test.shape[1]
    )

    # =======================================================================
    # 9. FEATURES FINALES
    # =======================================================================

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    print(
        f"Nombre total de features : "
        f"{len(feature_names)}"
    )

    print("\n" + "=" * 70)
    print("FEATURES FINALES DU MODELE")
    print("=" * 70)

    for i, name in enumerate(feature_names, start=1):
        print(f"{i:02d}. {name}")

    print(f"\nTOTAL : {len(feature_names)}")
    # =======================================================================
    # 10. SERVICES INCONNUS
    # =======================================================================

    print("\n" + "=" * 70)
    print("9. CONTRÔLE DES MODALITÉS INCONNUES")
    print("=" * 70)

    unknown_service_mask = (
        ~test_features["service"]
        .astype(str)
        .isin(service_freq.index)
    )

    unknown_services_count = (
        unknown_service_mask.sum()
    )

    unknown_services_unique = (
        test_features.loc[
            unknown_service_mask,
            "service",
        ]
        .astype(str)
        .nunique()
    )

    print(
        "Sessions TEST avec service inconnu :",
        unknown_services_count,
    )

    print(
        "Services distincts inconnus :",
        unknown_services_unique,
    )

    # =======================================================================
    # 11. PORTS INCONNUS
    # =======================================================================

    test_dstport = pd.to_numeric(
        test_features["dstport"],
        errors="coerce",
    )

    unknown_port_mask = (
        test_dstport.notna()
        &
        ~test_dstport.isin(
            dstport_freq.index
        )
    )

    print(
        "Sessions TEST avec port inconnu :",
        unknown_port_mask.sum(),
    )

    print(
        "Ports distincts inconnus :",
        test_dstport.loc[
            unknown_port_mask
        ].nunique(),
    )

    # =======================================================================
    # 12. DISTRIBUTIONS
    # =======================================================================

    print("\n--- DSTPORT FREQUENCY TRAIN ---")
    print(
        train_features[
            "dstport_freq"
        ].describe()
    )

    print("\n--- DSTPORT FREQUENCY TEST ---")
    print(
        test_features[
            "dstport_freq"
        ].describe()
    )

    print("\n--- SERVICE RARITY TRAIN ---")
    print(
        train_features[
            "service_rarity"
        ].describe()
    )

    print("\n--- SERVICE RARITY TEST ---")
    print(
        test_features[
            "service_rarity"
        ].describe()
    )

    # =======================================================================
    # 13. RECENT SHARE
    # =======================================================================

    print("\n" + "=" * 70)
    print("10. CONTRÔLE DES RECENT SHARES")
    print("=" * 70)

    for col in [
        "session_recent_share",
        "dstip_recent_share",
        "dstport_recent_share",
    ]:

        print(
            f"\n{col}"
        )

        print(
            train_context[col].describe()
        )

        print(
            "hors [0,1] :",
            (
                ~train_context[col].between(
                    0,
                    1,
                    inclusive="both",
                )
            ).sum(),
        )

    # =======================================================================
    # 14. SAUVEGARDE MATRICES
    # =======================================================================

    print("\n" + "=" * 70)
    print("11. SAUVEGARDE DES MATRICES")
    print("=" * 70)

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "X_train.npy",
        ),
        X_train,
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "X_test.npy",
        ),
        X_test,
    )

    pd.Series(
        feature_names
    ).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "feature_names.csv",
        ),
        index=False,
        header=["feature"],
    )

    print(
        "Fichiers sauvegardés :"
    )

    print(
        "  - X_train.npy"
    )

    print(
        "  - X_test.npy"
    )

    print(
        "  - feature_names.csv"
    )

    print(
        "  - train_sessions_features.parquet"
    )

    print(
        "  - test_sessions_features.parquet"
    )

    print("\n" + "=" * 70)
    print("PIPELINE TERMINÉ AVEC SUCCÈS")
    print("=" * 70)


if __name__ == "__main__":
    main()