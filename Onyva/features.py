"""
Feature engineering + preprocessing.

- log1p pour les variables numériques asymétriques
- frequency encoding pour dstport
- rarity encoding pour service
- One-Hot Encoding pour les variables catégorielles
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


# ===========================================================================
# VARIABLES
# ===========================================================================

SESSION_LOG_NUMERIC = [
    "duration",
    "sentbyte",
    "rcvdbyte",
    "sentpkt",
    "rcvdpkt",
]


CONTEXT_LOG_NUMERIC = [
    "src_sessions_10s",
    "src_sessions_30s",
    "src_unique_dstip_10s",
    "src_unique_dstip_30s",
    "src_unique_dstport_10s",
    "src_unique_dstport_30s",
]


CONTEXT_RATIO = [
    "session_recent_share",
    "upload_ratio_10s",
    "upload_ratio_30s",
]


CATEGORICAL_FINAL = [
    "proto",
    "srcintf",
    "dstintf",
    "trandisp",
]


NUMERIC_FINAL = (
    SESSION_LOG_NUMERIC
    + CONTEXT_LOG_NUMERIC
    + CONTEXT_RATIO
    + [
        "dstport_freq",
        "dstport_missing",
        "service_rarity",
    ]
)


# ===========================================================================
# FREQUENCY MAPS
# ===========================================================================

def build_frequency_maps(
    train_df: pd.DataFrame,
):
    """
    Construit les mappings uniquement à partir du TRAIN.

    Retourne :
    - service_freq
    - dstport_freq
    - unknown_service_freq
    """

    # --------------------------------------------------
    # SERVICE
    # --------------------------------------------------

    service = (
        train_df["service"]
        .astype(str)
    )

    service_freq = (
        service
        .value_counts(normalize=True)
    )

    # --------------------------------------------------
    # DSTPORT
    # --------------------------------------------------

    dstport = pd.to_numeric(
        train_df["dstport"],
        errors="coerce",
    )

    dstport_freq = (
        dstport
        .value_counts(normalize=True)
    )

    # --------------------------------------------------
    # Fréquence attribuée à un service inconnu
    # --------------------------------------------------

    unknown_service_freq = (
        1.0 / (len(train_df) + 1)
    )

    return (
        service_freq,
        dstport_freq,
        unknown_service_freq,
    )


# ===========================================================================
# FEATURE ENGINEERING
# ===========================================================================

def apply_feature_engineering(
    df: pd.DataFrame,
    service_freq: pd.Series,
    dstport_freq: pd.Series,
    unknown_service_freq: float,
) -> pd.DataFrame:

    df = df.copy()

    # ==================================================
    # 1. Variables numériques de session
    # ==================================================

    for col in SESSION_LOG_NUMERIC:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if (df[col] < 0).any():
            raise ValueError(
                f"Valeurs négatives détectées dans {col}"
            )

        df[col] = np.log1p(
            df[col]
        )

    # ==================================================
    # 2. Compteurs de contexte
    # ==================================================

    for col in CONTEXT_LOG_NUMERIC:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if (df[col] < 0).any():
            raise ValueError(
                f"Valeurs négatives détectées dans {col}"
            )

        df[col] = np.log1p(
            df[col]
        )

    # ==================================================
    # 3. Ratios
    # ==================================================

    for col in CONTEXT_RATIO:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if not df[col].between(
            0,
            1,
            inclusive="both",
        ).all():

            raise ValueError(
                f"Valeurs hors [0,1] dans {col}"
            )

    # ==================================================
    # 4. DSTPORT
    # ==================================================

    df["dstport"] = pd.to_numeric(
        df["dstport"],
        errors="coerce",
    )

    df["dstport_missing"] = (
        df["dstport"]
        .isna()
        .astype("int8")
    )

    df["dstport_freq"] = (
        df["dstport"]
        .map(dstport_freq)
        .fillna(0.0)
    )

    # ==================================================
    # 5. SERVICE RARITY
    # ==================================================

    service_freq_current = (
        df["service"]
        .astype(str)
        .map(service_freq)
        .fillna(unknown_service_freq)
    )

    df["service_rarity"] = (
        -np.log(
            service_freq_current
        )
    )

    return df


# ===========================================================================
# PREPROCESSOR
# ===========================================================================

def build_preprocessor() -> ColumnTransformer:

    preprocessor = ColumnTransformer(
        transformers=[

            (
                "categorical",

                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),

                CATEGORICAL_FINAL,
            ),

            (
                "numeric",

                "passthrough",

                NUMERIC_FINAL,
            ),
        ],

        remainder="drop",
    )

    return preprocessor