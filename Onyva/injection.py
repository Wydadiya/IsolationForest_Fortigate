
"""
Injection synthétique d'anomalies comportementales sur la VALIDATION.

Scénarios :
    1. SCAN_RECONNAISSANCE
    2. BURST_ACTIVITE
    3. VOLUME_ANORMAL
    4. UPLOAD_EXFILTRATION_LIKE

Pour chaque scénario :
    - sélection des candidats stricts q75
    - 3 niveaux : LOW / MEDIUM / HIGH
    - modification uniquement de la validation
    - conservation des contraintes métier
    - application du même feature engineering
    - transformation avec le même preprocessing appris sur TRAIN

IMPORTANT :
    - X_TEST n'est JAMAIS chargé.
    - X_VAL original n'est JAMAIS modifié.
    - X_TRAIN n'est pas utilisé pour l'injection.
    - Les mappings service/dstport viennent du TRAIN.
    - Le preprocessor est FIT uniquement sur TRAIN.
    - Les labels d'injection sont synthétiques.
"""

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd


# ============================================================================
# IMPORTS DU PROJET
# ============================================================================

BASE_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
)

sys.path.insert(
    0,
    str(BASE_DIR)
)

from features import (
    build_frequency_maps,
    apply_feature_engineering,
    build_preprocessor,
)


# ============================================================================
# CHEMINS
# ============================================================================

DATA_DIR = BASE_DIR / "data_filtered"

PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
INJECTION_DIR = DATA_DIR / "injection"


TRAIN_FEATURES_FILE = (
    PROCESSED_DIR /
    "train_sessions_features.parquet"
)

VAL_FEATURES_FILE = (
    SPLITS_DIR /
    "validation_sessions.parquet"
)

X_VAL_FILE = (
    SPLITS_DIR /
    "X_val.npy"
)

FEATURE_NAMES_FILE = (
    SPLITS_DIR /
    "feature_names.csv"
)

CANDIDATES_FILE = (
    INJECTION_DIR /
    "injection_candidates_strict.csv"
)


# ============================================================================
# PARAMÈTRES
# ============================================================================

SELECTION_QUANTILE = "q75"

RANDOM_STATE = 42

# Nombre maximal de sessions injectées par scénario et par sévérité.
#
# Le scénario ayant le moins de candidats q75 est VOLUME_ANORMAL
# avec environ 4 903 candidats.
#
# On choisit 1 500 par niveau afin de conserver une marge importante
# et de permettre un tirage aléatoire reproductible.
N_PER_SEVERITY = 1500


# ============================================================================
# VARIABLES
# ============================================================================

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


# ============================================================================
# FACTEURS D'INJECTION
# ============================================================================

"""
Les facteurs sont appliqués sur les valeurs SEMANTIQUES avant log1p.

Exemple :
    sentbyte = 1000

LOW:
    1000 * 3

MEDIUM:
    1000 * 10

HIGH:
    1000 * 30

Les valeurs sont volontairement distinctes pour obtenir
une progression de sévérité mesurable.
"""

SEVERITY_FACTORS = {
    "LOW": {
        "SCAN": {
            "sessions_10s": 2.0,
            "sessions_30s": 1.5,
            "unique_dstip_10s": 2.0,
            "unique_dstip_30s": 1.75,
            "unique_dstport_10s": 2.0,
            "unique_dstport_30s": 1.75,
        },

        "BURST": {
            "sessions_10s": 3.0,
            "sessions_30s": 1.25,
        },

        "VOLUME": {
            "duration": 2.0,
            "sentbyte": 3.0,
            "rcvdbyte": 3.0,
            "sentpkt": 2.5,
            "rcvdpkt": 2.5,
        },

        "UPLOAD": {
            "sentbyte": 4.0,
            "sentpkt": 3.0,
            "upload_ratio": 0.20,
        },
    },

    "MEDIUM": {
        "SCAN": {
            "sessions_10s": 5.0,
            "sessions_30s": 3.0,
            "unique_dstip_10s": 5.0,
            "unique_dstip_30s": 4.0,
            "unique_dstport_10s": 5.0,
            "unique_dstport_30s": 4.0,
        },

        "BURST": {
            "sessions_10s": 8.0,
            "sessions_30s": 1.5,
        },

        "VOLUME": {
            "duration": 5.0,
            "sentbyte": 10.0,
            "rcvdbyte": 8.0,
            "sentpkt": 7.0,
            "rcvdpkt": 6.0,
        },

        "UPLOAD": {
            "sentbyte": 12.0,
            "sentpkt": 8.0,
            "upload_ratio": 0.55,
        },
    },

    "HIGH": {
        "SCAN": {
            "sessions_10s": 12.0,
            "sessions_30s": 7.0,
            "unique_dstip_10s": 12.0,
            "unique_dstip_30s": 9.0,
            "unique_dstport_10s": 12.0,
            "unique_dstport_30s": 9.0,
        },

        "BURST": {
            "sessions_10s": 20.0,
            "sessions_30s": 2.0,
        },

        "VOLUME": {
            "duration": 15.0,
            "sentbyte": 30.0,
            "rcvdbyte": 25.0,
            "sentpkt": 20.0,
            "rcvdpkt": 18.0,
        },

        "UPLOAD": {
            "sentbyte": 35.0,
            "sentpkt": 25.0,
            "upload_ratio": 0.85,
        },
    },
}


SCENARIOS = [
    "SCAN_RECONNAISSANCE",
    "BURST_ACTIVITE",
    "VOLUME_ANORMAL",
    "UPLOAD_EXFILTRATION_LIKE",
]


# ============================================================================
# UTILITAIRES
# ============================================================================

def inverse_log_columns(df):
    """
    validation_sessions.parquet contient déjà les variables après log1p.

    On revient donc temporairement à l'échelle sémantique avant injection.
    """

    df = df.copy()

    for col in SESSION_LOG_NUMERIC + CONTEXT_LOG_NUMERIC:

        values = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"NaN détecté avant inverse log dans {col}"
            )

        if (values < 0).any():
            raise ValueError(
                f"Valeur négative détectée dans {col}"
            )

        df[col] = np.expm1(values)

    return df


def validate_raw_semantic_features(df):
    """
    Contrôles avant réapplication du feature engineering.
    """

    required = (
        SESSION_LOG_NUMERIC
        + CONTEXT_LOG_NUMERIC
        + CONTEXT_RATIO
    )

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Colonnes manquantes : "
            + str(missing)
        )

    for col in SESSION_LOG_NUMERIC + CONTEXT_LOG_NUMERIC:

        values = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"NaN dans {col}"
            )

        if (values < 0).any():
            raise ValueError(
                f"Valeur négative dans {col}"
            )

    for col in CONTEXT_RATIO:

        values = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if not values.between(
            0,
            1,
            inclusive="both",
        ).all():

            raise ValueError(
                f"{col} hors [0,1]"
            )


def safe_multiplier(
    values,
    factor,
):
    """
    Multiplication numérique avec protection contre
    les valeurs non finies.
    """

    result = (
        pd.to_numeric(
            values,
            errors="coerce",
        )
        * factor
    )

    if not np.isfinite(result).all():
        raise ValueError(
            "Valeur non finie produite par l'injection."
        )

    return result


# ============================================================================
# INJECTION SCAN
# ============================================================================

def inject_scan(
    df,
    indices,
    severity,
):
    """
    Reconnaissance :
        - plus de sessions récentes
        - plus de destinations IP
        - plus de ports destinations
    """

    params = SEVERITY_FACTORS[
        severity
    ]["SCAN"]

    out = df.copy()

    out.loc[
        indices,
        "src_sessions_10s"
    ] = safe_multiplier(
        out.loc[
            indices,
            "src_sessions_10s"
        ],
        params["sessions_10s"],
    )

    out.loc[
        indices,
        "src_sessions_30s"
    ] = safe_multiplier(
        out.loc[
            indices,
            "src_sessions_30s"
        ],
        params["sessions_30s"],
    )

    out.loc[
        indices,
        "src_unique_dstip_10s"
    ] = safe_multiplier(
        out.loc[
            indices,
            "src_unique_dstip_10s"
        ],
        params["unique_dstip_10s"],
    )

    out.loc[
        indices,
        "src_unique_dstip_30s"
    ] = safe_multiplier(
        out.loc[
            indices,
            "src_unique_dstip_30s"
        ],
        params["unique_dstip_30s"],
    )

    out.loc[
        indices,
        "src_unique_dstport_10s"
    ] = safe_multiplier(
        out.loc[
            indices,
            "src_unique_dstport_10s"
        ],
        params["unique_dstport_10s"],
    )

    out.loc[
        indices,
        "src_unique_dstport_30s"
    ] = safe_multiplier(
        out.loc[
            indices,
            "src_unique_dstport_30s"
        ],
        params["unique_dstport_30s"],
    )

    return out


# ============================================================================
# INJECTION BURST
# ============================================================================

def inject_burst(
    df,
    indices,
    severity,
):
    """
    Burst :
        forte concentration d'activité dans les 10 dernières secondes.

    On recalcule ensuite :
        session_recent_share =
            sessions_10s / sessions_30s

    afin de conserver la cohérence mathématique.
    """

    params = SEVERITY_FACTORS[
        severity
    ]["BURST"]

    out = df.copy()

    out.loc[
        indices,
        "src_sessions_10s"
    ] = safe_multiplier(
        out.loc[
            indices,
            "src_sessions_10s"
        ],
        params["sessions_10s"],
    )

    out.loc[
        indices,
        "src_sessions_30s"
    ] = safe_multiplier(
        out.loc[
            indices,
            "src_sessions_30s"
        ],
        params["sessions_30s"],
    )

    # La valeur 30s doit toujours être >= 10s.
    ten = out.loc[
        indices,
        "src_sessions_10s"
    ]

    thirty = out.loc[
        indices,
        "src_sessions_30s"
    ]

    thirty = np.maximum(
        thirty,
        ten,
    )

    out.loc[
        indices,
        "src_sessions_30s"
    ] = thirty

    # Cohérence exacte du ratio.
    ratio = np.divide(
        ten,
        thirty,
        out=np.zeros_like(
            ten,
            dtype=float,
        ),
        where=thirty > 0,
    )

    out.loc[
        indices,
        "session_recent_share"
    ] = np.clip(
        ratio,
        0.0,
        1.0,
    )

    return out


# ============================================================================
# INJECTION VOLUME
# ============================================================================

def inject_volume(
    df,
    indices,
    severity,
):
    """
    Volume anormal :
        durée + octets + paquets augmentent conjointement.
    """

    params = SEVERITY_FACTORS[
        severity
    ]["VOLUME"]

    out = df.copy()

    for col in [
        "duration",
        "sentbyte",
        "rcvdbyte",
        "sentpkt",
        "rcvdpkt",
    ]:

        out.loc[
            indices,
            col
        ] = safe_multiplier(
            out.loc[
                indices,
                col
            ],
            params[col],
        )

    return out


# ============================================================================
# INJECTION UPLOAD / EXFILTRATION-LIKE
# ============================================================================

def inject_upload(
    df,
    indices,
    severity,
):
    """
    Activité upload / exfiltration-like.

    On augmente :
        - sentbyte
        - sentpkt

    Puis on augmente progressivement les ratios upload.

    Les ratios sont bornés à [0,1].
    """

    params = SEVERITY_FACTORS[
        severity
    ]["UPLOAD"]

    out = df.copy()

    out.loc[
        indices,
        "sentbyte"
    ] = safe_multiplier(
        out.loc[
            indices,
            "sentbyte"
        ],
        params["sentbyte"],
    )

    out.loc[
        indices,
        "sentpkt"
    ] = safe_multiplier(
        out.loc[
            indices,
            "sentpkt"
        ],
        params["sentpkt"],
    )

    # ------------------------------------------------------------------
    # Ratio upload 10s / 30s
    # ------------------------------------------------------------------

    current_10 = pd.to_numeric(
        out.loc[
            indices,
            "upload_ratio_10s"
        ],
        errors="coerce",
    )

    current_30 = pd.to_numeric(
        out.loc[
            indices,
            "upload_ratio_30s"
        ],
        errors="coerce",
    )

    target = params["upload_ratio"]

    # On pousse progressivement le ratio vers la cible.
    new_10 = (
        current_10
        + target
        * (1.0 - current_10)
    )

    new_30 = (
        current_30
        + target
        * (1.0 - current_30)
    )

    out.loc[
        indices,
        "upload_ratio_10s"
    ] = np.clip(
        new_10,
        0.0,
        1.0,
    )

    out.loc[
        indices,
        "upload_ratio_30s"
    ] = np.clip(
        new_30,
        0.0,
        1.0,
    )

    return out


# ============================================================================
# APPLICATION D'UN SCÉNARIO
# ============================================================================

def apply_scenario(
    df,
    indices,
    scenario,
    severity,
):

    if scenario == "SCAN_RECONNAISSANCE":

        return inject_scan(
            df,
            indices,
            severity,
        )

    if scenario == "BURST_ACTIVITE":

        return inject_burst(
            df,
            indices,
            severity,
        )

    if scenario == "VOLUME_ANORMAL":

        return inject_volume(
            df,
            indices,
            severity,
        )

    if scenario == "UPLOAD_EXFILTRATION_LIKE":

        return inject_upload(
            df,
            indices,
            severity,
        )

    raise ValueError(
        f"Scénario inconnu : {scenario}"
    )


# ============================================================================
# VALIDATION DES RESULTATS
# ============================================================================

def validate_injected_features(df):

    # --------------------------------------------------
    # Variables numériques
    # --------------------------------------------------

    for col in SESSION_LOG_NUMERIC + CONTEXT_LOG_NUMERIC:

        values = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"NaN après injection : {col}"
            )

        if (values < 0).any():
            raise ValueError(
                f"Valeur négative après injection : {col}"
            )

    # --------------------------------------------------
    # Ratios
    # --------------------------------------------------

    for col in CONTEXT_RATIO:

        values = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if not values.between(
            0,
            1,
            inclusive="both",
        ).all():

            raise ValueError(
                f"Ratio hors [0,1] après injection : {col}"
            )

    # --------------------------------------------------
    # Cohérence 10s / 30s
    # --------------------------------------------------

    if (
        df["src_sessions_10s"]
        > df["src_sessions_30s"]
    ).any():

        raise ValueError(
            "Incohérence : "
            "src_sessions_10s > src_sessions_30s"
        )


# ============================================================================
# MAIN
# ============================================================================

def main():

    print("=" * 78)
    print("BENCHMARK D'INJECTION SYNTHÉTIQUE")
    print("=" * 78)

    print(
        "\nPROTOCOLE :"
        "\n- Validation uniquement"
        "\n- X_test NON chargé"
        "\n- X_val original NON modifié"
        "\n- candidats stricts q75"
        "\n- 4 scénarios"
        "\n- 3 niveaux de sévérité"
        "\n- preprocessing FIT uniquement sur TRAIN"
    )

    # ========================================================================
    # 1. VERIFICATION DES FICHIERS
    # ========================================================================

    print("\n" + "=" * 78)
    print("1. VERIFICATION DES FICHIERS")
    print("=" * 78)

    required_files = [
        TRAIN_FEATURES_FILE,
        VAL_FEATURES_FILE,
        X_VAL_FILE,
        FEATURE_NAMES_FILE,
        CANDIDATES_FILE,
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Fichier manquant : {path}"
            )

        print(
            f"[OK] {path.name}"
        )

    # ========================================================================
    # 2. CHARGEMENT TRAIN / VALIDATION
    # ========================================================================

    print("\n" + "=" * 78)
    print("2. CHARGEMENT")
    print("=" * 78)

    train_features = pd.read_parquet(
        TRAIN_FEATURES_FILE
    )

    validation_features_engineered = (
        pd.read_parquet(
            VAL_FEATURES_FILE
        )
    )

    X_val_original = np.load(
        X_VAL_FILE
    )

    feature_names = pd.read_csv(
        FEATURE_NAMES_FILE
    )

    candidates = pd.read_csv(
        CANDIDATES_FILE
    )

    print(
        f"TRAIN features : "
        f"{train_features.shape}"
    )

    print(
        f"VALIDATION features : "
        f"{validation_features_engineered.shape}"
    )

    print(
        f"X_val original : "
        f"{X_val_original.shape}"
    )

    print(
        f"Features finales : "
        f"{len(feature_names)}"
    )

    # ========================================================================
    # 3. CONTROLES D'ALIGNEMENT
    # ========================================================================

    print("\n" + "=" * 78)
    print("3. CONTROLES D'ALIGNEMENT")
    print("=" * 78)

    if len(validation_features_engineered) != len(
        X_val_original
    ):

        raise ValueError(
            "Validation features et X_val "
            "ne sont pas alignés."
        )

    if len(candidates) != len(
        validation_features_engineered
    ):

        raise ValueError(
            "Le fichier des candidats ne correspond "
            "pas au nombre de sessions validation."
        )

    if X_val_original.shape[1] != len(
        feature_names
    ):

        raise ValueError(
            "Nombre de features incohérent."
        )

    print("[OK] Sessions / X_val alignés")
    print("[OK] Candidats / validation alignés")
    print("[OK] Nombre de features cohérent")

    # ========================================================================
    # 4. VERIFICATION DES CANDIDATS
    # ========================================================================

    print("\n" + "=" * 78)
    print("4. CANDIDATS STRICTS q75")
    print("=" * 78)

    candidate_columns = [
        col
        for col in SCENARIOS
        if col in candidates.columns
    ]

    if len(candidate_columns) != len(
        SCENARIOS
    ):

        missing = set(SCENARIOS) - set(
            candidate_columns
        )

        raise ValueError(
            f"Scénarios absents du fichier candidats : "
            f"{missing}"
        )

    for scenario in SCENARIOS:

        count = candidates[
            scenario
        ].astype(bool).sum()

        print(
            f"{scenario:<32} : "
            f"{count:,} candidats"
        )

    # ========================================================================
    # 5. INVERSE LOG1P
    # ========================================================================

    print("\n" + "=" * 78)
    print("5. RETOUR A L'ECHELLE SEMANTIQUE")
    print("=" * 78)

    """
    ATTENTION :

    validation_sessions.parquet est déjà passé par
    apply_feature_engineering().

    Les variables log-numériques sont donc déjà log1p.

    On les reconstruit temporairement en échelle originale
    avant injection.
    """

    validation_raw_semantic = (
        inverse_log_columns(
            validation_features_engineered
        )
    )

    validate_raw_semantic_features(
        validation_raw_semantic
    )

    print(
        "[OK] Inverse log1p effectué"
    )

    # ========================================================================
    # 6. MAPPINGS APPRENTIS SUR TRAIN
    # ========================================================================

    print("\n" + "=" * 78)
    print("6. MAPPINGS TRAIN")
    print("=" * 78)

    (
        service_freq,
        dstport_freq,
        unknown_service_freq,
    ) = build_frequency_maps(
        train_features
    )

    print(
        f"Services TRAIN : "
        f"{len(service_freq):,}"
    )

    print(
        f"Ports TRAIN : "
        f"{len(dstport_freq):,}"
    )

    print(
        f"Unknown service frequency : "
        f"{unknown_service_freq:.12f}"
    )

    # ========================================================================
    # 7. PREPROCESSOR
    # ========================================================================

    print("\n" + "=" * 78)
    print("7. PREPROCESSOR")
    print("=" * 78)

    preprocessor = build_preprocessor()

    # FIT UNIQUEMENT SUR TRAIN
    X_train_rebuilt = (
        preprocessor.fit_transform(
            train_features
        )
    )

    print(
        f"X_train reconstruit : "
        f"{X_train_rebuilt.shape}"
    )

    # Contrôle avec les 37 features attendues.
    if X_train_rebuilt.shape[1] != X_val_original.shape[1]:

        raise ValueError(
            "Le nombre de features du preprocessor "
            "ne correspond pas à X_val."
        )

    fitted_feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    expected_feature_names = (
        feature_names.iloc[:, 0]
        .astype(str)
        .tolist()
    )

    if list(fitted_feature_names) != (
        expected_feature_names
    ):

        raise ValueError(
            "L'ordre des features produit par le "
            "preprocessor diffère de feature_names.csv."
        )

    print(
        "[OK] Preprocessor identique"
    )

    # ========================================================================
    # 8. PREPARATION DU DOSSIER
    # ========================================================================

    INJECTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================================
    # 9. GENERATION DES INJECTIONS
    # ========================================================================

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    all_metadata = []

    scenario_summary = {}

    for scenario in SCENARIOS:

        print("\n" + "=" * 78)
        print(
            f"SCENARIO : {scenario}"
        )
        print("=" * 78)

        candidate_mask = (
            candidates[
                scenario
            ]
            .astype(bool)
            .to_numpy()
        )

        candidate_indices = np.flatnonzero(
            candidate_mask
        )

        n_candidates = len(
            candidate_indices
        )

        print(
            f"Candidats q75 : "
            f"{n_candidates:,}"
        )

        if n_candidates < N_PER_SEVERITY:

            raise ValueError(
                f"Pas assez de candidats pour "
                f"{scenario}."
            )

        # --------------------------------------------------------------------
        # Même population de base pour les trois niveaux ?
        #
        # NON.
        #
        # On utilise trois sous-ensembles disjoints.
        # Cela permet de comparer LOW / MEDIUM / HIGH
        # sans réinjecter plusieurs fois la même session.
        # --------------------------------------------------------------------

        shuffled = candidate_indices.copy()

        rng.shuffle(
            shuffled
        )

        required = (
            N_PER_SEVERITY * 3
        )

        if n_candidates < required:

            raise ValueError(
                f"{scenario}: seulement "
                f"{n_candidates} candidats, "
                f"{required} nécessaires."
            )

        severity_indices = {

            "LOW": shuffled[
                0:N_PER_SEVERITY
            ],

            "MEDIUM": shuffled[
                N_PER_SEVERITY:
                2 * N_PER_SEVERITY
            ],

            "HIGH": shuffled[
                2 * N_PER_SEVERITY:
                3 * N_PER_SEVERITY
            ],
        }

        scenario_summary[
            scenario
        ] = {}

        # --------------------------------------------------------------------
        # Chaque sévérité est évaluée indépendamment.
        # --------------------------------------------------------------------

        for severity in [
            "LOW",
            "MEDIUM",
            "HIGH",
        ]:

            indices = severity_indices[
                severity
            ]

            print(
                f"\n{severity} : "
                f"{len(indices):,} sessions"
            )

            # --------------------------------------------------------------
            # Copie complète de la validation sémantique
            # --------------------------------------------------------------

            injected_raw = (
                validation_raw_semantic.copy()
            )

            # --------------------------------------------------------------
            # Injection
            # --------------------------------------------------------------

            injected_raw = apply_scenario(
                injected_raw,
                indices,
                scenario,
                severity,
            )

            # --------------------------------------------------------------
            # Contrôles sémantiques
            # --------------------------------------------------------------

            validate_raw_semantic_features(
                injected_raw
            )

            # --------------------------------------------------------------
            # Feature engineering original
            #
            # IMPORTANT :
            # mappings UNIQUEMENT TRAIN.
            # --------------------------------------------------------------

            injected_features = (
                apply_feature_engineering(
                    injected_raw,
                    service_freq,
                    dstport_freq,
                    unknown_service_freq,
                )
            )

            # --------------------------------------------------------------
            # Transformation avec le preprocessor FIT sur TRAIN.
            # --------------------------------------------------------------

            X_injected = (
                preprocessor.transform(
                    injected_features
                )
            )

            # --------------------------------------------------------------
            # Contrôles numériques
            # --------------------------------------------------------------

            if np.isnan(
                X_injected
            ).any():

                raise ValueError(
                    f"NaN dans X injecté : "
                    f"{scenario} / {severity}"
                )

            if np.isinf(
                X_injected
            ).any():

                raise ValueError(
                    f"Inf dans X injecté : "
                    f"{scenario} / {severity}"
                )

            # --------------------------------------------------------------
            # Sauvegarde matrice
            # --------------------------------------------------------------

            matrix_filename = (
                f"X_val_"
                f"{scenario.lower()}_"
                f"{severity.lower()}.npy"
            )

            matrix_path = (
                INJECTION_DIR /
                matrix_filename
            )

            np.save(
                matrix_path,
                X_injected,
            )

            # --------------------------------------------------------------
            # Sauvegarde des labels
            #
            # 0 = session originale
            # 1 = session injectée
            # --------------------------------------------------------------

            labels = np.zeros(
                len(
                    validation_features_engineered
                ),
                dtype=np.int8,
            )

            labels[
                indices
            ] = 1

            label_filename = (
                f"y_val_"
                f"{scenario.lower()}_"
                f"{severity.lower()}.npy"
            )

            np.save(
                INJECTION_DIR /
                label_filename,
                labels,
            )

            # --------------------------------------------------------------
            # Metadata
            # --------------------------------------------------------------

            metadata = pd.DataFrame({
                "row_index": np.arange(
                    len(
                        validation_features_engineered
                    )
                ),

                "scenario": scenario,

                "severity": severity,

                "injected": labels,

                "candidate_q75": candidate_mask,

            })

            metadata_filename = (
                f"metadata_"
                f"{scenario.lower()}_"
                f"{severity.lower()}.parquet"
            )

            metadata.to_parquet(
                INJECTION_DIR /
                metadata_filename,
                index=False,
            )

            # --------------------------------------------------------------
            # Contrôles
            # --------------------------------------------------------------

            injected_count = int(
                labels.sum()
            )

            scenario_summary[
                scenario
            ][severity] = {

                "n_candidates_q75":
                    int(n_candidates),

                "n_injected":
                    injected_count,

                "matrix_shape":
                    list(
                        X_injected.shape
                    ),

                "matrix_file":
                    matrix_filename,

                "label_file":
                    label_filename,

                "metadata_file":
                    metadata_filename,
            }

            print(
                f"  Injectées : "
                f"{injected_count:,}"
            )

            print(
                f"  X : "
                f"{X_injected.shape}"
            )

            print(
                f"  NaN : "
                f"{np.isnan(X_injected).sum()}"
            )

            print(
                f"  Inf : "
                f"{np.isinf(X_injected).sum()}"
            )

    # ========================================================================
    # 10. RESUME
    # ========================================================================

    print("\n" + "=" * 78)
    print("10. RESUME DU BENCHMARK")
    print("=" * 78)

    for scenario in SCENARIOS:

        print(
            f"\n{scenario}"
        )

        for severity in [
            "LOW",
            "MEDIUM",
            "HIGH",
        ]:

            info = scenario_summary[
                scenario
            ][severity]

            print(
                f"  {severity:<8} "
                f"{info['n_injected']:,} "
                f"sessions"
            )

    # ========================================================================
    # 11. SAUVEGARDE DU RESUME JSON
    # ========================================================================

    summary_path = (
        INJECTION_DIR /
        "injection_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                "protocol": {
                    "selection": "strict_q75",
                    "n_per_severity":
                        N_PER_SEVERITY,
                    "random_state":
                        RANDOM_STATE,
                    "test_loaded":
                        False,
                    "x_val_modified":
                        False,
                    "preprocessor_fit":
                        "TRAIN uniquement",
                    "frequency_maps":
                        "TRAIN uniquement",
                },

                "scenarios":
                    scenario_summary,
            },

            f,

            indent=4,

            ensure_ascii=False,
        )

    # ========================================================================
    # 12. CONTROLE FINAL
    # ========================================================================

    print("\n" + "=" * 78)
    print("CONTROLES FINAUX")
    print("=" * 78)

    # X_val original n'a jamais été modifié.
    X_val_check = np.load(
        X_VAL_FILE
    )

    if not np.array_equal(
        X_val_check,
        X_val_original,
    ):

        raise RuntimeError(
            "ERREUR : X_val original "
            "semble avoir été modifié."
        )

    print(
        "[OK] X_val.npy inchangé"
    )

    print(
        "[OK] X_test.npy jamais chargé"
    )

    print(
        "[OK] Preprocessor FIT uniquement sur TRAIN"
    )

    print(
        "[OK] Mappings service/dstport issus du TRAIN"
    )

    print(
        "[OK] Toutes les matrices injectées sont valides"
    )

    print("\n" + "=" * 78)
    print("INJECTION TERMINEE")
    print("=" * 78)

    print(
        f"\nFichiers générés dans :"
        f"\n{INJECTION_DIR}"
    )

    print(
        f"\nRésumé :"
        f"\n{summary_path}"
    )


# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    main()
