import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = "data_filtered"
SPLIT_DIR = os.path.join(BASE_DIR, "splits")
OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "isolation_forest_tuning",
    "injection_design"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# CHARGEMENT
# IMPORTANT :
# - Validation uniquement
# - Aucun X_test
# - Aucune modification
# ============================================================

X_val = np.load(
    os.path.join(SPLIT_DIR, "X_val.npy")
)

validation_sessions = pd.read_parquet(
    os.path.join(
        SPLIT_DIR,
        "validation_sessions.parquet"
    )
)

feature_names = pd.read_csv(
    os.path.join(
        SPLIT_DIR,
        "feature_names.csv"
    )
)

# Gestion du format feature_names
if "feature" in feature_names.columns:
    feature_names = feature_names["feature"].tolist()
elif "feature_name" in feature_names.columns:
    feature_names = feature_names["feature_name"].tolist()
else:
    feature_names = feature_names.iloc[:, 0].tolist()


# ============================================================
# VERIFICATIONS
# ============================================================

print("=" * 75)
print("DESIGN DES ANOMALIES INJECTEES")
print("=" * 75)

print(f"X_val : {X_val.shape}")
print(
    f"Validation sessions : "
    f"{validation_sessions.shape}"
)

print(f"Nombre de features : {len(feature_names)}")

assert X_val.shape[1] == len(feature_names)

print("\nAucun X_test chargé.")
print("Aucune donnée modifiée.")


# ============================================================
# DATAFRAME DES FEATURES
# ============================================================

X_df = pd.DataFrame(
    X_val,
    columns=feature_names
)


# ============================================================
# GROUPES DE FEATURES
# ============================================================

FEATURE_GROUPS = {

    "scan_reconnaissance": [
        "numeric__src_sessions_10s",
        "numeric__src_sessions_30s",
        "numeric__src_unique_dstip_10s",
        "numeric__src_unique_dstip_30s",
        "numeric__src_unique_dstport_10s",
        "numeric__src_unique_dstport_30s",
        "numeric__session_recent_share",
    ],

    "burst": [
        "numeric__src_sessions_10s",
        "numeric__src_sessions_30s",
        "numeric__session_recent_share",
    ],

    "volume": [
        "numeric__duration",
        "numeric__sentbyte",
        "numeric__rcvdbyte",
        "numeric__sentpkt",
        "numeric__rcvdpkt",
    ],

    "upload_exfiltration": [
        "numeric__sentbyte",
        "numeric__rcvdbyte",
        "numeric__upload_ratio_10s",
        "numeric__upload_ratio_30s",
    ],

    "destination_rarity": [
        "numeric__dstport_freq",
        "numeric__dstport_missing",
        "numeric__service_rarity",
    ],
}


# ============================================================
# VERIFICATION DES FEATURES
# ============================================================

print("\n")
print("=" * 75)
print("VERIFICATION DES GROUPES")
print("=" * 75)

for group_name, features in FEATURE_GROUPS.items():

    available = [
        f for f in features
        if f in X_df.columns
    ]

    missing = [
        f for f in features
        if f not in X_df.columns
    ]

    print(f"\n{group_name}")

    print(f"  disponibles : {len(available)}")

    if missing:
        print(f"  MANQUANTES : {missing}")


# ============================================================
# STATISTIQUES DES FEATURES IMPORTANTES
# ============================================================

IMPORTANT_FEATURES = sorted(
    set(
        feature
        for group in FEATURE_GROUPS.values()
        for feature in group
    )
)

print("\n")
print("=" * 75)
print("DISTRIBUTIONS DES FEATURES D'INJECTION")
print("=" * 75)

distribution_rows = []

for feature in IMPORTANT_FEATURES:

    values = X_df[feature].to_numpy()

    percentiles = np.percentile(
        values,
        [1, 5, 25, 50, 75, 90, 95, 97, 99, 99.5, 99.9]
    )

    row = {
        "feature": feature,
        "min": np.min(values),
        "q01": percentiles[0],
        "q05": percentiles[1],
        "q25": percentiles[2],
        "q50": percentiles[3],
        "q75": percentiles[4],
        "q90": percentiles[5],
        "q95": percentiles[6],
        "q97": percentiles[7],
        "q99": percentiles[8],
        "q995": percentiles[9],
        "q999": percentiles[10],
        "max": np.max(values),
        "mean": np.mean(values),
        "std": np.std(values),
    }

    distribution_rows.append(row)

    print(
        f"\n{feature}"
    )

    print(
        f"  median = {percentiles[3]:.6f}"
    )

    print(
        f"  q95    = {percentiles[6]:.6f}"
    )

    print(
        f"  q99    = {percentiles[8]:.6f}"
    )

    print(
        f"  q99.9  = {percentiles[10]:.6f}"
    )

    print(
        f"  max    = {np.max(values):.6f}"
    )


distribution_df = pd.DataFrame(
    distribution_rows
)

distribution_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_distributions.csv"
    ),
    index=False
)


# ============================================================
# CORRELATIONS ENTRE FEATURES
# ============================================================

print("\n")
print("=" * 75)
print("CORRELATIONS ENTRE FEATURES D'INJECTION")
print("=" * 75)

correlation_df = X_df[
    IMPORTANT_FEATURES
].corr(method="spearman")

correlation_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "injection_feature_correlations.csv"
    )
)


# Afficher les corrélations fortes
strong_correlations = []

for i in range(len(IMPORTANT_FEATURES)):

    for j in range(i + 1, len(IMPORTANT_FEATURES)):

        f1 = IMPORTANT_FEATURES[i]
        f2 = IMPORTANT_FEATURES[j]

        corr = correlation_df.loc[f1, f2]

        if abs(corr) >= 0.70:

            strong_correlations.append({
                "feature_1": f1,
                "feature_2": f2,
                "spearman": corr
            })

strong_corr_df = pd.DataFrame(
    strong_correlations
)

print(
    strong_corr_df.to_string(index=False)
)

strong_corr_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "strong_correlations.csv"
    ),
    index=False
)


# ============================================================
# PROPOSITION DES SCENARIOS
# ============================================================

SCENARIOS = [

    {
        "scenario": "SCAN_RECONNAISSANCE",
        "type": "behavioral",
        "priority": "HIGH",
        "features": [
            "src_sessions_10s",
            "src_sessions_30s",
            "src_unique_dstip_10s",
            "src_unique_dstip_30s",
            "src_unique_dstport_10s",
            "src_unique_dstport_30s",
            "session_recent_share",
        ],
        "logic": (
            "Augmentation cohérente de l'activité d'une source "
            "et de la diversité des destinations/ports."
        ),
    },

    {
        "scenario": "BURST_ACTIVITE",
        "type": "behavioral",
        "priority": "HIGH",
        "features": [
            "src_sessions_10s",
            "src_sessions_30s",
            "session_recent_share",
        ],
        "logic": (
            "Concentration anormalement forte de l'activité "
            "dans la fenêtre récente."
        ),
    },

    {
        "scenario": "VOLUME_ANORMAL",
        "type": "behavioral",
        "priority": "HIGH",
        "features": [
            "duration",
            "sentbyte",
            "rcvdbyte",
            "sentpkt",
            "rcvdpkt",
        ],
        "logic": (
            "Augmentation cohérente des volumes et paquets "
            "sans casser les relations bytes/packets."
        ),
    },

    {
        "scenario": "UPLOAD_EXFILTRATION_LIKE",
        "type": "behavioral",
        "priority": "HIGH",
        "features": [
            "sentbyte",
            "rcvdbyte",
            "upload_ratio_10s",
            "upload_ratio_30s",
        ],
        "logic": (
            "Augmentation du volume sortant relativement "
            "au volume entrant."
        ),
    },

    {
        "scenario": "DESTINATION_SERVICE_RARE",
        "type": "rarity",
        "priority": "MEDIUM",
        "features": [
            "dstport_freq",
            "dstport_missing",
            "service_rarity",
        ],
        "logic": (
            "Utilisation d'un service ou port peu représenté "
            "dans le trafic d'apprentissage."
        ),
    },
]


scenario_df = pd.DataFrame(
    SCENARIOS
)

scenario_df.to_json(
    os.path.join(
        OUTPUT_DIR,
        "injection_scenarios.json"
    ),
    orient="records",
    indent=2
)


# ============================================================
# RAPPORT FINAL
# ============================================================

print("\n")
print("=" * 75)
print("SCENARIOS PROPOSES")
print("=" * 75)

for scenario in SCENARIOS:

    print(
        f"\n[{scenario['priority']}] "
        f"{scenario['scenario']}"
    )

    print(
        f"  Type : {scenario['type']}"
    )

    print(
        f"  Logique : {scenario['logic']}"
    )

    print(
        "  Features :"
    )

    for feature in scenario["features"]:
        print(
            f"    - {feature}"
        )


print("\n")
print("=" * 75)
print("FICHIERS GENERES")
print("=" * 75)

print(
    os.path.join(
        OUTPUT_DIR,
        "feature_distributions.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "injection_feature_correlations.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "strong_correlations.csv"
    )
)

print(
    os.path.join(
        OUTPUT_DIR,
        "injection_scenarios.json"
    )
)

print("\nAUCUNE INJECTION EFFECTUEE.")