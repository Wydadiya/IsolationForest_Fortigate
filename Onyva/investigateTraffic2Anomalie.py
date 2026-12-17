
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
)

RESULTS_PATH = (
    BASE_DIR
    / "data_filtered"
    / "final_test"
    / "traffic2_final_results.parquet"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data_filtered"
    / "final_test"
    / "investigation"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.133472

# Si la détection automatique du score échoue, renseigner ici
# le nom exact de la colonne de score affiché par le script.
SCORE_COL = None

# Nombre minimal de sessions d'une catégorie pour l'analyse
MIN_GROUP_SIZE = 20


# ============================================================
# 2. CHARGEMENT ET CONTRÔLES
# ============================================================

if not RESULTS_PATH.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {RESULTS_PATH}"
    )

df = pd.read_parquet(RESULTS_PATH)

print("=" * 65)
print("INVESTIGATION DES ANOMALIES — TRAFFIC2")
print("=" * 65)

print(f"\nDimensions : {df.shape}")
print("\nColonnes disponibles :")
print(df.columns.tolist())

# Détection du score d'anomalie
if SCORE_COL is None:
    candidates = [
        "anomaly_score",
        "score_anomaly",
        "if_score",
        "anomaly_score_if",
        "score",
    ]

    matches = [c for c in candidates if c in df.columns]

    if len(matches) == 1:
        SCORE_COL = matches[0]
    elif len(matches) > 1:
        raise ValueError(
            "Plusieurs colonnes de score possibles : "
            f"{matches}. Définir SCORE_COL explicitement."
        )
    else:
        raise ValueError(
            "Colonne de score introuvable. "
            "Consulte la liste des colonnes ci-dessus, "
            "puis renseigne SCORE_COL."
        )

print(f"\nColonne de score utilisée : {SCORE_COL}")

df[SCORE_COL] = pd.to_numeric(
    df[SCORE_COL], errors="coerce"
)

if df[SCORE_COL].isna().any():
    raise ValueError(
        "Le score contient des valeurs manquantes "
        "ou non numériques. Vérifier les résultats."
    )

# Recalcul de l'indicateur à partir du seuil gelé.
# Score >= seuil => session signalée.
df["investigation_detected"] = (
    df[SCORE_COL] >= THRESHOLD
)

anomalies = (
    df.loc[df["investigation_detected"]]
    .sort_values(SCORE_COL, ascending=False)
    .copy()
)

print(f"\nSessions totales : {len(df):,}")
print(f"Sessions signalées : {len(anomalies):,}")
print(
    "Taux signalé : "
    f"{100 * len(anomalies) / len(df):.4f}%"
)
print(f"Seuil conservé : {THRESHOLD}")


# ============================================================
# 3. EXPORT DU CLASSEMENT DES SESSIONS
# ============================================================

# Colonnes utiles si elles sont présentes
preferred_cols = [
    "sessionid",
    "id",
    "eventtime",
    "srcip",
    "dstip",
    "srcport",
    "dstport",
    "service",
    "proto",
    "srcintf",
    "dstintf",
    "trandisp",
    "action",
    "policyid",
    "duration",
    "sentbyte",
    "rcvdbyte",
    "sentpkt",
    "rcvdpkt",
    SCORE_COL,
    "investigation_detected",
]

available_cols = [
    c for c in preferred_cols if c in anomalies.columns
]

# Garder aussi toutes les autres colonnes pour ne pas perdre
# d'informations lors de l'export complet.
anomalies.to_parquet(
    OUTPUT_DIR / "traffic2_detected_sessions.parquet",
    index=False
)

anomalies[available_cols].to_csv(
    OUTPUT_DIR / "traffic2_detected_sessions.csv",
    index=False,
    encoding="utf-8-sig"
)

# Top 200 pour revue manuelle
anomalies.head(200)[available_cols].to_csv(
    OUTPUT_DIR / "traffic2_top200_anomalies.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 4. ANALYSE PAR CATEGORIE
# ============================================================

def analyze_category(data, column, output_prefix):
    """
    Pour chaque catégorie :
    - nombre total de sessions ;
    - nombre de sessions signalées ;
    - taux signalé dans cette catégorie ;
    - score médian.
    """
    if column not in data.columns:
        print(f"Colonne absente, ignorée : {column}")
        return

    temp = data[[column, SCORE_COL, "investigation_detected"]].copy()

    # Préserver les valeurs manquantes comme catégorie visible
    temp[column] = temp[column].astype("string").fillna(
        "<MANQUANT>"
    )

    summary = (
        temp.groupby(column, dropna=False)
        .agg(
            total_sessions=(SCORE_COL, "size"),
            sessions_signalees=(
                "investigation_detected", "sum"
            ),
            score_median=(SCORE_COL, "median"),
            score_max=(SCORE_COL, "max"),
        )
        .reset_index()
    )

    summary["taux_signale_pct"] = (
        100 * summary["sessions_signalees"]
        / summary["total_sessions"]
    )

    summary = summary.sort_values(
        ["sessions_signalees", "taux_signale_pct"],
        ascending=False
    )

    summary.to_csv(
        OUTPUT_DIR / f"{output_prefix}_{column}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Pour l'affichage, écarter les catégories trop petites
    # afin d'éviter de surinterpréter un taux calculé sur 1-2 cas.
    frequent = summary[
        summary["total_sessions"] >= MIN_GROUP_SIZE
    ].copy()

    print(f"\n--- Analyse : {column} ---")
    print(
        frequent.head(15).to_string(index=False)
        if not frequent.empty
        else "Aucune catégorie ne satisfait le minimum d'effectif."
    )


categorical_columns = [
    "service",
    "proto",
    "srcintf",
    "dstintf",
    "trandisp",
    "action",
    "policyid",
    "crlevel",
    "crscore",
    "threats",
    "utmaction",
    "srcip",
    "dstip",
]

for col in categorical_columns:
    analyze_category(
        df,
        col,
        "traffic2_group_analysis"
    )


# ============================================================
# 5. DISTRIBUTION DES SCORES
# ============================================================

score_summary = pd.DataFrame({
    "indicateur": [
        "nombre_sessions",
        "nombre_signalees",
        "taux_signale_pct",
        "score_min",
        "score_q50",
        "score_q90",
        "score_q95",
        "score_q99",
        "score_max",
        "seuil_fixe",
    ],
    "valeur": [
        len(df),
        len(anomalies),
        100 * len(anomalies) / len(df),
        df[SCORE_COL].min(),
        df[SCORE_COL].quantile(0.50),
        df[SCORE_COL].quantile(0.90),
        df[SCORE_COL].quantile(0.95),
        df[SCORE_COL].quantile(0.99),
        df[SCORE_COL].max(),
        THRESHOLD,
    ],
})

score_summary.to_csv(
    OUTPUT_DIR / "traffic2_score_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# Distribution du nombre de sessions par intervalle de score
bins = [
    -np.inf,
    -0.10,
    -0.05,
    0.00,
    0.05,
    0.10,
    THRESHOLD,
    0.15,
    0.20,
    np.inf,
]

labels = [
    "< -0.10",
    "[-0.10, -0.05)",
    "[-0.05, 0.00)",
    "[0.00, 0.05)",
    "[0.05, 0.10)",
    "[0.10, seuil)",
    "[seuil, 0.15)",
    "[0.15, 0.20)",
    ">= 0.20",
]

df["score_interval"] = pd.cut(
    df[SCORE_COL],
    bins=bins,
    labels=labels,
    right=False,
    include_lowest=True,
)

score_bins = (
    df["score_interval"]
    .value_counts(sort=False)
    .rename_axis("intervalle_score")
    .reset_index(name="nombre_sessions")
)

score_bins["pourcentage"] = (
    100 * score_bins["nombre_sessions"] / len(df)
)

score_bins.to_csv(
    OUTPUT_DIR / "traffic2_score_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 6. RAPPORT DE CONTROLE
# ============================================================

with open(
    OUTPUT_DIR / "traffic2_investigation_readme.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("INVESTIGATION TRAFFIC2\n")
    f.write("======================\n")
    f.write(f"Fichier source : {RESULTS_PATH}\n")
    f.write(f"Nombre de sessions : {len(df)}\n")
    f.write(f"Nombre de sessions signalees : {len(anomalies)}\n")
    f.write(
        f"Taux signale : {100 * len(anomalies) / len(df):.4f}%\n"
    )
    f.write(f"Seuil fixe : {THRESHOLD}\n")
    f.write(f"Colonne score : {SCORE_COL}\n\n")
    f.write(
        "Attention : une session signalee est une anomalie "
        "statistique selon le modele, pas une attaque confirmee.\n"
    )
    f.write(
        "Les colonnes numeriques peuvent etre transformees. "
        "Ne pas les interpreter comme des unites brutes sans "
        "verification de la pipeline de transformation.\n"
    )

print("\n" + "=" * 65)
print("INVESTIGATION TERMINÉE")
print(f"Résultats : {OUTPUT_DIR}")
print("=" * 65)
