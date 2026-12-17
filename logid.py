
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\A_ENSIAS\Stage\Stage d'été")

FILES = {
    "Traffic1": BASE_DIR / "data_filtered" / "Traffic1_VDOM_WEB.parquet",
    "Traffic2": BASE_DIR / "data_filtered" / "Traffic2_VDOM_WEB.parquet",
}

OUTPUT_DIR = BASE_DIR / "rapport_relation_logid"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOGID_FIN = "0000000013"
LOGID_PERIODIQUE = "0000000020"

VARIABLES = [
    "duration",
    "sentbyte",
    "rcvdbyte",
    "sentpkt",
    "rcvdpkt",
]

REQUIRED_COLUMNS = [
    "logid",
    "subtype",
    "sessionid",
    *VARIABLES,
]


# ============================================================
# 2. CHARGEMENT ET NORMALISATION
# ============================================================

def normalize_logid(series):
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(10)
    )


def load_data(name, path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    df = pd.read_parquet(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name} : colonnes absentes : {missing}")

    df = df.copy()
    df["logid"] = normalize_logid(df["logid"])

    df["sessionid"] = (
        df["sessionid"].astype("string").str.strip()
    )

    for col in VARIABLES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # eventtime sera utilisé pour ordonner les événements si disponible.
    # On conserve sa valeur originale et on crée une version numérique.
    if "eventtime" in df.columns:
        df["_eventtime_num"] = pd.to_numeric(
            df["eventtime"], errors="coerce"
        )
    else:
        df["_eventtime_num"] = np.nan

    # Garder uniquement les logs forward 13 et 20.
    df = df[
        (df["subtype"].astype("string").str.lower() == "forward")
        & (df["logid"].isin([LOGID_FIN, LOGID_PERIODIQUE]))
    ].copy()

    return df


# ============================================================
# 3. ANALYSE DES RELATIONS ENTRE LOGID
# ============================================================

def analyze_relations(name, df):
    print("\n" + "=" * 75)
    print(f"ANALYSE DES RELATIONS : {name}")
    print("=" * 75)

    # --------------------------------------------------------
    # A. Résumé global par catégorie
    # --------------------------------------------------------

    summary = (
        df.groupby("logid")
        .agg(
            nombre_lignes=("sessionid", "size"),
            sessions_distinctes=("sessionid", "nunique"),
            sessions_sans_id=("sessionid", lambda s: s.isna().sum()),
        )
    )

    summary.to_csv(
        OUTPUT_DIR / f"{name}_resume_logid.csv",
        encoding="utf-8-sig"
    )

    print("\nRésumé par logid :")
    print(summary.to_string())

    # --------------------------------------------------------
    # B. Regrouper les observations par session
    # --------------------------------------------------------

    valid = df[df["sessionid"].notna()].copy()

    # Compter les observations de chaque type par session.
    counts = pd.crosstab(valid["sessionid"], valid["logid"])

    # Garantir la présence des deux colonnes.
    for logid in [LOGID_FIN, LOGID_PERIODIQUE]:
        if logid not in counts.columns:
            counts[logid] = 0

    counts = counts[[LOGID_FIN, LOGID_PERIODIQUE]]

    counts = counts.rename(columns={
        LOGID_FIN: "nb_logid_13",
        LOGID_PERIODIQUE: "nb_logid_20",
    })

    counts["presence_13"] = counts["nb_logid_13"] > 0
    counts["presence_20"] = counts["nb_logid_20"] > 0

    counts["relation"] = np.select(
        [
            counts["presence_13"] & counts["presence_20"],
            counts["presence_13"] & ~counts["presence_20"],
            ~counts["presence_13"] & counts["presence_20"],
        ],
        [
            "13_et_20",
            "13_seulement",
            "20_seulement",
        ],
        default="aucun"
    )

    relation_summary = (
        counts["relation"]
        .value_counts()
        .rename_axis("relation")
        .to_frame("nombre_sessions")
    )

    relation_summary["pourcentage"] = (
        relation_summary["nombre_sessions"]
        / len(counts) * 100
        if len(counts) else 0
    )

    relation_summary.to_csv(
        OUTPUT_DIR / f"{name}_relations_sessions.csv",
        encoding="utf-8-sig"
    )

    counts.to_csv(
        OUTPUT_DIR / f"{name}_relations_detail_par_session.csv",
        encoding="utf-8-sig"
    )

    print("\nRelations entre logid par session :")
    print(relation_summary.round(3).to_string())

    # --------------------------------------------------------
    # C. Extraire les sessions qui possèdent les deux logid
    # --------------------------------------------------------

    both_ids = counts[
        counts["presence_13"] & counts["presence_20"]
    ].index

    paired = valid[valid["sessionid"].isin(both_ids)].copy()

    if paired.empty:
        print("\nAucune session commune aux logid 13 et 20.")
        return

    # eventtime permet un ordre temporel si disponible.
    # Les lignes sans eventtime exploitable restent en fin de groupe.
    paired["_eventtime_missing"] = paired["_eventtime_num"].isna()

    paired = paired.sort_values(
        ["sessionid", "_eventtime_missing", "_eventtime_num"],
        kind="stable"
    )

    # Exporter toutes les lignes des sessions partagées.
    columns_to_export = [
        c for c in [
            "sessionid",
            "logid",
            "subtype",
            "eventtime",
            *VARIABLES,
        ]
        if c in paired.columns
    ]

    paired[columns_to_export].to_csv(
        OUTPUT_DIR / f"{name}_sessions_13_20_detail.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"\nSessions avec les deux logid : {len(both_ids):,}"
    )

    # --------------------------------------------------------
    # D. Résumer l'évolution des variables par session
    # --------------------------------------------------------
    # Attention : l'ordre est fondé sur eventtime lorsqu'il est
    # exploitable. Le script ne suppose pas que les compteurs sont
    # forcément cumulés ou que la dernière ligne est finale.

    evolution_rows = []

    for session_id, group in paired.groupby("sessionid", sort=False):
        group = group.reset_index(drop=True)

        # Il faut au moins une ligne de chaque catégorie.
        if not group["logid"].eq(LOGID_FIN).any():
            continue
        if not group["logid"].eq(LOGID_PERIODIQUE).any():
            continue

        # Pour chaque variable, comparer les valeurs des deux logid.
        for col in VARIABLES:
            values_13 = group.loc[group["logid"] == LOGID_FIN, col].dropna()
            values_20 = group.loc[
                group["logid"] == LOGID_PERIODIQUE, col
            ].dropna()

            if values_13.empty or values_20.empty:
                continue

            # Comparaison descriptive entre la dernière observation
            # 20 et la première observation 13 dans l'ordre disponible.
            rows_20 = group[
                (group["logid"] == LOGID_PERIODIQUE)
                & group[col].notna()
            ]
            rows_13 = group[
                (group["logid"] == LOGID_FIN)
                & group[col].notna()
            ]

            if rows_20.empty or rows_13.empty:
                continue

            last_20 = rows_20.iloc[-1][col]
            first_13 = rows_13.iloc[0][col]

            evolution_rows.append({
                "sessionid": session_id,
                "variable": col,
                "nombre_logid_20_avec_valeur": len(values_20),
                "nombre_logid_13_avec_valeur": len(values_13),
                "derniere_valeur_20": last_20,
                "premiere_valeur_13": first_13,
                "valeur_13_superieure_ou_egale_20": (
                    first_13 >= last_20
                ),
                "ecart_13_moins_20": first_13 - last_20,
            })

    evolution = pd.DataFrame(evolution_rows)

    if evolution.empty:
        print(
            "\nImpossible de comparer les valeurs des deux logid "
            "pour les sessions partagées."
        )
        return

    evolution.to_csv(
        OUTPUT_DIR / f"{name}_comparaison_valeurs_13_20.csv",
        index=False,
        encoding="utf-8-sig"
    )

    evolution_summary = (
        evolution.groupby("variable")
        .agg(
            sessions_comparees=("sessionid", "nunique"),
            proportion_13_superieur_ou_egal_20=(
                "valeur_13_superieure_ou_egale_20", "mean"
            ),
            ecart_median=("ecart_13_moins_20", "median"),
            ecart_moyen=("ecart_13_moins_20", "mean"),
        )
    )

    evolution_summary[
        "proportion_13_superieur_ou_egal_20"
    ] *= 100

    evolution_summary.to_csv(
        OUTPUT_DIR / f"{name}_resume_comparaison_13_20.csv",
        encoding="utf-8-sig"
    )

    print("\nComparaison des valeurs logid 13 et 20 :")
    print(evolution_summary.round(3).to_string())


# ============================================================
# 4. EXÉCUTION
# ============================================================

def main():
    for name, path in FILES.items():
        df = load_data(name, path)
        analyze_relations(name, df)

    print("\n" + "=" * 75)
    print("ANALYSE TERMINÉE")
    print(f"Rapports enregistrés dans : {OUTPUT_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    main()
