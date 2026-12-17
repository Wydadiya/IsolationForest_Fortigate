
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

OUTPUT_DIR = BASE_DIR / "rapport_verification_logid"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Colonnes utilisées pour l'analyse
REQUIRED_COLUMNS = [
    "logid",
    "subtype",
    "sessionid",
    "sentbyte",
    "rcvdbyte",
    "sentpkt",
    "rcvdpkt",
    "duration",
]

NUMERIC_COLUMNS = [
    "duration",
    "sentbyte",
    "rcvdbyte",
    "sentpkt",
    "rcvdpkt",
]

LOGID_DESCRIPTIONS = {
    "0000000013": "Fin de session forward",
    "0000000020": "Statistiques périodiques de session",
    "0000000011": "Échec de connexion (ip-conn)",
    "0001000014": "Trafic local",
}


# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

def normalize_logid(series):
    """
    Normalise logid en chaîne de caractères pour éviter
    les différences de format entre fichiers.
    """
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(10)
    )


def save_table(df, filename):
    """Enregistre un tableau au format CSV."""
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=True, encoding="utf-8-sig")
    print(f"Rapport créé : {path}")


def load_data(name, path):
    """Charge un Parquet et vérifie les colonnes nécessaires."""
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable pour {name} : {path}"
        )

    df = pd.read_parquet(path)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} : colonnes absentes : {missing_columns}"
        )

    df = df.copy()

    # Normalisation de logid
    df["logid"] = normalize_logid(df["logid"])

    # Conversion des variables numériques
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Conversion de sessionid en chaîne pour les comparaisons
    df["sessionid"] = df["sessionid"].astype("string").str.strip()

    return df


# ============================================================
# 3. ANALYSE D'UN FICHIER
# ============================================================

def analyze_file(name, df):
    print("\n" + "=" * 75)
    print(f"ANALYSE : {name}")
    print("=" * 75)

    print(f"Nombre de lignes : {len(df):,}")
    print(f"Nombre de colonnes chargées : {len(df.columns)}")

    # --------------------------------------------------------
    # A. Distribution des logid
    # --------------------------------------------------------

    logid_counts = (
        df["logid"]
        .value_counts(dropna=False)
        .rename("nombre_lignes")
        .to_frame()
    )

    logid_counts["pourcentage"] = (
        logid_counts["nombre_lignes"] / len(df) * 100
    )

    logid_counts["interpretation_a_verifier"] = [
        LOGID_DESCRIPTIONS.get(str(logid), "Non documenté")
        for logid in logid_counts.index
    ]

    save_table(
        logid_counts,
        f"{name}_distribution_logid.csv"
    )

    print("\nDistribution des logid :")
    print(logid_counts.to_string())

    # --------------------------------------------------------
    # B. Combinaisons logid x subtype
    # --------------------------------------------------------

    cross_count = pd.crosstab(
        df["logid"],
        df["subtype"],
        dropna=False
    )

    save_table(
        cross_count,
        f"{name}_logid_par_subtype.csv"
    )

    print("\nCombinaisons logid x subtype :")
    print(cross_count.to_string())

    # --------------------------------------------------------
    # C. Nombre de sessions distinctes par logid
    # --------------------------------------------------------

    valid_sessions = df[df["sessionid"].notna()].copy()

    sessions_by_logid = (
        valid_sessions.groupby("logid")
        .agg(
            nombre_lignes=("sessionid", "size"),
            sessions_distinctes=("sessionid", "nunique"),
        )
    )

    sessions_by_logid["lignes_par_session_distincte"] = (
        sessions_by_logid["nombre_lignes"]
        / sessions_by_logid["sessions_distinctes"].replace(0, np.nan)
    )

    save_table(
        sessions_by_logid,
        f"{name}_sessions_par_logid.csv"
    )

    print("\nSessions distinctes par logid :")
    print(sessions_by_logid.to_string())

    # --------------------------------------------------------
    # D. Combinaisons logid x subtype par session
    # --------------------------------------------------------

    session_combinations = (
        valid_sessions.groupby("sessionid")
        .agg(
            nombre_lignes=("sessionid", "size"),
            nombre_logid=("logid", "nunique"),
            logid_observes=(
                "logid",
                lambda s: " | ".join(sorted(s.dropna().unique()))
            ),
            subtype_observes=(
                "subtype",
                lambda s: " | ".join(
                    sorted(s.dropna().astype(str).unique())
                )
            ),
        )
    )

    repeated_sessions = session_combinations[
        session_combinations["nombre_lignes"] > 1
    ].copy()

    save_table(
        session_combinations,
        f"{name}_details_sessions.csv"
    )

    save_table(
        repeated_sessions,
        f"{name}_sessions_repetees.csv"
    )

    print("\nRésumé des répétitions :")
    print(f"Sessions avec plusieurs lignes : {len(repeated_sessions):,}")
    print(
        "Sessions associées à plusieurs logid : "
        f"{(session_combinations['nombre_logid'] > 1).sum():,}"
    )

    # --------------------------------------------------------
    # E. Vérification de l'évolution des compteurs
    # --------------------------------------------------------
    # eventtime sert à ordonner les observations si disponible.
    # On ne somme pas les compteurs : on étudie leur évolution.

    if "eventtime" in df.columns:
        ordered_df = df.sort_values("eventtime", kind="stable")
    else:
        ordered_df = df.copy()

    repeated_data = ordered_df[
        ordered_df["sessionid"].notna()
        & ordered_df["sessionid"].duplicated(keep=False)
    ].copy()

    evolution_rows = []

    for session_id, group in repeated_data.groupby(
        "sessionid", sort=False
    ):
        group = group.reset_index(drop=True)

        if len(group) < 2:
            continue

        for col in NUMERIC_COLUMNS:
            values = group[col].dropna()

            if len(values) < 2:
                continue

            differences = values.diff().dropna()

            evolution_rows.append({
                "sessionid": session_id,
                "variable": col,
                "nombre_valeurs": len(values),
                "premiere_valeur": values.iloc[0],
                "derniere_valeur": values.iloc[-1],
                "valeurs_non_decroissantes": bool(
                    (differences >= 0).all()
                ),
                "valeurs_strictement_croissantes": bool(
                    (differences > 0).all()
                ),
            })

    evolution_df = pd.DataFrame(evolution_rows)

    if not evolution_df.empty:
        evolution_summary = (
            evolution_df.groupby("variable")
            .agg(
                sessions_etudiees=("sessionid", "nunique"),
                proportion_non_decroissante=(
                    "valeurs_non_decroissantes", "mean"
                ),
                proportion_strictement_croissante=(
                    "valeurs_strictement_croissantes", "mean"
                ),
            )
        )

        evolution_summary[
            [
                "proportion_non_decroissante",
                "proportion_strictement_croissante",
            ]
        ] *= 100

        save_table(
            evolution_df,
            f"{name}_evolution_compteurs_detail.csv"
        )

        save_table(
            evolution_summary,
            f"{name}_evolution_compteurs_resume.csv"
        )

        print("\nÉvolution des compteurs sur les sessions répétées (%) :")
        print(evolution_summary.round(2).to_string())
    else:
        print(
            "\nPas assez de données répétées pour analyser "
            "l'évolution des compteurs."
        )

    # --------------------------------------------------------
    # F. Statistiques numériques par logid
    # --------------------------------------------------------

    numeric_summary = (
        df.groupby("logid")[NUMERIC_COLUMNS]
        .agg(["count", "mean", "std", "min", "median", "max"])
    )

    save_table(
        numeric_summary,
        f"{name}_statistiques_numeriques_par_logid.csv"
    )

    print("\nStatistiques numériques par logid :")
    print(numeric_summary.to_string())

    # --------------------------------------------------------
    # G. Données manquantes par logid
    # --------------------------------------------------------

    missing_summary = (
        df.groupby("logid")[NUMERIC_COLUMNS]
        .apply(lambda group: group.isna().mean() * 100)
    )

    save_table(
        missing_summary,
        f"{name}_valeurs_manquantes_par_logid.csv"
    )

    print("\nValeurs manquantes par logid (%) :")
    print(missing_summary.round(2).to_string())

    # --------------------------------------------------------
    # H. Population candidate pour le premier modèle
    # --------------------------------------------------------

    candidate = df[
        (df["subtype"].astype("string").str.lower() == "forward")
        & (df["logid"] == "0000000013")
    ].copy()

    candidate_summary = pd.DataFrame([{
        "fichier": name,
        "lignes_totales": len(df),
        "lignes_candidate": len(candidate),
        "pourcentage_conserve": (
            len(candidate) / len(df) * 100 if len(df) else 0
        ),
        "sessions_distinctes_candidate": (
            candidate["sessionid"].nunique()
        ),
        "lignes_candidate_sans_sessionid": (
            candidate["sessionid"].isna().sum()
        ),
    }])

    save_table(
        candidate_summary,
        f"{name}_population_candidate.csv"
    )

    print("\nPopulation candidate : logid=13 et subtype=forward")
    print(candidate_summary.to_string(index=False))

    return df, session_combinations, candidate_summary


# ============================================================
# 4. COMPARAISON ENTRE LES DEUX FICHIERS
# ============================================================

def compare_files(df1, df2):
    print("\n" + "=" * 75)
    print("COMPARAISON ENTRE TRAFFIC1 ET TRAFFIC2")
    print("=" * 75)

    # --------------------------------------------------------
    # A. Sessions communes entre les fichiers
    # --------------------------------------------------------

    sessions1 = set(df1["sessionid"].dropna().astype(str))
    sessions2 = set(df2["sessionid"].dropna().astype(str))

    common_sessions = sessions1.intersection(sessions2)

    overlap_summary = pd.DataFrame([{
        "sessions_distinctes_traffic1": len(sessions1),
        "sessions_distinctes_traffic2": len(sessions2),
        "sessions_communes": len(common_sessions),
        "pourcentage_traffic1_commun": (
            len(common_sessions) / len(sessions1) * 100
            if sessions1 else 0
        ),
        "pourcentage_traffic2_commun": (
            len(common_sessions) / len(sessions2) * 100
            if sessions2 else 0
        ),
    }])

    save_table(overlap_summary, "comparaison_sessions_entre_fichiers.csv")

    print("\nSessions communes entre les deux fichiers :")
    print(overlap_summary.round(3).to_string(index=False))

    # --------------------------------------------------------
    # B. Comparaison des distributions logid
    # --------------------------------------------------------

    distribution = pd.DataFrame({
        "Traffic1": df1["logid"].value_counts(normalize=True) * 100,
        "Traffic2": df2["logid"].value_counts(normalize=True) * 100,
    }).fillna(0)

    distribution.index.name = "logid"

    save_table(distribution, "comparaison_distribution_logid.csv")

    print("\nDistribution des logid dans les deux fichiers (%) :")
    print(distribution.round(3).to_string())

    # --------------------------------------------------------
    # C. Comparaison des populations candidates
    # --------------------------------------------------------

    candidate1 = df1[
        (df1["subtype"].astype("string").str.lower() == "forward")
        & (df1["logid"] == "0000000013")
    ]

    candidate2 = df2[
        (df2["subtype"].astype("string").str.lower() == "forward")
        & (df2["logid"] == "0000000013")
    ]

    candidate_sessions1 = set(
        candidate1["sessionid"].dropna().astype(str)
    )
    candidate_sessions2 = set(
        candidate2["sessionid"].dropna().astype(str)
    )

    candidate_overlap = candidate_sessions1.intersection(
        candidate_sessions2
    )

    candidate_comparison = pd.DataFrame([{
        "lignes_candidate_traffic1": len(candidate1),
        "lignes_candidate_traffic2": len(candidate2),
        "sessions_candidate_traffic1": len(candidate_sessions1),
        "sessions_candidate_traffic2": len(candidate_sessions2),
        "sessions_candidate_communes": len(candidate_overlap),
    }])

    save_table(
        candidate_comparison,
        "comparaison_sessions_candidates.csv"
    )

    print("\nComparaison des populations candidates :")
    print(candidate_comparison.to_string(index=False))


# ============================================================
# 5. EXÉCUTION
# ============================================================

def main():
    loaded_data = {}
    session_tables = {}
    candidate_summaries = {}

    for name, path in FILES.items():
        df, session_table, candidate_summary = analyze_file(
            name,
            load_data(name, path)
        )

        loaded_data[name] = df
        session_tables[name] = session_table
        candidate_summaries[name] = candidate_summary

    compare_files(
        loaded_data["Traffic1"],
        loaded_data["Traffic2"]
    )

    all_candidates = pd.concat(
        candidate_summaries.values(),
        ignore_index=True
    )

    save_table(
        all_candidates,
        "synthese_populations_candidates.csv"
    )

    print("\n" + "=" * 75)
    print("ANALYSE TERMINÉE")
    print(f"Tous les rapports sont dans : {OUTPUT_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    main()
