
from pathlib import Path
import json
import pandas as pd
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\A_ENSIAS\Stage\Stage d'été")

INPUT_FILES = {
    "Traffic1": BASE_DIR / "data_filtered" / "Traffic1_VDOM_WEB.parquet",
    "Traffic2": BASE_DIR / "data_filtered" / "Traffic2_VDOM_WEB.parquet",
}

OUTPUT_DIR = BASE_DIR / "rapport_verifications"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Seuils utilisés pour repérer les colonnes incomplètes
MISSING_THRESHOLDS = [50, 80, 95, 99]

# Nombre maximum de valeurs affichées pour les variables catégorielles
TOP_N = 30

# Variables servant à identifier les groupes à étudier
GROUP_FIELDS = ["subtype", "logid", "devid"]

# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

def write_csv(df, filename):
    """Enregistre un rapport CSV."""
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[OK] {path.name} : {len(df)} lignes")


def value_label(value):
    """Représentation lisible des valeurs manquantes et des valeurs réelles."""
    if pd.isna(value):
        return "<VALEUR_MANQUANTE>"
    return str(value)


def get_missing_profile(df, file_name):
    """Profil de valeurs manquantes pour chaque colonne."""
    result = pd.DataFrame({
        "fichier": file_name,
        "colonne": df.columns,
        "nb_lignes": len(df),
        "nb_manquantes": df.isna().sum().values,
        "taux_manquant_pct": (
            df.isna().mean().values * 100
        ).round(4),
        "nb_non_manquantes": df.notna().sum().values,
        "nb_valeurs_distinctes": [
            df[col].nunique(dropna=True) for col in df.columns
        ],
        "type_donnee": [
            str(df[col].dtype) for col in df.columns
        ],
    })

    result["taux_manquant_pct"] = result[
        "taux_manquant_pct"
    ].round(4)

    return result.sort_values(
        ["taux_manquant_pct", "colonne"],
        ascending=[False, True]
    )


def get_value_distribution(df, file_name, column):
    """Effectifs et proportions des valeurs d'une colonne."""
    if column not in df.columns:
        return pd.DataFrame()

    counts = df[column].map(value_label).value_counts(dropna=False)

    result = counts.rename_axis("valeur").reset_index(name="effectif")
    result.insert(0, "colonne", column)
    result.insert(0, "fichier", file_name)
    result["proportion_pct"] = (
        result["effectif"] / len(df) * 100
    ).round(4)

    return result


def get_crosstab(df, file_name, col_a, col_b):
    """Table de contingence avec effectifs et pourcentages."""
    if col_a not in df.columns or col_b not in df.columns:
        return pd.DataFrame()

    temp = df[[col_a, col_b]].copy()
    temp[col_a] = temp[col_a].map(value_label)
    temp[col_b] = temp[col_b].map(value_label)

    counts = pd.crosstab(temp[col_a], temp[col_b], dropna=False)

    result = counts.stack().rename("effectif").reset_index()
    result.columns = [col_a, col_b, "effectif"]
    result.insert(0, "fichier", file_name)
    result["proportion_lignes_pct"] = (
        result["effectif"] / len(df) * 100
    ).round(4)

    return result


def get_session_profile(df, file_name):
    """Analyse des répétitions de sessionid dans un fichier."""
    if "sessionid" not in df.columns:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    sid = df["sessionid"]
    valid = sid.notna()
    counts = sid[valid].value_counts()

    n_rows = len(df)
    n_valid = int(valid.sum())
    n_missing = int((~valid).sum())
    n_unique = int(counts.size)
    repeated = counts[counts > 1]

    summary = pd.DataFrame([{
        "fichier": file_name,
        "nb_lignes_total": n_rows,
        "sessionid_manquants": n_missing,
        "sessionid_renseignes": n_valid,
        "nb_sessionid_distincts": n_unique,
        "nb_sessions_repetes": int((counts > 1).sum()),
        "pct_sessions_repetes": (
            (counts > 1).mean() * 100 if n_unique else np.nan
        ),
        "nb_lignes_appartenant_sessions_repetes": int(
            counts[counts > 1].sum()
        ),
        "pct_lignes_dans_sessions_repetes": (
            counts[counts > 1].sum() / n_rows * 100
            if n_rows else np.nan
        ),
        "max_lignes_par_session": (
            int(counts.max()) if n_unique else 0
        ),
    }])

    distribution = (
        counts.value_counts()
        .sort_index()
        .rename_axis("nb_lignes_par_session")
        .reset_index(name="nb_sessions")
    )
    distribution.insert(0, "fichier", file_name)

    repeated_ids = repeated.rename_axis(
        "sessionid"
    ).reset_index(name="nb_lignes")
    repeated_ids.insert(0, "fichier", file_name)
    repeated_ids = repeated_ids.sort_values(
        "nb_lignes", ascending=False
    )

    return summary, distribution, repeated_ids


def get_session_group_checks(df, file_name):
    """
    Vérifie si une session apparaît avec plusieurs subtype,
    logid ou devid. Ces situations méritent une inspection.
    """
    needed = [
        c for c in ["sessionid", "subtype", "logid", "devid"]
        if c in df.columns
    ]

    if "sessionid" not in needed:
        return pd.DataFrame()

    temp = df[needed].copy()
    temp = temp[temp["sessionid"].notna()]

    aggregations = {}
    for col in ["subtype", "logid", "devid"]:
        if col in temp.columns:
            aggregations[f"nb_{col}_distincts"] = (
                col, "nunique"
            )

    if not aggregations:
        return pd.DataFrame()

    grouped = temp.groupby("sessionid").agg(**aggregations)
    grouped["nb_lignes_session"] = temp.groupby("sessionid").size()

    conditions = []
    for col in ["subtype", "logid", "devid"]:
        name = f"nb_{col}_distincts"
        if name in grouped.columns:
            conditions.append(grouped[name] > 1)

    if conditions:
        suspicious = grouped.loc[np.logical_or.reduce(conditions)]
    else:
        suspicious = grouped.iloc[0:0]

    suspicious = suspicious.reset_index()
    suspicious.insert(0, "fichier", file_name)

    return suspicious.sort_values(
        "nb_lignes_session", ascending=False
    )


def get_missingness_by_group(df, file_name, group_field):
    """
    Taux de valeurs manquantes pour chaque colonne,
    séparément dans chaque groupe subtype, logid ou devid.
    """
    if group_field not in df.columns:
        return pd.DataFrame()

    rows = []

    for group_value, group_df in df.groupby(
        group_field, dropna=False
    ):
        for col in df.columns:
            rows.append({
                "fichier": file_name,
                "champ_groupe": group_field,
                "valeur_groupe": value_label(group_value),
                "colonne_analysee": col,
                "nb_lignes_groupe": len(group_df),
                "nb_manquantes": int(group_df[col].isna().sum()),
                "taux_manquant_pct": round(
                    group_df[col].isna().mean() * 100, 4
                ),
                "nb_distinctes_non_manquantes": int(
                    group_df[col].nunique(dropna=True)
                ),
            })

    return pd.DataFrame(rows)


def get_numeric_summary(df, file_name):
    """Résumé descriptif des colonnes numériques."""
    numeric = df.select_dtypes(include="number")

    if numeric.empty:
        return pd.DataFrame()

    result = numeric.describe(
        percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]
    ).T.reset_index(names="colonne")

    result.insert(0, "fichier", file_name)
    return result


# ============================================================
# 3. CHARGEMENT ET VÉRIFICATION DES FICHIERS
# ============================================================

data = {}
overview_rows = []
missing_profiles = []
distributions = []
crosstabs = []
session_summaries = []
session_distributions = []
repeated_session_ids = []
session_group_checks = []
missing_by_group = []
numeric_summaries = []
constant_fields = []
high_missing_fields = []

for file_name, path in INPUT_FILES.items():
    print(f"\nLecture de {file_name} : {path}")

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}\n"
            "Vérifie le chemin dans INPUT_FILES."
        )

    df = pd.read_parquet(path)
    data[file_name] = df

    print(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")

    overview_rows.append({
        "fichier": file_name,
        "chemin": str(path),
        "nb_lignes": len(df),
        "nb_colonnes": len(df.columns),
        "nb_cellules_manquantes": int(df.isna().sum().sum()),
        "taux_manquant_global_pct": round(
            df.isna().to_numpy().mean() * 100, 4
        ),
        "nb_lignes_dupliquees_completes": int(
            df.duplicated().sum()
        ),
    })

    # --------------------------------------------------------
    # A. Profil général et valeurs manquantes
    # --------------------------------------------------------
    profile = get_missing_profile(df, file_name)
    missing_profiles.append(profile)

    high_missing = profile[
        profile["taux_manquant_pct"] >= 50
    ].copy()
    high_missing_fields.append(high_missing)

    constant = profile[
        (profile["nb_valeurs_distinctes"] <= 1)
    ].copy()
    constant_fields.append(constant)

    numeric_summaries.append(get_numeric_summary(df, file_name))

    # --------------------------------------------------------
    # B. Distribution de subtype, logid et devid
    # --------------------------------------------------------
    for col in GROUP_FIELDS:
        if col in df.columns:
            distributions.append(
                get_value_distribution(df, file_name, col)
            )

    # Tables croisées : association entre les groupes
    for col_a, col_b in [
        ("subtype", "logid"),
        ("subtype", "devid"),
        ("logid", "devid"),
    ]:
        table = get_crosstab(df, file_name, col_a, col_b)
        if not table.empty:
            crosstabs.append(table)

    # --------------------------------------------------------
    # C. Répétitions de sessionid
    # --------------------------------------------------------
    summary, distribution, repeated = get_session_profile(
        df, file_name
    )

    if not summary.empty:
        session_summaries.append(summary)
    if not distribution.empty:
        session_distributions.append(distribution)
    if not repeated.empty:
        repeated_session_ids.append(repeated)

    group_check = get_session_group_checks(df, file_name)
    if not group_check.empty:
        session_group_checks.append(group_check)

    # --------------------------------------------------------
    # D. Valeurs manquantes par subtype, logid et devid
    # --------------------------------------------------------
    for group_field in GROUP_FIELDS:
        result = get_missingness_by_group(
            df, file_name, group_field
        )
        if not result.empty:
            missing_by_group.append(result)


# ============================================================
# 4. COMPARAISON DES DEUX FICHIERS
# ============================================================

df1 = data["Traffic1"]
df2 = data["Traffic2"]

all_columns = sorted(set(df1.columns) | set(df2.columns))

column_comparison = []
for col in all_columns:
    in_1 = col in df1.columns
    in_2 = col in df2.columns

    column_comparison.append({
        "colonne": col,
        "presente_Traffic1": in_1,
        "presente_Traffic2": in_2,
        "dtype_Traffic1": str(df1[col].dtype) if in_1 else None,
        "dtype_Traffic2": str(df2[col].dtype) if in_2 else None,
        "distinctes_Traffic1": (
            int(df1[col].nunique(dropna=True)) if in_1 else None
        ),
        "distinctes_Traffic2": (
            int(df2[col].nunique(dropna=True)) if in_2 else None
        ),
        "manquantes_pct_Traffic1": (
            round(df1[col].isna().mean() * 100, 4)
            if in_1 else None
        ),
        "manquantes_pct_Traffic2": (
            round(df2[col].isna().mean() * 100, 4)
            if in_2 else None
        ),
    })

column_comparison = pd.DataFrame(column_comparison)

# ------------------------------------------------------------
# 5. IDENTIFIANTS ET TEMPS : taux d'unicité et plages observées
# ------------------------------------------------------------

identity_time_rows = []

for file_name, df in data.items():
    for col in [
        "id", "sessionid", "eventtime", "itime",
        "date", "time", "devid"
    ]:
        if col not in df.columns:
            continue

        non_null = df[col].dropna()

        identity_time_rows.append({
            "fichier": file_name,
            "colonne": col,
            "nb_non_manquants": len(non_null),
            "nb_distinctes": non_null.nunique(),
            "taux_unicite_pct": round(
                non_null.nunique() / len(non_null) * 100, 4
            ) if len(non_null) else np.nan,
            "valeur_min_lexicale_ou_numerique": (
                str(non_null.min()) if len(non_null) else None
            ),
            "valeur_max_lexicale_ou_numerique": (
                str(non_null.max()) if len(non_null) else None
            ),
        })

# ------------------------------------------------------------
# 6. Résumé des champs très incomplets selon les groupes
# ------------------------------------------------------------

if missing_by_group:
    missing_by_group_df = pd.concat(
        missing_by_group, ignore_index=True
    )

    # On repère les colonnes ayant au moins 50 % de valeurs
    # manquantes dans un groupe donné.
    missing_by_group_high = missing_by_group_df[
        missing_by_group_df["taux_manquant_pct"] >= 50
    ].copy()
else:
    missing_by_group_df = pd.DataFrame()
    missing_by_group_high = pd.DataFrame()


# ============================================================
# 7. EXPORT DES RAPPORTS
# ============================================================

write_csv(pd.DataFrame(overview_rows), "01_vue_ensemble.csv")

write_csv(
    pd.concat(missing_profiles, ignore_index=True),
    "02_profil_valeurs_manquantes.csv"
)

write_csv(
    pd.concat(high_missing_fields, ignore_index=True),
    "03_champs_au_moins_50pct_manquants.csv"
)

write_csv(
    pd.concat(constant_fields, ignore_index=True),
    "04_champs_constants_ou_sans_valeur_distincte.csv"
)

write_csv(
    pd.concat(distributions, ignore_index=True),
    "05_distributions_subtype_logid_devid.csv"
)

write_csv(
    pd.concat(crosstabs, ignore_index=True),
    "06_tables_croisees_groupes.csv"
)

write_csv(
    pd.concat(session_summaries, ignore_index=True)
    if session_summaries else pd.DataFrame(),
    "07_resume_sessions.csv"
)

write_csv(
    pd.concat(session_distributions, ignore_index=True)
    if session_distributions else pd.DataFrame(),
    "08_distribution_taille_sessions.csv"
)

write_csv(
    pd.concat(repeated_session_ids, ignore_index=True)
    if repeated_session_ids else pd.DataFrame(),
    "09_sessions_repetees.csv"
)

write_csv(
    pd.concat(session_group_checks, ignore_index=True)
    if session_group_checks else pd.DataFrame(),
    "10_sessions_avec_groupes_multiples.csv"
)

write_csv(
    column_comparison,
    "11_comparaison_colonnes_entre_fichiers.csv"
)

write_csv(
    pd.DataFrame(identity_time_rows),
    "12_unicite_identifiants_et_temps.csv"
)

write_csv(
    pd.concat(numeric_summaries, ignore_index=True)
    if numeric_summaries else pd.DataFrame(),
    "13_resume_colonnes_numeriques.csv"
)

write_csv(
    missing_by_group_df,
    "14_valeurs_manquantes_par_groupe.csv"
)

write_csv(
    missing_by_group_high,
    "15_champs_incomplets_par_groupe.csv"
)


# ============================================================
# 8. RAPPORT JSON SYNTHÉTIQUE
# ============================================================

summary_json = {
    "fichiers": {},
    "seuils_manquants_pct": MISSING_THRESHOLDS,
    "seuils_interpretation": {
        "50": "Champ incomplet : inspection recommandée",
        "80": "Champ très incomplet",
        "95": "Champ presque toujours manquant",
        "99": "Champ exceptionnellement renseigné",
    },
}

for file_name, df in data.items():
    profile = get_missing_profile(df, file_name)

    session_summary, _, _ = get_session_profile(df, file_name)

    threshold_counts = {}
    for threshold in MISSING_THRESHOLDS:
        threshold_counts[str(threshold)] = int(
            (profile["taux_manquant_pct"] >= threshold).sum()
        )

    summary_json["fichiers"][file_name] = {
        "nb_lignes": len(df),
        "nb_colonnes": len(df.columns),
        "nb_colonnes_manquantes_au_moins_50pct":
            threshold_counts["50"],
        "nb_colonnes_manquantes_au_moins_80pct":
            threshold_counts["80"],
        "nb_colonnes_manquantes_au_moins_95pct":
            threshold_counts["95"],
        "nb_colonnes_manquantes_au_moins_99pct":
            threshold_counts["99"],
        "sessions": (
            session_summary.iloc[0].to_dict()
            if not session_summary.empty else {}
        ),
    }

json_path = OUTPUT_DIR / "16_synthese.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary_json, f, ensure_ascii=False, indent=2, default=str)

print("\n" + "=" * 60)
print("ANALYSE TERMINÉE")
print(f"Rapports enregistrés dans : {OUTPUT_DIR}")
print("=" * 60)
