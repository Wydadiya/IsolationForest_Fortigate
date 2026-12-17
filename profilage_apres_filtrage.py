
from pathlib import Path
import pandas as pd
import numpy as np
import json

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASETS = {
    "Traffic1": BASE_DIR / "data_filtered" / "Traffic1_VDOM_WEB.parquet",
    "Traffic2": BASE_DIR / "data_filtered" / "Traffic2_VDOM_WEB.parquet",
}

OUTPUT_DIR = BASE_DIR / "rapport_profilage_filtre"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Seuils de signalement : ils ne déclenchent aucune suppression.
HIGH_NULL_THRESHOLD = 90.0
VERY_HIGH_NULL_THRESHOLD = 95.0

# Nombre maximal d'exemples affichés pour chaque colonne.
MAX_EXAMPLES = 5


# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

def get_examples(series, max_examples=MAX_EXAMPLES):
    """Retourne quelques valeurs distinctes non manquantes."""
    values = series.dropna().drop_duplicates().head(max_examples)
    return " | ".join(str(value) for value in values)


def profile_dataset(name, path):
    """Construit le profil détaillé d'un fichier Parquet."""

    print("\n" + "=" * 70)
    print(f"PROFILAGE : {name}")
    print("=" * 70)

    if not path.exists():
        print(f"ERREUR : fichier introuvable : {path}")
        return None, None

    df = pd.read_parquet(path)

    print(f"Fichier : {path}")
    print(f"Nombre de lignes : {len(df):,}")
    print(f"Nombre de colonnes : {len(df.columns)}")

    records = []

    for col in df.columns:
        s = df[col]

        n_rows = len(s)
        n_missing = int(s.isna().sum())
        missing_pct = (
            100 * n_missing / n_rows if n_rows > 0 else np.nan
        )

        n_unique = int(s.nunique(dropna=True))

        # Nombre de valeurs distinctes en proportion des lignes.
        unique_ratio_pct = (
            100 * n_unique / n_rows if n_rows > 0 else np.nan
        )

        if n_rows == 0:
            preliminary_status = "DATASET VIDE"
        elif n_unique == 0:
            preliminary_status = "AUCUNE VALEUR EXPLOITABLE"
        elif n_unique == 1:
            preliminary_status = "CONSTANTE"
        elif missing_pct >= VERY_HIGH_NULL_THRESHOLD:
            preliminary_status = "PLUS DE 95 % MANQUANT"
        elif missing_pct >= HIGH_NULL_THRESHOLD:
            preliminary_status = "PLUS DE 90 % MANQUANT"
        else:
            preliminary_status = "À EXAMINER"

        records.append({
            "dataset": name,
            "colonne": col,
            "type_pandas": str(s.dtype),
            "nb_lignes": n_rows,
            "nb_manquants": n_missing,
            "pct_manquants": round(missing_pct, 4),
            "nb_valeurs_distinctes": n_unique,
            "pct_valeurs_distinctes": round(unique_ratio_pct, 4),
            "valeurs_exemples": get_examples(s),
            "statut_preliminaire": preliminary_status,
        })

    profile = pd.DataFrame(records)

    # Résumé des colonnes
    print("\nRépartition des statuts préliminaires :")
    print(profile["statut_preliminaire"].value_counts().to_string())

    print("\nColonnes constantes :")
    constants = profile.loc[
        profile["statut_preliminaire"] == "CONSTANTE",
        ["colonne", "valeurs_exemples"]
    ]

    if constants.empty:
        print("Aucune.")
    else:
        print(constants.to_string(index=False))

    print("\nColonnes avec au moins 90 % de valeurs manquantes :")
    sparse = profile.loc[
        profile["pct_manquants"] >= HIGH_NULL_THRESHOLD,
        ["colonne", "type_pandas", "pct_manquants",
         "nb_valeurs_distinctes", "valeurs_exemples"]
    ].sort_values("pct_manquants", ascending=False)

    if sparse.empty:
        print("Aucune.")
    else:
        print(sparse.to_string(index=False))

    # Export du profil individuel
    csv_path = OUTPUT_DIR / f"{name}_profil_colonnes.csv"
    profile.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\nProfil enregistré : {csv_path}")

    return df, profile


# ============================================================
# 3. PROFILAGE DES DEUX FICHIERS
# ============================================================

dataframes = {}
profiles = {}

for name, path in DATASETS.items():
    df, profile = profile_dataset(name, path)

    if df is not None:
        dataframes[name] = df
        profiles[name] = profile


# ============================================================
# 4. COMPARAISON DES SCHÉMAS
# ============================================================

print("\n" + "=" * 70)
print("COMPARAISON DES COLONNES")
print("=" * 70)

if "Traffic1" in dataframes and "Traffic2" in dataframes:

    cols1 = set(dataframes["Traffic1"].columns)
    cols2 = set(dataframes["Traffic2"].columns)

    common_cols = sorted(cols1 & cols2)
    only_traffic1 = sorted(cols1 - cols2)
    only_traffic2 = sorted(cols2 - cols1)

    print(f"Colonnes communes : {len(common_cols)}")
    print(f"Colonnes uniquement dans Traffic1 : {len(only_traffic1)}")
    print(f"Colonnes uniquement dans Traffic2 : {len(only_traffic2)}")

    print("\nColonnes uniquement dans Traffic1 :")
    print(only_traffic1 if only_traffic1 else "Aucune")

    print("\nColonnes uniquement dans Traffic2 :")
    print(only_traffic2 if only_traffic2 else "Aucune")

    # Tableau de comparaison, colonne par colonne
    p1 = profiles["Traffic1"].set_index("colonne")
    p2 = profiles["Traffic2"].set_index("colonne")

    comparison_records = []

    for col in sorted(cols1 | cols2):
        r1 = p1.loc[col] if col in p1.index else None
        r2 = p2.loc[col] if col in p2.index else None

        comparison_records.append({
            "colonne": col,
            "presente_Traffic1": r1 is not None,
            "presente_Traffic2": r2 is not None,
            "type_Traffic1": r1["type_pandas"] if r1 is not None else None,
            "type_Traffic2": r2["type_pandas"] if r2 is not None else None,
            "manquants_pct_Traffic1": (
                r1["pct_manquants"] if r1 is not None else np.nan
            ),
            "manquants_pct_Traffic2": (
                r2["pct_manquants"] if r2 is not None else np.nan
            ),
            "distincts_Traffic1": (
                r1["nb_valeurs_distinctes"] if r1 is not None else np.nan
            ),
            "distincts_Traffic2": (
                r2["nb_valeurs_distinctes"] if r2 is not None else np.nan
            ),
            "statut_Traffic1": (
                r1["statut_preliminaire"] if r1 is not None else "ABSENTE"
            ),
            "statut_Traffic2": (
                r2["statut_preliminaire"] if r2 is not None else "ABSENTE"
            ),
        })

    comparison = pd.DataFrame(comparison_records)

    comparison_path = OUTPUT_DIR / "comparaison_Traffic1_Traffic2.csv"
    comparison.to_csv(
        comparison_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nComparaison enregistrée : {comparison_path}")


# ============================================================
# 5. RAPPORT JSON RÉCAPITULATIF
# ============================================================

summary = {
    "fichiers_analyses": {},
    "comparaison": {},
    "avertissement": (
        "Les statuts sont des indicateurs de profilage. "
        "Aucune colonne n'est supprimée automatiquement. "
        "Une forte proportion de valeurs manquantes ne suffit pas "
        "à justifier l'exclusion d'un champ."
    ),
}

for name, df in dataframes.items():
    profile = profiles[name]

    summary["fichiers_analyses"][name] = {
        "nombre_lignes": int(len(df)),
        "nombre_colonnes": int(len(df.columns)),
        "colonnes_constantes": profile.loc[
            profile["statut_preliminaire"] == "CONSTANTE",
            "colonne"
        ].tolist(),
        "colonnes_sans_valeur_exploitable": profile.loc[
            profile["statut_preliminaire"] == "AUCUNE VALEUR EXPLOITABLE",
            "colonne"
        ].tolist(),
        "colonnes_plus_de_90_pct_manquants": profile.loc[
            profile["pct_manquants"] >= HIGH_NULL_THRESHOLD,
            "colonne"
        ].tolist(),
    }

if "Traffic1" in dataframes and "Traffic2" in dataframes:
    summary["comparaison"] = {
        "colonnes_communes": common_cols,
        "uniquement_Traffic1": only_traffic1,
        "uniquement_Traffic2": only_traffic2,
    }

json_path = OUTPUT_DIR / "synthese_profilage.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 70)
print("PROFILAGE TERMINÉ")
print("=" * 70)
print(f"Dossier des rapports : {OUTPUT_DIR.resolve()}")
print("Aucune donnée source n'a été modifiée.")
