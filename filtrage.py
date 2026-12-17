from pathlib import Path
import pandas as pd

# ==================================================
# 1. CONFIGURATION
# ==================================================

# À adapter selon l'emplacement de tes fichiers
DATA_DIR = Path("data")
OUTPUT_DIR = Path("data_filtered")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Traffic1": DATA_DIR / "Logs_Traffic1.parquet",
    "Traffic2": DATA_DIR / "Logs_Traffic2.parquet",
}

VDOM_CIBLE = "VDOM_WEB"


# ==================================================
# 2. FILTRAGE
# ==================================================

for nom, chemin in FILES.items():

    print(f"\n{'=' * 50}")
    print(f"Traitement de {nom}")
    print(f"{'=' * 50}")

    if not chemin.exists():
        print(f"ERREUR : fichier introuvable : {chemin}")
        continue

    # Chargement du fichier original
    df = pd.read_parquet(chemin)

    print(f"Nombre de lignes initial : {len(df):,}")
    print(f"Nombre de colonnes initial : {len(df.columns)}")

    # Vérification de la colonne vd
    if "vd" not in df.columns:
        print("ERREUR : la colonne 'vd' est absente.")
        continue

    # Résumé des VDOM avant filtrage
    print("\nRépartition des VDOM avant filtrage :")
    print(df["vd"].value_counts(dropna=False))

    # Filtrage sans supprimer aucune colonne
    df_filtered = df.loc[df["vd"] == VDOM_CIBLE].copy()

    # Enregistrement dans un nouveau fichier
    output_path = OUTPUT_DIR / f"{nom}_VDOM_WEB.parquet"
    df_filtered.to_parquet(output_path, index=False)

    # Vérifications
    print("\nRésultat du filtrage :")
    print(f"Lignes conservées : {len(df_filtered):,}")
    print(f"Lignes exclues : {len(df) - len(df_filtered):,}")
    print(f"Colonnes conservées : {len(df_filtered.columns)}")
    print(f"VDOM restants : {df_filtered['vd'].unique()}")
    print(f"Fichier enregistré : {output_path}")

print("\nFiltrage terminé.")