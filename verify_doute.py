
from pathlib import Path
import pandas as pd
import json

# ==========================================================
# CONFIGURATION
# ==========================================================

TRAIN_FILE = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic1.parquet")
TEST_FILE = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic2.parquet")

OUTPUT_DIR = Path("verification_doutes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VDOM_CIBLE = "VDOM_WEB"

# Colonnes dont la signification mérite une vérification.
COLONNES_TEST_SEULEMENT = [
    "attack", "countips", "pdstport", "psrcport"
]

COLONNES_TRAIN_SEULEMENT = [
    "appact", "dsthwversion", "sslaction"
]

# Champs de temps candidats
CHAMPS_TEMPS = ["date", "time", "itime", "eventtime"]

# ==========================================================
# 1. CHARGEMENT
# ==========================================================

def charger(path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    df = pd.read_parquet(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    if df.columns.duplicated().any():
        raise ValueError(f"Colonnes dupliquées dans {path.name}")

    print(f"{path.name} : {len(df):,} lignes, {len(df.columns)} colonnes")
    return df


def filtrer_vdom(df):
    colonne = next(
        (c for c in ["vd", "vdom", "virtual_domain"] if c in df.columns),
        None
    )

    if colonne is None:
        raise ValueError("Colonne VDOM introuvable.")

    masque = (
        df[colonne].astype("string").str.strip().str.casefold()
        == VDOM_CIBLE.casefold()
    )

    return df.loc[masque].copy()


# ==========================================================
# 2. TEMPS : NE PAS CONFONDRE UTC ET HEURE LOCALE
# ==========================================================

def analyser_temps(df):
    resultat = {}

    # date + time est prioritaire si les deux sont présents
    if "date" in df.columns and "time" in df.columns:
        texte = (
            df["date"].astype("string").str.strip()
            + " "
            + df["time"].astype("string").str.strip()
        )

        ts = pd.to_datetime(texte, errors="coerce", utc=True)
        resultat["methode"] = "date + time"
    elif "itime" in df.columns:
        valeurs = pd.to_numeric(df["itime"], errors="coerce")
        valides = valeurs.dropna()

        if len(valides) == 0:
            ts = pd.to_datetime(df["itime"], errors="coerce", utc=True)
            resultat["methode"] = "itime interprété comme date"
        else:
            mediane = valides.abs().median()
            unite = (
                "ns" if mediane >= 1e17 else
                "us" if mediane >= 1e14 else
                "ms" if mediane >= 1e11 else "s"
            )
            ts = pd.to_datetime(
                valeurs, unit=unite, errors="coerce", utc=True
            )
            resultat["methode"] = f"itime numérique ({unite})"
    elif "eventtime" in df.columns:
        valeurs = pd.to_numeric(df["eventtime"], errors="coerce")
        valides = valeurs.dropna()

        if len(valides) == 0:
            ts = pd.to_datetime(df["eventtime"], errors="coerce", utc=True)
            resultat["methode"] = "eventtime interprété comme date"
        else:
            mediane = valides.abs().median()
            unite = (
                "ns" if mediane >= 1e17 else
                "us" if mediane >= 1e14 else
                "ms" if mediane >= 1e11 else "s"
            )
            ts = pd.to_datetime(
                valeurs, unit=unite, errors="coerce", utc=True
            )
            resultat["methode"] = f"eventtime numérique ({unite})"
    else:
        return {
            "erreur": "Aucun champ temporel exploitable trouvé."
        }

    ts = pd.Series(ts, index=df.index)
    resultat.update({
        "validite_pct": round(ts.notna().mean() * 100, 2),
        "debut_utc": str(ts.min()),
        "fin_utc": str(ts.max()),
        "duree_secondes": (
            float((ts.max() - ts.min()).total_seconds())
            if ts.notna().any() else None
        ),
        "jours_distincts": int(ts.dt.date.nunique()),
        "heures_distinctes": int(ts.dt.floor("h").nunique()),
    })

    # Répartition par minute pour détecter les fenêtres très concentrées
    repartition = (
        ts.dropna()
        .dt.floor("min")
        .value_counts()
        .sort_index()
        .rename_axis("minute_utc")
        .reset_index(name="nombre_lignes")
    )

    return resultat, repartition


# ==========================================================
# 3. COMPARAISON DES COLONNES ET DE LEURS VALEURS
# ==========================================================

def analyser_colonnes(train, test):
    colonnes_train = set(train.columns)
    colonnes_test = set(test.columns)

    communes = sorted(colonnes_train & colonnes_test)
    uniquement_train = sorted(colonnes_train - colonnes_test)
    uniquement_test = sorted(colonnes_test - colonnes_train)

    rapport = {
        "colonnes_communes": len(communes),
        "train_seulement": uniquement_train,
        "test_seulement": uniquement_test,
        "communes": communes,
    }

    lignes = []

    a_examiner = (
        COLONNES_TEST_SEULEMENT
        + COLONNES_TRAIN_SEULEMENT
        + ["devid", "devname", "devtype", "vd", "type",
           "subtype", "logid", "logver", "tz", "policyid"]
    )

    for col in a_examiner:
        dans_train = col in train.columns
        dans_test = col in test.columns

        ligne = {
            "colonne": col,
            "presente_train": dans_train,
            "presente_test": dans_test,
        }

        for nom, df, presente in [
            ("train", train, dans_train),
            ("test", test, dans_test),
        ]:
            if presente:
                serie = df[col]
                ligne[f"{nom}_non_null_pct"] = round(
                    serie.notna().mean() * 100, 2
                )
                ligne[f"{nom}_nunique"] = int(serie.nunique(dropna=True))
                ligne[f"{nom}_exemples"] = json.dumps(
                    serie.dropna().astype(str).unique()[:8].tolist(),
                    ensure_ascii=False
                )
            else:
                ligne[f"{nom}_non_null_pct"] = None
                ligne[f"{nom}_nunique"] = None
                ligne[f"{nom}_exemples"] = None

        lignes.append(ligne)

    return rapport, pd.DataFrame(lignes)


# ==========================================================
# 4. COHÉRENCE DU PÉRIMÈTRE ET PROVENANCE OBSERVABLE
# ==========================================================

def analyser_provenance(train, test):
    champs = [
        "devid", "devname", "devtype", "vd", "type",
        "subtype", "logid", "logver", "tz", "policyid",
        "policyname", "poluuid"
    ]

    lignes = []

    for champ in champs:
        if champ not in train.columns or champ not in test.columns:
            lignes.append({
                "champ": champ,
                "disponible_deux_cotes": False
            })
            continue

        a = set(train[champ].dropna().astype(str).unique())
        b = set(test[champ].dropna().astype(str).unique())

        lignes.append({
            "champ": champ,
            "disponible_deux_cotes": True,
            "valeurs_train": json.dumps(sorted(a)[:100]),
            "valeurs_test": json.dumps(sorted(b)[:100]),
            "valeurs_communes": json.dumps(sorted(a & b)[:100]),
            "valeurs_uniquement_train": json.dumps(sorted(a - b)[:100]),
            "valeurs_uniquement_test": json.dumps(sorted(b - a)[:100]),
        })

    return pd.DataFrame(lignes)


# ==========================================================
# 5. VALEURS MANQUANTES PAR COLONNE
# ==========================================================

def analyser_manquants(train, test):
    lignes = []

    for nom, df in [("train", train), ("test", test)]:
        for col in df.columns:
            lignes.append({
                "dataset": nom,
                "colonne": col,
                "missing_pct": round(df[col].isna().mean() * 100, 2),
                "non_null": int(df[col].notna().sum()),
                "nunique": int(df[col].nunique(dropna=True)),
            })

    return pd.DataFrame(lignes)


# ==========================================================
# 6. EXÉCUTION
# ==========================================================

def main():
    train_brut = charger(TRAIN_FILE)
    test_brut = charger(TEST_FILE)

    train = filtrer_vdom(train_brut)
    test = filtrer_vdom(test_brut)

    print("\nVolumes après filtre WEB :")
    print("Train :", len(train))
    print("Test  :", len(test))

    # Temps
    temps_train, repartition_train = analyser_temps(train)
    temps_test, repartition_test = analyser_temps(test)

    with open(OUTPUT_DIR / "01_temps.json", "w", encoding="utf-8") as f:
        json.dump({
            "train": temps_train,
            "test": temps_test,
        }, f, indent=2, ensure_ascii=False)

    repartition_train.to_csv(
        OUTPUT_DIR / "02_train_par_minute.csv", index=False
    )
    repartition_test.to_csv(
        OUTPUT_DIR / "03_test_par_minute.csv", index=False
    )

    # Colonnes
    schema, valeurs = analyser_colonnes(train, test)

    with open(OUTPUT_DIR / "04_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    valeurs.to_csv(
        OUTPUT_DIR / "05_valeurs_champs.csv", index=False
    )

    # Provenance observable
    provenance = analyser_provenance(train, test)
    provenance.to_csv(
        OUTPUT_DIR / "06_provenance_observable.csv", index=False
    )

    # Valeurs manquantes
    manquants = analyser_manquants(train, test)
    manquants.to_csv(
        OUTPUT_DIR / "07_valeurs_manquantes.csv", index=False
    )

    # Vérification d'une éventuelle limite d'export
    limites = {
        "train_exactement_100000_lignes": len(train_brut) == 100000,
        "test_exactement_100000_lignes": len(test_brut) == 100000,
        "train_lignes_brutes": len(train_brut),
        "test_lignes_brutes": len(test_brut),
        "attention": (
            "Un fichier de 100000 lignes ne prouve pas une troncature. "
            "Il faut confirmer la limite dans les paramètres d'export "
            "ou comparer avec la source originale."
        )
    }

    with open(OUTPUT_DIR / "08_limite_export.json", "w",
              encoding="utf-8") as f:
        json.dump(limites, f, indent=2, ensure_ascii=False)

    print("\n--- PÉRIODES ---")
    print(json.dumps({
        "train": temps_train,
        "test": temps_test
    }, indent=2, ensure_ascii=False))

    print("\n--- SCHÉMA ---")
    print("Colonnes communes :", schema["colonnes_communes"])
    print("Train seulement :", schema["train_seulement"])
    print("Test seulement :", schema["test_seulement"])

    print("\n--- FICHIERS GÉNÉRÉS ---")
    for p in sorted(OUTPUT_DIR.iterdir()):
        print(p.name)

    print("\nDossier :", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
