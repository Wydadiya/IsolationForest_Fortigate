
from pathlib import Path
import pandas as pd
import json

# ============================================================
# CONFIGURATION : modifier les chemins si nécessaire
# ============================================================

TRAIN_FILE = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic1.parquet")
TEST_FILE = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic2.parquet")

OUTPUT_DIR = Path("verification_split_traffic")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_VDOM = "VDOM_WEB"

# Champs possibles pour identifier une session ou un flux.
FLOW_FIELDS = [
    "vd", "srcip", "dstip", "srcport", "dstport",
    "proto", "policyid"
]


# ============================================================
# 1. CHARGEMENT ET NORMALISATION DES NOMS DE COLONNES
# ============================================================

def load_data(path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    df = pd.read_parquet(path)

    # Normaliser les noms : vd, eventtime, srcip, etc.
    df.columns = [
        str(c).strip().lower() for c in df.columns
    ]

    # Éviter toute ambiguïté en cas de colonnes homonymes
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(
            f"Colonnes dupliquées après normalisation dans "
            f"{path.name} : {duplicates}"
        )

    print(f"\nFichier : {path.name}")
    print(f"Dimensions initiales : {df.shape[0]} lignes, "
          f"{df.shape[1]} colonnes")

    return df


# ============================================================
# 2. FILTRAGE DU VDOM WEB
# ============================================================

def filter_web(df, filename):
    # Dans les logs FortiGate, le champ VDOM est généralement
    # nommé "vd". Vérifier le schéma si ce champ est absent.
    vdom_col = next(
        (c for c in ["vd", "vdom", "virtual_domain"]
         if c in df.columns),
        None
    )

    if vdom_col is None:
        raise ValueError(
            f"{filename} : aucune colonne VDOM trouvée. "
            f"Colonnes disponibles : {list(df.columns)}"
        )

    values = df[vdom_col].astype("string").str.strip()

    print(f"\nValeurs VDOM dans {filename} :")
    print(values.value_counts(dropna=False).head(20))

    mask = values.str.casefold().eq(TARGET_VDOM.casefold())
    result = df.loc[mask].copy()

    # Harmoniser le nom pour les comparaisons suivantes
    result["vd"] = values.loc[mask].reset_index(drop=True)

    print(f"Lignes conservées pour {TARGET_VDOM} : "
          f"{len(result):,}")

    return result


# ============================================================
# 3. EXTRACTION DES DATES
# ============================================================

def get_timestamps(df):
    # Priorité à la combinaison date + time lorsqu'elle existe.
    if "date" in df.columns and "time" in df.columns:
        text = (
            df["date"].astype("string").str.strip()
            + " "
            + df["time"].astype("string").str.strip()
        )

        ts = pd.to_datetime(text, errors="coerce", utc=True)

        if ts.notna().any():
            return ts

    # Autre possibilité : colonne eventtime.
    if "eventtime" not in df.columns:
        return pd.Series(
            pd.NaT, index=df.index, dtype="datetime64[ns, UTC]"
        )

    values = df["eventtime"]

    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.dropna()

    if len(valid) == 0:
        return pd.to_datetime(values, errors="coerce", utc=True)

    # Déduire l'unité probable d'un timestamp Unix numérique.
    magnitude = valid.abs().median()

    if magnitude >= 1e17:
        unit = "ns"
    elif magnitude >= 1e14:
        unit = "us"
    elif magnitude >= 1e11:
        unit = "ms"
    else:
        unit = "s"

    return pd.to_datetime(
        numeric, unit=unit, errors="coerce", utc=True
    )


# ============================================================
# 4. PROFIL DE CHAQUE JEU
# ============================================================

def profile_dataset(df, name):
    ts = get_timestamps(df)

    report = {
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "missing_cells_pct": round(
            df.isna().sum().sum()
            / max(df.shape[0] * df.shape[1], 1) * 100,
            2
        ),
        "timestamp_valid_pct": round(
            ts.notna().mean() * 100, 2
        ),
        "start": str(ts.min()) if ts.notna().any() else None,
        "end": str(ts.max()) if ts.notna().any() else None,
    }

    # Profil de l'identifiant d'événement
    if "id" in df.columns:
        ids = df["id"].dropna().astype("string")
        report["id_non_null"] = len(ids)
        report["id_unique"] = ids.nunique()
        report["id_duplicate_excess"] = (
            len(ids) - ids.nunique()
        )
        report["id_missing"] = int(df["id"].isna().sum())
    else:
        report["id_non_null"] = None
        report["id_unique"] = None
        report["id_duplicate_excess"] = None
        report["id_missing"] = None

    # Profil de sessionid
    if "sessionid" in df.columns:
        sessions = df["sessionid"].dropna().astype("string")
        report["sessionid_unique"] = sessions.nunique()
    else:
        report["sessionid_unique"] = None

    return report


# ============================================================
# 5. COMPARAISON DES IDENTIFIANTS
# ============================================================

def compare_values(train, test, column):
    if column not in train.columns or column not in test.columns:
        return {
            "field": column,
            "available_both": False
        }

    a = train[column].dropna().astype("string")
    b = test[column].dropna().astype("string")

    set_a = set(a)
    set_b = set(b)
    common = set_a & set_b

    return {
        "field": column,
        "available_both": True,
        "train_non_null": len(a),
        "test_non_null": len(b),
        "train_unique": len(set_a),
        "test_unique": len(set_b),
        "distinct_values_common": len(common),
        "pct_train_unique_common": round(
            len(common) / max(len(set_a), 1) * 100, 2
        ),
        "pct_test_unique_common": round(
            len(common) / max(len(set_b), 1) * 100, 2
        )
    }


# ============================================================
# 6. COMPARAISON DES SIGNATURES DE FLUX
# ============================================================

def make_signature(df, fields):
    # On compare uniquement les champs présents.
    fields = [c for c in fields if c in df.columns]

    if not fields:
        return None, []

    # Encodage stable des valeurs, y compris les valeurs manquantes.
    normalized = df[fields].copy()

    for col in fields:
        normalized[col] = (
            normalized[col].astype("string").fillna("<MISSING>")
        )

    signatures = pd.MultiIndex.from_frame(normalized)

    return set(signatures), fields


def compare_flow_signatures(train, test):
    train_sig, fields_train = make_signature(train, FLOW_FIELDS)
    test_sig, fields_test = make_signature(test, FLOW_FIELDS)

    common_fields = [
        c for c in FLOW_FIELDS
        if c in train.columns and c in test.columns
    ]

    if not common_fields:
        return {
            "fields": [],
            "error": "Aucun champ commun pour la signature"
        }

    train_sig, _ = make_signature(train, common_fields)
    test_sig, _ = make_signature(test, common_fields)

    common = train_sig & test_sig

    return {
        "fields": common_fields,
        "train_distinct_signatures": len(train_sig),
        "test_distinct_signatures": len(test_sig),
        "common_signatures": len(common),
        "pct_train_signatures_common": round(
            len(common) / max(len(train_sig), 1) * 100, 2
        ),
        "pct_test_signatures_common": round(
            len(common) / max(len(test_sig), 1) * 100, 2
        )
    }


# ============================================================
# 7. COMPARAISON DU SCHÉMA
# ============================================================

def compare_schema(train, test):
    cols_train = set(train.columns)
    cols_test = set(test.columns)

    return {
        "train_columns": sorted(cols_train),
        "test_columns": sorted(cols_test),
        "common_columns": sorted(cols_train & cols_test),
        "only_train": sorted(cols_train - cols_test),
        "only_test": sorted(cols_test - cols_train),
        "common_column_count": len(cols_train & cols_test),
        "train_column_count": len(cols_train),
        "test_column_count": len(cols_test)
    }


# ============================================================
# 8. EXÉCUTION
# ============================================================

def main():
    raw_train = load_data(TRAIN_FILE)
    raw_test = load_data(TEST_FILE)

    train = filter_web(raw_train, TRAIN_FILE.name)
    test = filter_web(raw_test, TEST_FILE.name)

    # Rapport de profil
    profiles = [
        profile_dataset(train, "Traffic1_WEB_TRAIN"),
        profile_dataset(test, "Traffic2_WEB_TEST")
    ]

    pd.DataFrame(profiles).to_csv(
        OUTPUT_DIR / "01_profils_train_test.csv",
        index=False
    )

    # Comparaison des champs
    comparisons = [
        compare_values(train, test, "id"),
        compare_values(train, test, "sessionid")
    ]

    pd.DataFrame(comparisons).to_csv(
        OUTPUT_DIR / "02_chevauchement_identifiants.csv",
        index=False
    )

    # Comparaison des signatures de flux
    flow_report = compare_flow_signatures(train, test)

    with open(
        OUTPUT_DIR / "03_signatures_flux.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(flow_report, f, indent=2, ensure_ascii=False)

    # Comparaison du schéma
    schema_report = compare_schema(train, test)

    with open(
        OUTPUT_DIR / "04_comparaison_schemas.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(schema_report, f, indent=2, ensure_ascii=False)

    # Détail des dates après filtrage WEB
    dates = {
        "train_start": str(get_timestamps(train).min()),
        "train_end": str(get_timestamps(train).max()),
        "test_start": str(get_timestamps(test).min()),
        "test_end": str(get_timestamps(test).max())
    }

    with open(
        OUTPUT_DIR / "05_periodes.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(dates, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("RÉSULTATS PRINCIPAUX")
    print("=" * 60)
    print("Train :", len(train), "lignes")
    print("Test  :", len(test), "lignes")
    print("\nPériodes :")
    print(json.dumps(dates, indent=2, ensure_ascii=False))
    print("\nIdentifiants :")
    print(pd.DataFrame(comparisons).to_string(index=False))
    print("\nSignatures de flux :")
    print(json.dumps(flow_report, indent=2, ensure_ascii=False))
    print("\nSchéma :")
    print("Colonnes communes :", schema_report["common_column_count"])
    print("Uniquement Train :", schema_report["only_train"])
    print("Uniquement Test :", schema_report["only_test"])
    print("\nRapports sauvegardés dans :", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
