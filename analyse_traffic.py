# ============================================================
# ANALYSE COMPLÈTE DES 6 DATASETS TRAFFIC FORTIGATE
# ============================================================
#
# Objectif :
#   Déterminer comment utiliser :
#       Traffic
#       Traffic1
#       Traffic2
#       Traffic3
#       Traffic4
#       Traffic5
#
# AVANT :
#   - concaténation
#   - feature engineering
#   - fenêtres temporelles
#   - Isolation Forest
#
# Le script produit :
#   1. file_summary.csv
#   2. schema_comparison.csv
#   3. column_profile_all.csv
#   4. temporal_overlap.csv
#   5. key_overlap.csv
#   6. duplicate_analysis.csv
#   7. distribution_summary.csv
#   8. quality_summary.csv
#   9. traffic_analysis_report.md
#  10. traffic_analysis_report.xlsx
#
# ============================================================

from pathlib import Path
from itertools import combinations
import warnings
import json

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
# MODIFIE UNIQUEMENT CETTE PARTIE
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

TRAFFIC_FILES = {
    "Traffic": Path(r"D:\A_ENSIAS\Stage\Stage d'été\Traffic_data\Traffic_Logs.parquet"),
    "Traffic1": Path(r"D:\A_ENSIAS\Stage\Stage d'été\Traffic_data\Logs_Traffic1.parquet"),
    "Traffic2": Path(r"D:\A_ENSIAS\Stage\Stage d'été\Traffic_data\Logs_Traffic2.parquet"),
    "Traffic3": Path(r"D:\A_ENSIAS\Stage\Stage d'été\Traffic_data\Logs_Traffic3.parquet"),
    "Traffic4": Path(r"D:\A_ENSIAS\Stage\Stage d'été\Traffic_data\Logs_Traffic4.parquet"),
    "Traffic5": Path(r"D:\A_ENSIAS\Stage\Stage d'été\Traffic_data\Logs_Traffic5.parquet"),
}

OUTPUT_DIR = Path("./traffic_analysis_output")

# Nombre de valeurs affichées pour les distributions
TOP_N = 20

# Seuil pour considérer une colonne comme très rare
RARE_THRESHOLD = 0.001  # 0.1%

# Tolérance pour considérer deux timestamps comme proches
TIME_MATCH_TOLERANCE_SECONDS = 1.0


# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

def safe_str(x):
    """Convertit proprement une valeur en chaîne."""
    if pd.isna(x):
        return ""
    return str(x)


def format_bytes(n):
    """Format lisible des tailles."""
    if n is None or pd.isna(n):
        return "N/A"

    n = float(n)

    units = ["B", "KB", "MB", "GB", "TB"]

    for unit in units:
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024

    return f"{n:.2f} PB"


def safe_div(a, b):
    if b == 0:
        return np.nan
    return a / b


def normalize_columns(df):
    """
    Normalisation légère des noms de colonnes.
    On ne renomme pas agressivement les colonnes FortiGate.
    """
    df = df.copy()

    df.columns = [
        str(c).strip()
        for c in df.columns
    ]

    return df


def detect_datetime_column(df):
    """
    Cherche la meilleure colonne temporelle.
    Priorité :
        eventtime
        itime
        date + time
    """

    if "eventtime" in df.columns:
        return "eventtime"

    if "itime" in df.columns:
        return "itime"

    if "date" in df.columns and "time" in df.columns:
        return "date_time"

    return None


def build_datetime(df):
    """
    Construit une série datetime exploitable.
    """

    # eventtime
    if "eventtime" in df.columns:

        dt = pd.to_datetime(
            df["eventtime"],
            errors="coerce",
            utc=True
        )

        if dt.notna().sum() > 0:
            return dt

    # itime
    if "itime" in df.columns:

        dt = pd.to_datetime(
            df["itime"],
            errors="coerce",
            utc=True
        )

        if dt.notna().sum() > 0:
            return dt

    # date + time
    if "date" in df.columns and "time" in df.columns:

        combined = (
            df["date"].astype(str).str.strip()
            + " "
            + df["time"].astype(str).str.strip()
        )

        dt = pd.to_datetime(
            combined,
            errors="coerce",
            utc=True
        )

        if dt.notna().sum() > 0:
            return dt

    return pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns, UTC]"
    )


def get_memory_mb(df):
    return df.memory_usage(deep=True).sum() / (1024 ** 2)


def is_numeric_series(s):
    return pd.api.types.is_numeric_dtype(s)


def calculate_entropy(s):
    """
    Entropie de Shannon approximative pour une variable catégorielle.
    """
    try:
        vc = s.dropna().value_counts(normalize=True)

        if len(vc) == 0:
            return np.nan

        return float(-(vc * np.log2(vc)).sum())

    except Exception:
        return np.nan


# ============================================================
# 3. CHARGEMENT DES FICHIERS
# ============================================================

def load_files():

    datasets = {}

    print("\n" + "=" * 80)
    print("CHARGEMENT DES DATASETS TRAFFIC")
    print("=" * 80)

    for name, path in TRAFFIC_FILES.items():

        print(f"\n[{name}]")
        print(f"Path : {path}")

        if not path.exists():

            print("❌ FICHIER INTROUVABLE")

            continue

        try:

            df = pd.read_parquet(path)

            df = normalize_columns(df)

            datasets[name] = df

            print(
                f"✓ chargé : "
                f"{len(df):,} lignes × {len(df.columns):,} colonnes"
            )

        except Exception as e:

            print(f"❌ ERREUR : {e}")

    return datasets


# ============================================================
# 4. RÉSUMÉ GLOBAL DES FICHIERS
# ============================================================

def profile_file(name, df):

    dt = build_datetime(df)

    valid_dt = dt.dropna()

    summary = {
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
        "memory_mb": round(get_memory_mb(df), 3),

        "exact_duplicates": int(
            df.duplicated().sum()
        ),

        "datetime_valid": int(
            valid_dt.notna().sum()
        ),

        "datetime_missing": int(
            dt.isna().sum()
        ),

        "start_time": (
            valid_dt.min()
            if len(valid_dt) > 0
            else pd.NaT
        ),

        "end_time": (
            valid_dt.max()
            if len(valid_dt) > 0
            else pd.NaT
        ),
    }

    if len(valid_dt) > 0:

        duration = (
            valid_dt.max() - valid_dt.min()
        )

        summary["duration_seconds"] = duration.total_seconds()
        summary["duration_minutes"] = duration.total_seconds() / 60
        summary["duration_hours"] = duration.total_seconds() / 3600
        summary["duration_days"] = duration.total_seconds() / 86400

        if duration.total_seconds() > 0:

            summary["rows_per_second"] = (
                len(valid_dt)
                / duration.total_seconds()
            )

            summary["rows_per_minute"] = (
                len(valid_dt)
                / (duration.total_seconds() / 60)
            )

            summary["rows_per_hour"] = (
                len(valid_dt)
                / (duration.total_seconds() / 3600)
            )

        else:

            summary["rows_per_second"] = np.nan
            summary["rows_per_minute"] = np.nan
            summary["rows_per_hour"] = np.nan

    else:

        summary["duration_seconds"] = np.nan
        summary["duration_minutes"] = np.nan
        summary["duration_hours"] = np.nan
        summary["duration_days"] = np.nan
        summary["rows_per_second"] = np.nan
        summary["rows_per_minute"] = np.nan
        summary["rows_per_hour"] = np.nan

    return summary


def create_file_summary(datasets):

    rows = []

    for name, df in datasets.items():

        rows.append(
            profile_file(name, df)
        )

    result = pd.DataFrame(rows)

    return result


# ============================================================
# 5. SCHÉMA DES COLONNES
# ============================================================

def create_schema_comparison(datasets):

    all_columns = sorted(
        set(
            col
            for df in datasets.values()
            for col in df.columns
        )
    )

    rows = []

    for col in all_columns:

        row = {
            "column": col,
            "num_datasets": 0
        }

        for name, df in datasets.items():

            exists = col in df.columns

            row[name] = exists

            if exists:
                row["num_datasets"] += 1

        row["coverage_pct"] = (
            100 * row["num_datasets"]
            / len(datasets)
        )

        rows.append(row)

    result = pd.DataFrame(rows)

    return result.sort_values(
        ["num_datasets", "column"],
        ascending=[False, True]
    )


# ============================================================
# 6. PROFIL COLONNE
# ============================================================

def profile_column(name, df, col):

    s = df[col]

    n = len(s)

    null_count = int(s.isna().sum())

    empty_count = int(
        (
            s.astype(str)
            .str.strip()
            .isin(["", "nan", "None", "null", "NULL", "N/A", "NA"])
        ).sum()
    )

    n_unique = int(s.nunique(dropna=True))

    unique_ratio = (
        n_unique / n
        if n > 0
        else np.nan
    )

    result = {
        "dataset": name,
        "column": col,
        "dtype": str(s.dtype),

        "rows": n,

        "null_count": null_count,
        "null_pct": 100 * safe_div(null_count, n),

        "empty_or_missing_like_count": empty_count,

        "n_unique": n_unique,
        "unique_ratio": unique_ratio,

        "constant": n_unique <= 1,

        "top_value": np.nan,
        "top_value_count": np.nan,
        "top_value_pct": np.nan,

        "entropy": np.nan,

        "min": np.nan,
        "max": np.nan,
        "mean": np.nan,
        "median": np.nan,
        "std": np.nan,

        "q01": np.nan,
        "q25": np.nan,
        "q75": np.nan,
        "q99": np.nan,

        "skewness": np.nan,
        "negative_count": np.nan,
        "zero_count": np.nan,

        "memory_mb": s.memory_usage(deep=True) / (1024 ** 2)
    }

    # --------------------------------------------------------
    # TOP VALUES
    # --------------------------------------------------------

    try:

        vc = s.value_counts(
            dropna=True
        )

        if len(vc) > 0:

            result["top_value"] = safe_str(vc.index[0])
            result["top_value_count"] = int(vc.iloc[0])

            result["top_value_pct"] = (
                100 * vc.iloc[0] / n
            )

            result["entropy"] = calculate_entropy(s)

    except Exception:
        pass

    # --------------------------------------------------------
    # NUMERIQUE
    # --------------------------------------------------------

    if is_numeric_series(s):

        numeric = pd.to_numeric(
            s,
            errors="coerce"
        )

        try:

            result["min"] = numeric.min()
            result["max"] = numeric.max()
            result["mean"] = numeric.mean()
            result["median"] = numeric.median()
            result["std"] = numeric.std()

            result["q01"] = numeric.quantile(0.01)
            result["q25"] = numeric.quantile(0.25)
            result["q75"] = numeric.quantile(0.75)
            result["q99"] = numeric.quantile(0.99)

            result["skewness"] = numeric.skew()

            result["negative_count"] = int(
                (numeric < 0).sum()
            )

            result["zero_count"] = int(
                (numeric == 0).sum()
            )

        except Exception:
            pass

    return result


def create_column_profile(datasets):

    rows = []

    for name, df in datasets.items():

        for col in df.columns:

            rows.append(
                profile_column(
                    name,
                    df,
                    col
                )
            )

    return pd.DataFrame(rows)


# ============================================================
# 7. ANALYSE DES CLÉS / DOUBLONS
# ============================================================

KEYS_TO_TEST = [
    ["sessionid"],
    ["eventtime"],
    ["sessionid", "eventtime"],
    ["srcip", "dstip", "eventtime"],
    ["srcip", "dstip", "srcport", "dstport", "eventtime"],
]


def duplicate_key_analysis(name, df):

    rows = []

    for keys in KEYS_TO_TEST:

        if not all(
            key in df.columns
            for key in keys
        ):
            continue

        subset = df[keys]

        duplicated = subset.duplicated(
            keep=False
        )

        duplicate_rows = int(
            duplicated.sum()
        )

        unique_keys = int(
            subset.drop_duplicates().shape[0]
        )

        rows.append({
            "dataset": name,
            "key": "+".join(keys),
            "rows": len(df),
            "unique_keys": unique_keys,
            "duplicate_rows": duplicate_rows,
            "duplicate_pct": (
                100 * duplicate_rows / len(df)
                if len(df) > 0
                else np.nan
            )
        })

    return rows


def create_duplicate_analysis(datasets):

    rows = []

    for name, df in datasets.items():

        rows.extend(
            duplicate_key_analysis(
                name,
                df
            )
        )

    return pd.DataFrame(rows)


# ============================================================
# 8. DISTRIBUTIONS IMPORTANTES
# ============================================================

IMPORTANT_CATEGORICAL_COLUMNS = [
    "type",
    "subtype",
    "action",
    "proto",
    "service",
    "app",
    "appcat",
    "policyid",
    "policyname",
    "srcintf",
    "dstintf",
    "srcintfrole",
    "dstintfrole",
    "srccountry",
    "dstcountry",
    "level",
]


def create_distribution_summary(datasets):

    rows = []

    for name, df in datasets.items():

        for col in IMPORTANT_CATEGORICAL_COLUMNS:

            if col not in df.columns:
                continue

            vc = (
                df[col]
                .value_counts(dropna=False)
                .head(TOP_N)
            )

            for value, count in vc.items():

                rows.append({
                    "dataset": name,
                    "column": col,
                    "value": safe_str(value),
                    "count": int(count),
                    "pct": (
                        100 * count / len(df)
                        if len(df) > 0
                        else np.nan
                    )
                })

    return pd.DataFrame(rows)


# ============================================================
# 9. CONTRÔLES DE QUALITÉ
# ============================================================

def quality_checks(name, df):

    rows = []

    # --------------------------------------------------------
    # PORTS
    # --------------------------------------------------------

    for col in ["srcport", "dstport"]:

        if col not in df.columns:
            continue

        numeric = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        invalid = (
            (numeric < 0)
            | (numeric > 65535)
        ).sum()

        rows.append({
            "dataset": name,
            "column": col,
            "check": "port_range",
            "invalid_count": int(invalid),
            "description": "Port outside 0-65535"
        })

    # --------------------------------------------------------
    # BYTES
    # --------------------------------------------------------

    for col in [
        "rcvdbyte",
        "sentbyte",
        "rcvddelta",
        "sentdelta"
    ]:

        if col not in df.columns:
            continue

        numeric = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        invalid = (
            numeric < 0
        ).sum()

        rows.append({
            "dataset": name,
            "column": col,
            "check": "negative_bytes",
            "invalid_count": int(invalid),
            "description": "Negative byte value"
        })

    # --------------------------------------------------------
    # PACKETS
    # --------------------------------------------------------

    for col in [
        "rcvdpkt",
        "sentpkt",
        "rcvdpktdelta",
        "sentpktdelta"
    ]:

        if col not in df.columns:
            continue

        numeric = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        invalid = (
            numeric < 0
        ).sum()

        rows.append({
            "dataset": name,
            "column": col,
            "check": "negative_packets",
            "invalid_count": int(invalid),
            "description": "Negative packet value"
        })

    # --------------------------------------------------------
    # DURATION
    # --------------------------------------------------------

    if "duration" in df.columns:

        numeric = pd.to_numeric(
            df["duration"],
            errors="coerce"
        )

        invalid = (
            numeric < 0
        ).sum()

        rows.append({
            "dataset": name,
            "column": "duration",
            "check": "negative_duration",
            "invalid_count": int(invalid),
            "description": "Negative duration"
        })

    # --------------------------------------------------------
    # TIMESTAMP FUTUR
    # --------------------------------------------------------

    dt = build_datetime(df)

    if dt.notna().sum() > 0:

        now = pd.Timestamp.now(
            tz="UTC"
        )

        future = (
            dt > now
        ).sum()

        rows.append({
            "dataset": name,
            "column": "eventtime",
            "check": "future_timestamp",
            "invalid_count": int(future),
            "description": "Timestamp in the future"
        })

    return rows


def create_quality_summary(datasets):

    rows = []

    for name, df in datasets.items():

        rows.extend(
            quality_checks(
                name,
                df
            )
        )

    return pd.DataFrame(rows)


# ============================================================
# 10. INTERSECTION DE VALEURS ENTRE DEUX DATASETS
# ============================================================

KEY_COLUMNS = [
    "srcip",
    "dstip",
    "srcport",
    "dstport",
    "sessionid",
    "policyid",
    "eventtime",
    "proto",
]


def compare_key_overlap(
    name1,
    df1,
    name2,
    df2
):

    rows = []

    for col in KEY_COLUMNS:

        if col not in df1.columns:
            continue

        if col not in df2.columns:
            continue

        s1 = set(
            df1[col]
            .dropna()
            .astype(str)
            .unique()
        )

        s2 = set(
            df2[col]
            .dropna()
            .astype(str)
            .unique()
        )

        shared = s1.intersection(s2)

        rows.append({
            "dataset_1": name1,
            "dataset_2": name2,
            "column": col,

            "unique_1": len(s1),
            "unique_2": len(s2),

            "shared_values": len(shared),

            "shared_pct_of_1": (
                100 * len(shared) / len(s1)
                if len(s1) > 0
                else np.nan
            ),

            "shared_pct_of_2": (
                100 * len(shared) / len(s2)
                if len(s2) > 0
                else np.nan
            )
        })

    return rows


def create_key_overlap(datasets):

    rows = []

    names = list(datasets.keys())

    for name1, name2 in combinations(
        names,
        2
    ):

        rows.extend(
            compare_key_overlap(
                name1,
                datasets[name1],
                name2,
                datasets[name2]
            )
        )

    return pd.DataFrame(rows)


# ============================================================
# 11. CHEVAUCHEMENT TEMPOREL
# ============================================================

def temporal_overlap_pair(
    name1,
    df1,
    name2,
    df2
):

    dt1 = build_datetime(df1).dropna()
    dt2 = build_datetime(df2).dropna()

    if len(dt1) == 0 or len(dt2) == 0:

        return {
            "dataset_1": name1,
            "dataset_2": name2,
            "start_1": pd.NaT,
            "end_1": pd.NaT,
            "start_2": pd.NaT,
            "end_2": pd.NaT,
            "temporal_overlap": False,
            "overlap_seconds": 0,
            "overlap_minutes": 0,
            "overlap_hours": 0
        }

    start1 = dt1.min()
    end1 = dt1.max()

    start2 = dt2.min()
    end2 = dt2.max()

    overlap_start = max(
        start1,
        start2
    )

    overlap_end = min(
        end1,
        end2
    )

    overlap = (
        overlap_end >= overlap_start
    )

    if overlap:

        overlap_seconds = (
            overlap_end - overlap_start
        ).total_seconds()

    else:

        overlap_seconds = 0

    return {
        "dataset_1": name1,
        "dataset_2": name2,

        "start_1": start1,
        "end_1": end1,

        "start_2": start2,
        "end_2": end2,

        "temporal_overlap": overlap,

        "overlap_seconds": overlap_seconds,
        "overlap_minutes": overlap_seconds / 60,
        "overlap_hours": overlap_seconds / 3600
    }


def create_temporal_overlap(datasets):

    rows = []

    names = list(datasets.keys())

    for name1, name2 in combinations(
        names,
        2
    ):

        rows.append(
            temporal_overlap_pair(
                name1,
                datasets[name1],
                name2,
                datasets[name2]
            )
        )

    return pd.DataFrame(rows)


# ============================================================
# 12. ANALYSE SPÉCIALE DES COLONNES TRAFFIC
# ============================================================

def traffic_feature_availability(datasets):

    important = [
        "srcip",
        "dstip",
        "srcport",
        "dstport",
        "proto",
        "service",
        "action",
        "app",
        "appcat",
        "duration",
        "rcvdbyte",
        "sentbyte",
        "rcvdpkt",
        "sentpkt",
        "sessionid",
        "policyid",
        "eventtime",
        "srcintf",
        "dstintf",
        "srccountry",
        "dstcountry",
        "threatcnts",
        "threatlvls",
        "threats",
        "threattyps",
        "crscore",
        "crlevel",
        "craction",
        "utmaction",
        "appact",
        "sslaction"
    ]

    rows = []

    for col in important:

        row = {
            "column": col
        }

        for name, df in datasets.items():

            row[name] = (
                "YES"
                if col in df.columns
                else "NO"
            )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 13. ANALYSE DES DELTA
# ============================================================

DELTA_COLUMNS = [
    "durationdelta",
    "rcvddelta",
    "rcvdpktdelta",
    "sentdelta",
    "sentpktdelta"
]


def delta_analysis(datasets):

    rows = []

    for name, df in datasets.items():

        for col in DELTA_COLUMNS:

            if col not in df.columns:
                continue

            s = pd.to_numeric(
                df[col],
                errors="coerce"
            )

            valid = s.dropna()

            rows.append({
                "dataset": name,
                "column": col,

                "rows": len(df),

                "non_null": len(valid),

                "fill_pct": (
                    100 * len(valid) / len(df)
                    if len(df) > 0
                    else np.nan
                ),

                "mean": (
                    valid.mean()
                    if len(valid)
                    else np.nan
                ),

                "median": (
                    valid.median()
                    if len(valid)
                    else np.nan
                ),

                "max": (
                    valid.max()
                    if len(valid)
                    else np.nan
                )
            })

    return pd.DataFrame(rows)


# ============================================================
# 14. DÉTECTION DE SCHÉMAS COMPATIBLES
# ============================================================

def calculate_schema_similarity(
    df1,
    df2
):

    cols1 = set(df1.columns)
    cols2 = set(df2.columns)

    intersection = cols1.intersection(cols2)
    union = cols1.union(cols2)

    jaccard = (
        len(intersection) / len(union)
        if len(union) > 0
        else np.nan
    )

    return {
        "columns_1": len(cols1),
        "columns_2": len(cols2),
        "common_columns": len(intersection),
        "union_columns": len(union),
        "jaccard_similarity": jaccard
    }


def create_schema_pairwise(datasets):

    rows = []

    names = list(datasets.keys())

    for name1, name2 in combinations(
        names,
        2
    ):

        result = calculate_schema_similarity(
            datasets[name1],
            datasets[name2]
        )

        rows.append({
            "dataset_1": name1,
            "dataset_2": name2,
            **result
        })

    return pd.DataFrame(rows)


# ============================================================
# 15. ANALYSE DES DOUBLONS ENTRE FICHIERS
# ============================================================

def exact_row_overlap(
    name1,
    df1,
    name2,
    df2
):

    common_cols = sorted(
        set(df1.columns)
        .intersection(df2.columns)
    )

    if len(common_cols) == 0:

        return {
            "dataset_1": name1,
            "dataset_2": name2,
            "common_columns": 0,
            "shared_rows_estimate": np.nan,
            "method": "no_common_columns"
        }

    # On utilise seulement un sous-ensemble de colonnes
    # relativement stable pour éviter une comparaison
    # énorme sur toutes les colonnes.

    preferred = [
        "eventtime",
        "sessionid",
        "srcip",
        "dstip",
        "srcport",
        "dstport",
        "proto"
    ]

    compare_cols = [
        c for c in preferred
        if c in common_cols
    ]

    if len(compare_cols) < 2:

        compare_cols = common_cols[:min(
            10,
            len(common_cols)
        )]

    left = (
        df1[compare_cols]
        .drop_duplicates()
        .copy()
    )

    right = (
        df2[compare_cols]
        .drop_duplicates()
        .copy()
    )

    try:

        merged = left.merge(
            right,
            on=compare_cols,
            how="inner"
        )

        shared = len(merged)

    except Exception:

        shared = np.nan

    return {
        "dataset_1": name1,
        "dataset_2": name2,
        "common_columns": len(common_cols),
        "comparison_columns": ",".join(compare_cols),
        "shared_rows_estimate": shared,
        "method": "key_intersection"
    }


def create_row_overlap(datasets):

    rows = []

    names = list(datasets.keys())

    for name1, name2 in combinations(
        names,
        2
    ):

        rows.append(
            exact_row_overlap(
                name1,
                datasets[name1],
                name2,
                datasets[name2]
            )
        )

    return pd.DataFrame(rows)


# ============================================================
# 16. RECOMMANDATION AUTOMATIQUE
# ============================================================

def generate_recommendation(
    file_summary,
    temporal_overlap,
    schema_pairwise,
    duplicate_analysis
):

    recommendations = []

    # --------------------------------------------------------
    # Durée
    # --------------------------------------------------------

    if len(file_summary) > 0:

        duration_order = (
            file_summary
            .sort_values(
                "duration_hours",
                ascending=False
            )
        )

        longest = duration_order.iloc[0]

        recommendations.append(
            f"Le fichier avec la plus longue couverture temporelle "
            f"est {longest['dataset']} "
            f"({longest['duration_hours']:.3f} h)."
        )

    # --------------------------------------------------------
    # Chevauchements
    # --------------------------------------------------------

    if len(temporal_overlap) > 0:

        overlap_count = int(
            temporal_overlap[
                "temporal_overlap"
            ].sum()
        )

        total_pairs = len(
            temporal_overlap
        )

        recommendations.append(
            f"{overlap_count}/{total_pairs} "
            f"paires présentent un chevauchement temporel."
        )

    # --------------------------------------------------------
    # Schémas
    # --------------------------------------------------------

    if len(schema_pairwise) > 0:

        best_schema = (
            schema_pairwise
            .sort_values(
                "jaccard_similarity",
                ascending=False
            )
            .iloc[0]
        )

        recommendations.append(
            f"La paire ayant la plus forte similarité "
            f"de schéma est "
            f"{best_schema['dataset_1']} / "
            f"{best_schema['dataset_2']} "
            f"(Jaccard = "
            f"{best_schema['jaccard_similarity']:.3f})."
        )

    recommendations.append(
        "Ne pas concaténer automatiquement les six fichiers."
    )

    recommendations.append(
        "Les chevauchements temporels doivent être analysés "
        "avant de considérer les lignes comme indépendantes."
    )

    recommendations.append(
        "Les champs de détection native FortiGate "
        "doivent rester hors des features d'Isolation Forest "
        "et être réservés à l'évaluation/comparaison."
    )

    recommendations.append(
        "Traffic doit rester le dataset principal ; "
        "IPS doit être considéré comme une référence "
        "de détection native et non comme une vérité terrain absolue."
    )

    return recommendations


# ============================================================
# 17. RAPPORT MARKDOWN
# ============================================================

def generate_markdown_report(
    output_path,
    file_summary,
    schema_comparison,
    temporal_overlap,
    key_overlap,
    duplicate_analysis,
    schema_pairwise,
    row_overlap,
    recommendations
):

    lines = []

    lines.append(
        "# Analyse des six datasets Traffic FortiGate\n"
    )

    lines.append(
        "## Objectif\n\n"
        "Déterminer comment utiliser les fichiers "
        "`Traffic`, `Traffic1`, `Traffic2`, `Traffic3`, "
        "`Traffic4` et `Traffic5` avant la construction "
        "du dataset final destiné à Isolation Forest.\n"
    )

    lines.append(
        "## 1. Résumé des fichiers\n"
    )

    lines.append(
        file_summary.to_markdown(
            index=False
        )
    )

    lines.append(
        "\n## 2. Couverture des colonnes\n"
    )

    lines.append(
        schema_comparison.to_markdown(
            index=False
        )
    )

    lines.append(
        "\n## 3. Similarité des schémas\n"
    )

    lines.append(
        schema_pairwise.to_markdown(
            index=False
        )
    )

    lines.append(
        "\n## 4. Chevauchement temporel\n"
    )

    lines.append(
        temporal_overlap.to_markdown(
            index=False
        )
    )

    lines.append(
        "\n## 5. Recouvrement des valeurs clés\n"
    )

    lines.append(
        key_overlap.to_markdown(
            index=False
        )
    )

    lines.append(
        "\n## 6. Analyse des doublons\n"
    )

    lines.append(
        duplicate_analysis.to_markdown(
            index=False
        )
    )

    lines.append(
        "\n## 7. Recouvrement événementiel estimé\n"
    )

    lines.append(
        row_overlap.to_markdown(
            index=False
        )
    )

    lines.append(
        "\n## 8. Recommandations provisoires\n"
    )

    for rec in recommendations:

        lines.append(
            f"- {rec}"
        )

    lines.append(
        "\n## 9. Décision méthodologique\n\n"
        "Aucune concaténation automatique n'est effectuée "
        "par ce script. La décision finale doit être prise "
        "après analyse des périodes, des schémas, des "
        "chevauchements et de la compatibilité sémantique "
        "des différentes extractions.\n"
    )

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ============================================================
# 18. EXPORT EXCEL
# ============================================================

def make_excel_safe(df):
    """
    Rend un DataFrame compatible avec Excel.

    Excel ne supporte pas les datetime avec timezone.
    Les datetime timezone-aware sont donc convertis
    en datetime sans timezone.
    """
    df = df.copy()

    for col in df.columns:

        # Datetime avec timezone, par exemple datetime64[ns, UTC]
        if isinstance(df[col].dtype, pd.DatetimeTZDtype):
            df[col] = df[col].dt.tz_localize(None)

        # Colonnes object pouvant contenir des Timestamp timezone-aware
        elif df[col].dtype == "object":
            try:
                df[col] = df[col].map(
                    lambda x:
                        x.tz_localize(None)
                        if isinstance(x, pd.Timestamp) and x.tzinfo is not None
                        else x.replace(tzinfo=None)
                        if isinstance(x, datetime) and x.tzinfo is not None
                        else x
                )
            except Exception:
                # Si la colonne ne contient pas de datetime,
                # on la laisse telle quelle.
                pass

    return df

def export_excel(
    output_path,
    file_summary,
    schema_comparison,
    column_profile,
    temporal_overlap,
    key_overlap,
    duplicate_analysis,
    distribution_summary,
    quality_summary,
    schema_pairwise,
    row_overlap,
    traffic_features,
    delta_info
):

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl"
    ) as writer:

        make_excel_safe(file_summary).to_excel(
            writer,
            sheet_name="file_summary",
            index=False
        )

        make_excel_safe(schema_comparison).to_excel(
            writer,
            sheet_name="schema_comparison",
            index=False
        )

        make_excel_safe(column_profile).to_excel(
            writer,
            sheet_name="column_profile",
            index=False
        )

        make_excel_safe(temporal_overlap).to_excel(
            writer,
            sheet_name="temporal_overlap",
            index=False
        )

        make_excel_safe(key_overlap).to_excel(
            writer,
            sheet_name="key_overlap",
            index=False
        )

        make_excel_safe(duplicate_analysis).to_excel(
            writer,
            sheet_name="duplicates",
            index=False
        )

        make_excel_safe(distribution_summary).to_excel(
            writer,
            sheet_name="distributions",
            index=False
        )

        make_excel_safe(quality_summary).to_excel(
            writer,
            sheet_name="quality",
            index=False
        )

        make_excel_safe(schema_pairwise).to_excel(
            writer,
            sheet_name="schema_pairwise",
            index=False
        )

        make_excel_safe(row_overlap).to_excel(
            writer,
            sheet_name="row_overlap",
            index=False
        )

        make_excel_safe(traffic_features).to_excel(
            writer,
            sheet_name="important_features",
            index=False
        )

        make_excel_safe(delta_info).to_excel(
            writer,
            sheet_name="delta_analysis",
            index=False
        )
# ============================================================
# 19. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 80)
    print("FORTIGATE TRAFFIC DATASET ANALYSIS")
    print("=" * 80)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # CHARGEMENT
    # --------------------------------------------------------

    datasets = load_files()

    if len(datasets) == 0:

        print(
            "\n❌ Aucun fichier n'a pu être chargé."
        )

        return

    print(
        f"\n✓ {len(datasets)} dataset(s) chargé(s)."
    )

    # --------------------------------------------------------
    # FILE SUMMARY
    # --------------------------------------------------------

    print(
        "\n[1/12] Analyse des fichiers..."
    )

    file_summary = create_file_summary(
        datasets
    )

    # --------------------------------------------------------
    # SCHEMA
    # --------------------------------------------------------

    print(
        "[2/12] Analyse des schémas..."
    )

    schema_comparison = create_schema_comparison(
        datasets
    )

    schema_pairwise = create_schema_pairwise(
        datasets
    )

    # --------------------------------------------------------
    # COLUMN PROFILE
    # --------------------------------------------------------

    print(
        "[3/12] Profilage des colonnes..."
    )

    column_profile = create_column_profile(
        datasets
    )

    # --------------------------------------------------------
    # DUPLICATES
    # --------------------------------------------------------

    print(
        "[4/12] Analyse des doublons..."
    )

    duplicate_analysis = create_duplicate_analysis(
        datasets
    )

    # --------------------------------------------------------
    # DISTRIBUTIONS
    # --------------------------------------------------------

    print(
        "[5/12] Analyse des distributions..."
    )

    distribution_summary = create_distribution_summary(
        datasets
    )

    # --------------------------------------------------------
    # QUALITY
    # --------------------------------------------------------

    print(
        "[6/12] Contrôles qualité..."
    )

    quality_summary = create_quality_summary(
        datasets
    )

    # --------------------------------------------------------
    # TEMPORAL OVERLAP
    # --------------------------------------------------------

    print(
        "[7/12] Analyse des chevauchements temporels..."
    )

    temporal_overlap = create_temporal_overlap(
        datasets
    )

    # --------------------------------------------------------
    # KEY OVERLAP
    # --------------------------------------------------------

    print(
        "[8/12] Analyse des recouvrements de clés..."
    )

    key_overlap = create_key_overlap(
        datasets
    )

    # --------------------------------------------------------
    # EVENT OVERLAP
    # --------------------------------------------------------

    print(
        "[9/12] Estimation des recouvrements événementiels..."
    )

    row_overlap = create_row_overlap(
        datasets
    )

    # --------------------------------------------------------
    # TRAFFIC FEATURES
    # --------------------------------------------------------

    print(
        "[10/12] Analyse des features importantes..."
    )

    traffic_features = traffic_feature_availability(
        datasets
    )

    # --------------------------------------------------------
    # DELTA
    # --------------------------------------------------------

    print(
        "[11/12] Analyse des colonnes delta..."
    )

    delta_info = delta_analysis(
        datasets
    )

    # --------------------------------------------------------
    # RECOMMENDATION
    # --------------------------------------------------------

    print(
        "[12/12] Génération des recommandations..."
    )

    recommendations = generate_recommendation(
        file_summary,
        temporal_overlap,
        schema_pairwise,
        duplicate_analysis
    )

    # ========================================================
    # EXPORTS
    # ========================================================

    print(
        "\n" + "=" * 80
    )

    print(
        "EXPORT DES RÉSULTATS"
    )

    print(
        "=" * 80
    )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    exports = {

        "file_summary.csv":
            file_summary,

        "schema_comparison.csv":
            schema_comparison,

        "column_profile_all.csv":
            column_profile,

        "temporal_overlap.csv":
            temporal_overlap,

        "key_overlap.csv":
            key_overlap,

        "duplicate_analysis.csv":
            duplicate_analysis,

        "distribution_summary.csv":
            distribution_summary,

        "quality_summary.csv":
            quality_summary,

        "schema_pairwise.csv":
            schema_pairwise,

        "row_overlap.csv":
            row_overlap,

        "traffic_important_features.csv":
            traffic_features,

        "delta_analysis.csv":
            delta_info,
    }

    for filename, df in exports.items():

        path = OUTPUT_DIR / filename

        df.to_csv(
            path,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"✓ {filename}"
        )

    # --------------------------------------------------------
    # MARKDOWN
    # --------------------------------------------------------

    markdown_path = (
        OUTPUT_DIR
        / "traffic_analysis_report.md"
    )

    generate_markdown_report(
        markdown_path,
        file_summary,
        schema_comparison,
        temporal_overlap,
        key_overlap,
        duplicate_analysis,
        schema_pairwise,
        row_overlap,
        recommendations
    )

    print(
        "✓ traffic_analysis_report.md"
    )

    # --------------------------------------------------------
    # EXCEL
    # --------------------------------------------------------

    excel_path = (
        OUTPUT_DIR
        / "traffic_analysis_report.xlsx"
    )

    export_excel(
        excel_path,
        file_summary,
        schema_comparison,
        column_profile,
        temporal_overlap,
        key_overlap,
        duplicate_analysis,
        distribution_summary,
        quality_summary,
        schema_pairwise,
        row_overlap,
        traffic_features,
        delta_info
    )

    print(
        "✓ traffic_analysis_report.xlsx"
    )

    # ========================================================
    # AFFICHAGE SYNTHÉTIQUE
    # ========================================================

    print(
        "\n" + "=" * 80
    )

    print(
        "RÉSUMÉ"
    )

    print(
        "=" * 80
    )

    print(
        "\n--- FICHIERS ---"
    )

    display_cols = [
        "dataset",
        "rows",
        "columns",
        "start_time",
        "end_time",
        "duration_hours",
        "exact_duplicates"
    ]

    print(
        file_summary[
            [
                c
                for c in display_cols
                if c in file_summary.columns
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n--- CHEVAUCHEMENTS TEMPORELS ---"
    )

    if len(temporal_overlap) > 0:

        print(
            temporal_overlap[
                [
                    "dataset_1",
                    "dataset_2",
                    "temporal_overlap",
                    "overlap_minutes"
                ]
            ].to_string(
                index=False
            )
        )

    print(
        "\n--- RECOMMANDATIONS ---"
    )

    for i, rec in enumerate(
        recommendations,
        1
    ):

        print(
            f"{i}. {rec}"
        )

    print(
        "\n✓ Analyse terminée."
    )

    print(
        f"\nRésultats : {OUTPUT_DIR.resolve()}"
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()