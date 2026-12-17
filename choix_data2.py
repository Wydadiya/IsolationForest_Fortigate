# ============================================================
# VERIFICATION DU PROTOCOLE
#
# TRAIN : Traffic1[VDOM_WEB]
# TEST  : Traffic2[VDOM_WEB]
#
# Objectif :
# Vérifier si ce protocole est méthodologiquement cohérent
# AVANT de lancer Isolation Forest.
#
# Le script NE fait PAS encore d'entraînement ML.
# ============================================================

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from scipy.stats import wasserstein_distance

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

CONFIG = {

    "traffic1": r"D:\A_ENSIAS\Stage\Stage d'été\Traffic_data\Logs_Traffic1.parquet",

    "traffic2": r"D:\A_ENSIAS\Stage\Stage d'été\Traffic_data\Logs_Traffic2.parquet",

    "output_dir": r"D:\A_ENSIAS\Stage\Stage d'été\Traffic_data\verification_train_test_web",

    # VDOM étudié
    "vdom": "VDOM_WEB",

    # Fenêtres comportementales candidates
    "windows_seconds": [30, 60, 300],

    # seuils
    "missing_warning": 0.50,
    "missing_exclude": 0.90,

    # PSI
    "psi_bins": 10,

    # combien de catégories afficher
    "top_categories": 15,

    # seuils indicatifs pour les tests
    "ks_warning": 0.05,
    "psi_warning": 0.20,
    "psi_major": 0.25,
}


# ============================================================
# 2. DOSSIERS
# ============================================================

OUT = Path(CONFIG["output_dir"])
OUT.mkdir(parents=True, exist_ok=True)

REPORT_FILE = OUT / "verification_report.md"


# ============================================================
# 3. UTILITAIRES
# ============================================================

def log(msg=""):
    print(msg)


def section(title):
    log("\n" + "=" * 80)
    log(title)
    log("=" * 80)


def safe_numeric(series):
    """
    Conversion robuste en numérique.
    """
    return pd.to_numeric(series, errors="coerce")


def parse_eventtime(df):
    """
    eventtime = timestamp de référence.
    """
    if "eventtime" not in df.columns:
        raise ValueError("La colonne eventtime est absente.")

    df["eventtime"] = pd.to_datetime(
        df["eventtime"],
        errors="coerce",
        utc=True
    )

    return df


def normalize_string(series):
    return (
        series
        .astype("string")
        .str.strip()
        .replace({
            "": pd.NA,
            "nan": pd.NA,
            "None": pd.NA,
            "NaN": pd.NA,
            "NULL": pd.NA,
            "null": pd.NA,
        })
    )


def save_df(df, name):
    path = OUT / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    log(f"[OK] {path}")
    return path


# ============================================================
# 4. CHARGEMENT
# ============================================================

section("1. CHARGEMENT DES DATASETS")

path1 = CONFIG["traffic1"]
path2 = CONFIG["traffic2"]

if not os.path.exists(path1):
    raise FileNotFoundError(f"Traffic1 introuvable : {path1}")

if not os.path.exists(path2):
    raise FileNotFoundError(f"Traffic2 introuvable : {path2}")

log("Chargement Traffic1...")
traffic1 = pd.read_parquet(path1)

log("Chargement Traffic2...")
traffic2 = pd.read_parquet(path2)

log(f"Traffic1 : {traffic1.shape}")
log(f"Traffic2 : {traffic2.shape}")


# ============================================================
# 5. NORMALISATION DES COLONNES
# ============================================================

traffic1.columns = traffic1.columns.astype(str).str.strip().str.lower()
traffic2.columns = traffic2.columns.astype(str).str.strip().str.lower()

traffic1 = parse_eventtime(traffic1)
traffic2 = parse_eventtime(traffic2)

# Normaliser vd
for df in [traffic1, traffic2]:
    if "vd" in df.columns:
        df["vd"] = normalize_string(df["vd"])


# ============================================================
# 6. FILTRAGE WEB
# ============================================================

section("2. FILTRAGE VDOM_WEB")

VDOM = CONFIG["vdom"].lower()

web1 = traffic1[
    traffic1["vd"].astype("string").str.lower().eq(VDOM)
].copy()

web2 = traffic2[
    traffic2["vd"].astype("string").str.lower().eq(VDOM)
].copy()

log(f"Traffic1 total : {len(traffic1):,}")
log(f"Traffic1 WEB   : {len(web1):,}")

log(f"Traffic2 total : {len(traffic2):,}")
log(f"Traffic2 WEB   : {len(web2):,}")

save_df(
    pd.DataFrame({
        "dataset": ["Traffic1", "Traffic2"],
        "total_rows": [len(traffic1), len(traffic2)],
        "web_rows": [len(web1), len(web2)],
        "web_percentage": [
            100 * len(web1) / len(traffic1),
            100 * len(web2) / len(traffic2),
        ]
    }),
    "01_web_filter_summary.csv"
)


# ============================================================
# 7. IDENTITE DU CONTEXTE
# ============================================================

section("3. IDENTITE DU CONTEXTE")

identity_rows = []

for name, df in [("Traffic1_WEB", web1), ("Traffic2_WEB", web2)]:

    row = {
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
    }

    for col in ["devname", "devid", "vd", "type", "subtype"]:
        if col in df.columns:
            values = df[col].dropna().astype(str)

            row[f"{col}_nunique"] = values.nunique()
            row[f"{col}_top"] = (
                values.value_counts().index[0]
                if len(values) else None
            )
            row[f"{col}_top_pct"] = (
                100 * values.value_counts(normalize=True).iloc[0]
                if len(values) else np.nan
            )

    identity_rows.append(row)

identity = pd.DataFrame(identity_rows)

print(identity.to_string(index=False))

save_df(identity, "02_context_identity.csv")


# ============================================================
# 8. PERIODES TEMPORELLES
# ============================================================

section("4. PERIODES TEMPORELLES")

temporal_rows = []

for name, df in [("Traffic1_WEB", web1), ("Traffic2_WEB", web2)]:

    ts = df["eventtime"].dropna()

    temporal_rows.append({
        "dataset": name,
        "min_eventtime": ts.min(),
        "max_eventtime": ts.max(),
        "duration_seconds": (
            ts.max() - ts.min()
        ).total_seconds(),
        "duration_minutes": (
            ts.max() - ts.min()
        ).total_seconds() / 60,
        "rows": len(df),
        "rows_per_second": (
            len(df) /
            max((ts.max() - ts.min()).total_seconds(), 1)
        )
    })

temporal = pd.DataFrame(temporal_rows)

print(temporal.to_string(index=False))

save_df(temporal, "03_temporal_summary.csv")


# ============================================================
# 9. CHEVAUCHEMENT TEMPOREL
# ============================================================

section("5. CHEVAUCHEMENT TEMPOREL")

t1_start = web1["eventtime"].min()
t1_end = web1["eventtime"].max()

t2_start = web2["eventtime"].min()
t2_end = web2["eventtime"].max()

overlap_start = max(t1_start, t2_start)
overlap_end = min(t1_end, t2_end)

if overlap_start <= overlap_end:
    overlap_seconds = (overlap_end - overlap_start).total_seconds()
    temporal_overlap = True
else:
    overlap_seconds = 0
    temporal_overlap = False

log(f"Traffic1 WEB : {t1_start} → {t1_end}")
log(f"Traffic2 WEB : {t2_start} → {t2_end}")
log(f"Chevauchement : {temporal_overlap}")
log(f"Durée overlap : {overlap_seconds:.2f} secondes")

save_df(
    pd.DataFrame([{
        "temporal_overlap": temporal_overlap,
        "overlap_start": overlap_start if temporal_overlap else None,
        "overlap_end": overlap_end if temporal_overlap else None,
        "overlap_seconds": overlap_seconds,
    }]),
    "04_temporal_overlap.csv"
)


# ============================================================
# 10. OVERLAP DES ID
# ============================================================

section("6. RISQUE DE DATA LEAKAGE")

key_results = []

for key in ["id", "sessionid"]:

    if key not in web1.columns or key not in web2.columns:
        continue

    a = set(
        web1[key]
        .dropna()
        .astype(str)
    )

    b = set(
        web2[key]
        .dropna()
        .astype(str)
    )

    shared = a.intersection(b)

    key_results.append({
        "key": key,
        "unique_traffic1": len(a),
        "unique_traffic2": len(b),
        "shared_values": len(shared),
        "shared_pct_traffic1": (
            100 * len(shared) / len(a)
            if a else 0
        ),
        "shared_pct_traffic2": (
            100 * len(shared) / len(b)
            if b else 0
        ),
    })

key_overlap = pd.DataFrame(key_results)

print(key_overlap.to_string(index=False))

save_df(key_overlap, "05_key_overlap.csv")


# ============================================================
# 11. SCHEMA COMMUN
# ============================================================

section("7. COMPARAISON DU SCHEMA")

cols1 = set(web1.columns)
cols2 = set(web2.columns)

common_cols = sorted(cols1.intersection(cols2))
only1 = sorted(cols1 - cols2)
only2 = sorted(cols2 - cols1)

log(f"Colonnes Traffic1 WEB : {len(cols1)}")
log(f"Colonnes Traffic2 WEB : {len(cols2)}")
log(f"Colonnes communes      : {len(common_cols)}")
log(f"Uniquement Traffic1   : {len(only1)}")
log(f"Uniquement Traffic2   : {len(only2)}")

save_df(
    pd.DataFrame({
        "column": common_cols
    }),
    "06_common_columns.csv"
)

save_df(
    pd.DataFrame({
        "only_traffic1": pd.Series(only1),
        "only_traffic2": pd.Series(only2)
    }),
    "07_schema_differences.csv"
)


# ============================================================
# 12. MISSING VALUES
# ============================================================

section("8. VALEURS MANQUANTES")

missing_rows = []

for col in common_cols:

    if col in ["id"]:
        continue

    m1 = web1[col].isna().mean()
    m2 = web2[col].isna().mean()

    missing_rows.append({
        "column": col,
        "missing_traffic1_pct": 100 * m1,
        "missing_traffic2_pct": 100 * m2,
        "difference_abs_pct_points": abs(100 * m1 - 100 * m2),
    })

missing = pd.DataFrame(missing_rows)

missing = missing.sort_values(
    "difference_abs_pct_points",
    ascending=False
)

save_df(missing, "08_missing_comparison.csv")


# ============================================================
# 13. VARIABLES NUMERIQUES CANDIDATES
# ============================================================

section("9. COMPARAISON DES VARIABLES NUMERIQUES")

candidate_numeric = [
    "duration",
    "durationdelta",
    "rcvdbyte",
    "rcvddelta",
    "rcvdpkt",
    "rcvdpktdelta",
    "sentbyte",
    "sentdelta",
    "sentpkt",
    "sentpktdelta",
    "srcport",
    "dstport",
    "policyid",
    "threatcnts",
    "countssl",
    "countapp",
]

numeric_results = []

for col in candidate_numeric:

    if col not in common_cols:
        continue

    a = safe_numeric(web1[col]).dropna()
    b = safe_numeric(web2[col]).dropna()

    if len(a) < 10 or len(b) < 10:
        continue

    # KS
    ks_stat, ks_p = ks_2samp(a, b)

    # Wasserstein
    try:
        wass = wasserstein_distance(a, b)
    except Exception:
        wass = np.nan

    # robust normalized Wasserstein
    pooled_median = np.median(
        np.concatenate([a.values, b.values])
    )

    pooled_iqr = (
        np.percentile(
            np.concatenate([a.values, b.values]),
            75
        )
        -
        np.percentile(
            np.concatenate([a.values, b.values]),
            25
        )
    )

    scale = max(abs(pooled_median), pooled_iqr, 1e-9)

    numeric_results.append({
        "feature": col,

        "n_traffic1": len(a),
        "n_traffic2": len(b),

        "median_traffic1": a.median(),
        "median_traffic2": b.median(),

        "mean_traffic1": a.mean(),
        "mean_traffic2": b.mean(),

        "std_traffic1": a.std(),
        "std_traffic2": b.std(),

        "p95_traffic1": a.quantile(.95),
        "p95_traffic2": b.quantile(.95),

        "p99_traffic1": a.quantile(.99),
        "p99_traffic2": b.quantile(.99),

        "ks_stat": ks_stat,
        "ks_pvalue": ks_p,

        "wasserstein": wass,
        "normalized_wasserstein": wass / scale,

        "relative_median_difference_pct": (
            100 * abs(a.median() - b.median())
            / max(abs(a.median()), 1e-9)
        ),
    })

numeric_comparison = pd.DataFrame(numeric_results)

if not numeric_comparison.empty:
    numeric_comparison = numeric_comparison.sort_values(
        "ks_stat",
        ascending=False
    )

    print(
        numeric_comparison[
            [
                "feature",
                "median_traffic1",
                "median_traffic2",
                "p95_traffic1",
                "p95_traffic2",
                "ks_stat",
                "ks_pvalue",
                "normalized_wasserstein",
            ]
        ].to_string(index=False)
    )

save_df(
    numeric_comparison,
    "09_numeric_distribution_comparison.csv"
)


# ============================================================
# 14. PSI
# ============================================================

def calculate_psi(expected, actual, bins=10):

    expected = np.asarray(expected)
    actual = np.asarray(actual)

    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]

    if len(expected) < 20 or len(actual) < 20:
        return np.nan

    # quantile bins basés sur TRAIN
    quantiles = np.linspace(0, 1, bins + 1)

    edges = np.quantile(expected, quantiles)

    edges = np.unique(edges)

    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts, _ = np.histogram(expected, bins=edges)
    actual_counts, _ = np.histogram(actual, bins=edges)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    eps = 1e-6

    expected_pct = np.clip(expected_pct, eps, None)
    actual_pct = np.clip(actual_pct, eps, None)

    psi = np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )

    return psi


psi_results = []

for col in candidate_numeric:

    if col not in common_cols:
        continue

    a = safe_numeric(web1[col]).dropna().values
    b = safe_numeric(web2[col]).dropna().values

    if len(a) < 20 or len(b) < 20:
        continue

    psi = calculate_psi(
        a,
        b,
        bins=CONFIG["psi_bins"]
    )

    psi_results.append({
        "feature": col,
        "psi": psi,
        "interpretation": (
            "stable"
            if psi < 0.10
            else
            "moderate_shift"
            if psi < 0.20
            else
            "significant_shift"
            if psi < 0.25
            else
            "major_shift"
        )
    })

psi_df = pd.DataFrame(psi_results)

if not psi_df.empty:
    psi_df = psi_df.sort_values(
        "psi",
        ascending=False
    )

print("\nPSI :")
print(psi_df.to_string(index=False))

save_df(psi_df, "10_psi_comparison.csv")


# ============================================================
# 15. CATEGORICAL DISTRIBUTIONS
# ============================================================

section("10. VARIABLES CATEGORIELLES")

candidate_categorical = [
    "proto",
    "service",
    "srcintf",
    "srcintfrole",
    "dstintf",
    "dstintfrole",
    "srccountry",
    "dstcountry",
    "app",
    "appcat",
    "action",
    "trandisp",
    "transport",
]

cat_summary = []

for col in candidate_categorical:

    if col not in common_cols:
        continue

    a = normalize_string(web1[col]).dropna()
    b = normalize_string(web2[col]).dropna()

    if len(a) == 0 or len(b) == 0:
        continue

    va = a.value_counts(normalize=True).head(
        CONFIG["top_categories"]
    )

    vb = b.value_counts(normalize=True).head(
        CONFIG["top_categories"]
    )

    categories = set(va.index).union(vb.index)

    for value in categories:

        p1 = va.get(value, 0)
        p2 = vb.get(value, 0)

        cat_summary.append({
            "feature": col,
            "category": value,
            "traffic1_pct": 100 * p1,
            "traffic2_pct": 100 * p2,
            "difference_pct_points": 100 * abs(p1 - p2)
        })

cat_df = pd.DataFrame(cat_summary)

if not cat_df.empty:
    cat_df = cat_df.sort_values(
        "difference_pct_points",
        ascending=False
    )

save_df(
    cat_df,
    "11_categorical_distribution_comparison.csv"
)


# ============================================================
# 16. FEATURES COMPORTEMENTALES
# ============================================================

section("11. CONSTRUCTION DE FEATURES COMPORTEMENTALES")

# ------------------------------------------------------------
# Nous allons tester plusieurs fenêtres :
#
# source IP × 30 sec
# source IP × 60 sec
# source IP × 300 sec
#
# Important :
# ces features sont destinées à la vérification,
# pas encore au modèle final.
# ------------------------------------------------------------

def build_behavioral_features(df, window_seconds):

    x = df.copy()

    # --------------------------------------------------------
    # timestamps
    # --------------------------------------------------------

    x["window"] = x["eventtime"].dt.floor(
        f"{window_seconds}s"
    )

    # --------------------------------------------------------
    # numeric conversions
    # --------------------------------------------------------

    numeric_cols = [
        "duration",
        "sentbyte",
        "rcvdbyte",
        "sentpkt",
        "rcvdpkt",
        "srcport",
        "dstport",
    ]

    for col in numeric_cols:
        if col in x.columns:
            x[col] = safe_numeric(x[col])

    # --------------------------------------------------------
    # status indicators
    # --------------------------------------------------------

    if "action" in x.columns:

        action = (
            x["action"]
            .astype("string")
            .str.lower()
        )

        x["_is_deny"] = (
            action.eq("deny")
        ).astype(int)

    else:
        x["_is_deny"] = 0

    # --------------------------------------------------------

    if "duration" in x.columns:
        x["_duration_valid"] = (
            x["duration"].fillna(0)
        )

    # --------------------------------------------------------
    # group by source IP + temporal window
    # --------------------------------------------------------

    if "srcip" not in x.columns:
        raise ValueError("srcip absent.")

    grouped = x.groupby(
        ["srcip", "window"],
        dropna=False
    )

    features = grouped.agg(
        connection_count=("srcip", "size"),

        unique_dstip=("dstip", "nunique"),
        unique_dstport=("dstport", "nunique"),
        unique_service=("service", "nunique"),
        unique_proto=("proto", "nunique"),

        total_sentbyte=("sentbyte", "sum"),
        total_rcvdbyte=("rcvdbyte", "sum"),

        total_sentpkt=("sentpkt", "sum"),
        total_rcvdpkt=("rcvdpkt", "sum"),

        mean_duration=("duration", "mean"),
        median_duration=("duration", "median"),

        deny_count=("_is_deny", "sum"),
    ).reset_index()

    features["deny_ratio"] = (
        features["deny_count"]
        / features["connection_count"].clip(lower=1)
    )

    features["connections_per_second"] = (
        features["connection_count"]
        / window_seconds
    )

    features["bytes_per_second"] = (
        (
            features["total_sentbyte"]
            +
            features["total_rcvdbyte"]
        )
        / window_seconds
    )

    features["packets_per_second"] = (
        (
            features["total_sentpkt"]
            +
            features["total_rcvdpkt"]
        )
        / window_seconds
    )

    return features


behavior_summary = []

behavior_datasets = {}

for window in CONFIG["windows_seconds"]:

    log(f"\nFenêtre = {window} secondes")

    b1 = build_behavioral_features(
        web1,
        window
    )

    b2 = build_behavioral_features(
        web2,
        window
    )

    behavior_datasets[window] = {
        "train": b1,
        "test": b2
    }

    behavior_summary.append({
        "window_seconds": window,

        "traffic1_observations": len(b1),
        "traffic2_observations": len(b2),

        "traffic1_sources": b1["srcip"].nunique(),
        "traffic2_sources": b2["srcip"].nunique(),

        "traffic1_median_connections": b1["connection_count"].median(),
        "traffic2_median_connections": b2["connection_count"].median(),

        "traffic1_p95_connections": b1["connection_count"].quantile(.95),
        "traffic2_p95_connections": b2["connection_count"].quantile(.95),

        "traffic1_median_unique_dstip": b1["unique_dstip"].median(),
        "traffic2_median_unique_dstip": b2["unique_dstip"].median(),

        "traffic1_median_unique_dstport": b1["unique_dstport"].median(),
        "traffic2_median_unique_dstport": b2["unique_dstport"].median(),

        "traffic1_median_bytes": (
            b1["total_sentbyte"]
            +
            b1["total_rcvdbyte"]
        ).median(),

        "traffic2_median_bytes": (
            b2["total_sentbyte"]
            +
            b2["total_rcvdbyte"]
        ).median(),
    })

    save_df(
        b1,
        f"behavior_Traffic1_WEB_{window}s.csv"
    )

    save_df(
        b2,
        f"behavior_Traffic2_WEB_{window}s.csv"
    )


behavior_summary_df = pd.DataFrame(
    behavior_summary
)

print(
    behavior_summary_df.to_string(
        index=False
    )
)

save_df(
    behavior_summary_df,
    "12_behavioral_window_summary.csv"
)


# ============================================================
# 17. COMPARAISON STATISTIQUE DES FEATURES COMPORTEMENTALES
# ============================================================

section("12. COMPARAISON DES FEATURES COMPORTEMENTALES")

behavior_features = [
    "connection_count",
    "unique_dstip",
    "unique_dstport",
    "unique_service",
    "unique_proto",
    "total_sentbyte",
    "total_rcvdbyte",
    "total_sentpkt",
    "total_rcvdpkt",
    "mean_duration",
    "median_duration",
    "deny_count",
    "deny_ratio",
    "connections_per_second",
    "bytes_per_second",
    "packets_per_second",
]

behavior_comparison = []

for window, datasets in behavior_datasets.items():

    b1 = datasets["train"]
    b2 = datasets["test"]

    for feature in behavior_features:

        if feature not in b1.columns:
            continue

        a = safe_numeric(b1[feature]).replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        b = safe_numeric(b2[feature]).replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        if len(a) < 20 or len(b) < 20:
            continue

        ks_stat, ks_p = ks_2samp(a, b)

        wass = wasserstein_distance(
            a.values,
            b.values
        )

        pooled = np.concatenate([
            a.values,
            b.values
        ])

        q25 = np.percentile(pooled, 25)
        q75 = np.percentile(pooled, 75)

        iqr = q75 - q25
        median = np.median(pooled)

        scale = max(
            abs(median),
            iqr,
            1e-9
        )

        psi = calculate_psi(
            a.values,
            b.values,
            bins=CONFIG["psi_bins"]
        )

        behavior_comparison.append({

            "window_seconds": window,

            "feature": feature,

            "n_train": len(a),
            "n_test": len(b),

            "train_median": a.median(),
            "test_median": b.median(),

            "train_p95": a.quantile(.95),
            "test_p95": b.quantile(.95),

            "train_p99": a.quantile(.99),
            "test_p99": b.quantile(.99),

            "ks_stat": ks_stat,
            "ks_pvalue": ks_p,

            "wasserstein": wass,
            "normalized_wasserstein": wass / scale,

            "psi": psi,

            "median_difference_pct": (
                100
                *
                abs(a.median() - b.median())
                /
                max(abs(a.median()), 1e-9)
            )
        })


behavior_comparison_df = pd.DataFrame(
    behavior_comparison
)

if not behavior_comparison_df.empty:

    behavior_comparison_df = (
        behavior_comparison_df
        .sort_values(
            ["window_seconds", "psi"],
            ascending=[True, False]
        )
    )

    print(
        behavior_comparison_df.to_string(
            index=False
        )
    )

save_df(
    behavior_comparison_df,
    "13_behavioral_distribution_comparison.csv"
)


# ============================================================
# 18. STABILITE DES SOURCES IP
# ============================================================

section("13. STABILITE DES SOURCES IP")

source_results = []

src1 = set(
    web1["srcip"]
    .dropna()
    .astype(str)
)

src2 = set(
    web2["srcip"]
    .dropna()
    .astype(str)
)

shared_src = src1.intersection(src2)

source_results.append({
    "unique_sources_traffic1": len(src1),
    "unique_sources_traffic2": len(src2),
    "shared_sources": len(shared_src),
    "shared_pct_traffic1": (
        100 * len(shared_src) / len(src1)
        if src1 else 0
    ),
    "shared_pct_traffic2": (
        100 * len(shared_src) / len(src2)
        if src2 else 0
    ),
})

source_df = pd.DataFrame(source_results)

print(source_df.to_string(index=False))

save_df(
    source_df,
    "14_source_stability.csv"
)


# ============================================================
# 19. DISTRIBUTION PAR SOURCE IP
# ============================================================

section("14. COMPORTEMENT PAR SOURCE IP")

def source_behavior(df):

    x = df.copy()

    x["sentbyte"] = safe_numeric(
        x["sentbyte"]
    )

    x["rcvdbyte"] = safe_numeric(
        x["rcvdbyte"]
    )

    x["sentpkt"] = safe_numeric(
        x["sentpkt"]
    )

    x["rcvdpkt"] = safe_numeric(
        x["rcvdpkt"]
    )

    source = x.groupby("srcip").agg(

        connections=("srcip", "size"),

        unique_dstip=("dstip", "nunique"),

        unique_dstport=("dstport", "nunique"),

        unique_service=("service", "nunique"),

        unique_proto=("proto", "nunique"),

        total_sentbyte=("sentbyte", "sum"),

        total_rcvdbyte=("rcvdbyte", "sum"),

        total_sentpkt=("sentpkt", "sum"),

        total_rcvdpkt=("rcvdpkt", "sum"),

    ).reset_index()

    source["total_bytes"] = (
        source["total_sentbyte"]
        +
        source["total_rcvdbyte"]
    )

    source["total_packets"] = (
        source["total_sentpkt"]
        +
        source["total_rcvdpkt"]
    )

    return source


source1 = source_behavior(web1)
source2 = source_behavior(web2)

save_df(
    source1,
    "15_source_behavior_Traffic1_WEB.csv"
)

save_df(
    source2,
    "16_source_behavior_Traffic2_WEB.csv"
)


# ============================================================
# 20. TOP SOURCES
# ============================================================

top_sources = []

for name, df in [
    ("Traffic1_WEB", source1),
    ("Traffic2_WEB", source2)
]:

    tmp = df.sort_values(
        "connections",
        ascending=False
    ).head(20).copy()

    tmp.insert(
        0,
        "dataset",
        name
    )

    top_sources.append(tmp)

top_sources_df = pd.concat(
    top_sources,
    ignore_index=True
)

save_df(
    top_sources_df,
    "17_top_sources.csv"
)


# ============================================================
# 21. DIVERSITE DES PORTS
# ============================================================

section("15. DIVERSITE DES PORTS")

port_results = []

for name, df in [
    ("Traffic1_WEB", web1),
    ("Traffic2_WEB", web2)
]:

    for col in ["srcport", "dstport"]:

        if col not in df.columns:
            continue

        values = safe_numeric(
            df[col]
        ).dropna()

        port_results.append({

            "dataset": name,

            "column": col,

            "unique_ports": values.nunique(),

            "min": values.min(),

            "max": values.max(),

            "median": values.median(),

            "p95": values.quantile(.95),

            "p99": values.quantile(.99),

        })

port_df = pd.DataFrame(
    port_results
)

print(port_df.to_string(index=False))

save_df(
    port_df,
    "18_port_distribution.csv"
)


# ============================================================
# 22. DISTRIBUTION PROTOCOLES / SERVICES
# ============================================================

section("16. PROTOCOLES ET SERVICES")

for col in ["proto", "service"]:

    if col not in common_cols:
        continue

    a = (
        normalize_string(web1[col])
        .value_counts(normalize=True)
        .head(20)
        .rename("Traffic1_WEB")
    )

    b = (
        normalize_string(web2[col])
        .value_counts(normalize=True)
        .head(20)
        .rename("Traffic2_WEB")
    )

    table = pd.concat(
        [a, b],
        axis=1
    ).fillna(0)

    table["difference_pct_points"] = (
        100
        *
        abs(
            table["Traffic1_WEB"]
            -
            table["Traffic2_WEB"]
        )
    )

    table = table.reset_index()

    save_df(
        table,
        f"19_{col}_distribution.csv"
    )


# ============================================================
# 23. TEST DES FEATURES POTENTIELLES DU MODELE
# ============================================================

section("17. FEATURES POTENTIELLES")

recommended_features = [
    "connection_count",
    "unique_dstip",
    "unique_dstport",
    "unique_service",
    "unique_proto",
    "total_sentbyte",
    "total_rcvdbyte",
    "total_sentpkt",
    "total_rcvdpkt",
    "mean_duration",
    "median_duration",
    "connections_per_second",
    "bytes_per_second",
    "packets_per_second",
]

feature_availability = []

for feature in recommended_features:

    available = []

    for df_name, df in [
        ("Traffic1_WEB", web1),
        ("Traffic2_WEB", web2)
    ]:

        # raw fields
        if feature in df.columns:
            available.append(df_name)

    feature_availability.append({
        "feature": feature,
        "raw_column": feature in common_cols,
        "available_in_both": (
            len(available) == 2
        )
    })

feature_availability_df = pd.DataFrame(
    feature_availability
)

save_df(
    feature_availability_df,
    "20_feature_availability.csv"
)


# ============================================================
# 24. ANALYSE DES CHANGEMENTS IMPORTANTS
# ============================================================

section("18. DETECTION DES SHIFT IMPORTANTS")

issues = []

# ------------------------------------------------------------
# PSI
# ------------------------------------------------------------

if not psi_df.empty:

    major_psi = psi_df[
        psi_df["psi"] >= CONFIG["psi_major"]
    ]

    warning_psi = psi_df[
        psi_df["psi"] >= CONFIG["psi_warning"]
    ]

    if len(major_psi) > 0:

        issues.append(
            f"{len(major_psi)} variables présentent "
            f"un PSI >= {CONFIG['psi_major']}."
        )

    elif len(warning_psi) > 0:

        issues.append(
            f"{len(warning_psi)} variables présentent "
            f"un PSI >= {CONFIG['psi_warning']}."
        )


# ------------------------------------------------------------
# source overlap
# ------------------------------------------------------------

if not source_df.empty:

    shared_pct_1 = source_df.iloc[0][
        "shared_pct_traffic1"
    ]

    shared_pct_2 = source_df.iloc[0][
        "shared_pct_traffic2"
    ]

    if shared_pct_1 < 20 or shared_pct_2 < 20:

        issues.append(
            "Faible stabilité des sources IP entre "
            "Traffic1 et Traffic2."
        )


# ------------------------------------------------------------
# temporal
# ------------------------------------------------------------

if temporal_overlap:

    issues.append(
        "ATTENTION : Traffic1 WEB et Traffic2 WEB "
        "se chevauchent temporellement."
    )


# ------------------------------------------------------------
# ID overlap
# ------------------------------------------------------------

if not key_overlap.empty:

    id_row = key_overlap[
        key_overlap["key"] == "id"
    ]

    if not id_row.empty:

        shared_ids = id_row.iloc[0]["shared_values"]

        if shared_ids > 0:

            issues.append(
                f"{int(shared_ids)} valeurs de 'id' sont "
                "communes entre Train et Test."
            )


# ============================================================
# 25. DECISION AUTOMATIQUE
# ============================================================

section("19. DECISION PRELIMINAIRE")

major_problem = False
moderate_problem = False

# temporal overlap
if temporal_overlap:
    major_problem = True

# shared IDs
if not key_overlap.empty:

    row = key_overlap[
        key_overlap["key"] == "id"
    ]

    if not row.empty:
        if row.iloc[0]["shared_values"] > 0:
            major_problem = True

# PSI
if not psi_df.empty:

    if (
        psi_df["psi"]
        .ge(CONFIG["psi_major"])
        .sum()
        >= 3
    ):
        moderate_problem = True

# source stability
if not source_df.empty:

    s1 = source_df.iloc[0]["shared_pct_traffic1"]
    s2 = source_df.iloc[0]["shared_pct_traffic2"]

    if s1 < 20 or s2 < 20:
        moderate_problem = True


if major_problem:

    decision = "NO-GO"

elif moderate_problem:

    decision = "GO AVEC RESERVES"

else:

    decision = "GO PROVISOIRE"


log(f"\nDECISION : {decision}")

if issues:

    log("\nPoints d'attention :")

    for issue in issues:
        log(f" - {issue}")

else:

    log(
        "\nAucun problème majeur automatique "
        "n'a été détecté."
    )


# ============================================================
# 26. RAPPORT MARKDOWN
# ============================================================

section("20. GENERATION DU RAPPORT")

report = []

report.append("# Vérification du protocole Traffic1 WEB → Traffic2 WEB\n")

report.append(
    "## Objectif\n\n"
    "Vérifier si Traffic1[VDOM_WEB] peut être utilisé "
    "comme ensemble d'entraînement et Traffic2[VDOM_WEB] "
    "comme ensemble de test hors période pour Isolation Forest.\n"
)

report.append("## Résumé des datasets\n")

report.append(
    temporal.to_markdown(index=False)
)

report.append("\n## Identité du contexte\n")

report.append(
    identity.to_markdown(index=False)
)

report.append("\n## Chevauchement temporel\n")

report.append(
    f"- Overlap : **{temporal_overlap}**\n"
)

report.append(
    f"- Durée overlap : **{overlap_seconds:.2f} secondes**\n"
)

report.append("\n## Overlap des clés\n")

report.append(
    key_overlap.to_markdown(index=False)
)

report.append("\n## Comparaison des distributions numériques\n")

if not numeric_comparison.empty:

    report.append(
        numeric_comparison[
            [
                "feature",
                "median_traffic1",
                "median_traffic2",
                "ks_stat",
                "ks_pvalue",
                "normalized_wasserstein"
            ]
        ].to_markdown(index=False)
    )

report.append("\n## PSI\n")

if not psi_df.empty:

    report.append(
        psi_df.to_markdown(index=False)
    )

report.append("\n## Features comportementales\n")

report.append(
    behavior_summary_df.to_markdown(index=False)
)

report.append(
    "\n## Comparaison comportementale\n"
)

if not behavior_comparison_df.empty:

    report.append(
        behavior_comparison_df[
            [
                "window_seconds",
                "feature",
                "train_median",
                "test_median",
                "ks_stat",
                "ks_pvalue",
                "psi"
            ]
        ].to_markdown(index=False)
    )

report.append("\n## Sources IP\n")

report.append(
    source_df.to_markdown(index=False)
)

report.append("\n## Décision\n")

report.append(
    f"### **{decision}**\n"
)

if issues:

    report.append("\n### Points d'attention\n")

    for issue in issues:

        report.append(
            f"- {issue}\n"
        )

else:

    report.append(
        "\nAucun problème majeur automatique détecté.\n"
    )

report.append(
    "\n## Interprétation\n\n"
    "Cette analyse ne constitue pas encore une évaluation "
    "d'Isolation Forest. Elle vérifie uniquement si la séparation "
    "temporelle Traffic1[VDOM_WEB] → Traffic2[VDOM_WEB] est "
    "cohérente pour une future expérience d'anomaly detection.\n"
)

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

log(f"[OK] Rapport : {REPORT_FILE}")


# ============================================================
# 27. RESUME FINAL
# ============================================================

section("RESULTAT FINAL")

print(f"""
Protocole étudié :

TRAIN :
    Traffic1[VDOM_WEB]

TEST :
    Traffic2[VDOM_WEB]

Décision automatique :
    {decision}

Fichiers de sortie :
    {OUT}

Rapport :
    {REPORT_FILE}

IMPORTANT :
    Ce script ne lance PAS Isolation Forest.
    Il vérifie d'abord si le protocole Train/Test
    est suffisamment cohérent.
""")
