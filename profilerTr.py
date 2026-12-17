# ============================================================
# FORTIGATE LOG DATA PROFILER
# ============================================================
#
# Projet :
# Détection d'anomalies réseau par IA à partir des logs FortiGate
#
# Objectif :
# Construire un profiler permettant de décider, pour chaque colonne :
#
#   KEEP
#   TRANSFORM
#   ENCODE
#   EXCLUDE
#   EVALUATION_ONLY
#   KEY
#
# IMPORTANT :
# - Les fichiers Parquet originaux ne sont jamais modifiés.
# - Les règles automatiques sont des recommandations.
# - Aucune colonne n'est supprimée automatiquement du dataset source.
#
# ============================================================

from pathlib import Path
import warnings
import re
import json

import numpy as np
import pandas as pd

try:
    from scipy.stats import skew, kurtosis
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Fichiers attendus (Gestion de multiples fichiers par catégorie)
# ------------------------------------------------------------

DATASETS = {
    "VPN": list(DATA_DIR.glob("Logs_VPN*.parquet")),
    "Traffic": list(DATA_DIR.glob("Logs_traffic*.parquet")),  # Récupère traffic1, traffic2, traffic3, etc.
    "SSL": list(DATA_DIR.glob("Logs_SSL*.parquet")),
    "IPS": list(DATA_DIR.glob("Logs_IPS*.parquet")),
    "ApplicationControl": list(DATA_DIR.glob("Logs_ApplicationControl*.parquet")),
}

# ============================================================
# 2. PARAMETRES DU PROFILER
# ============================================================

# Valeurs considérées comme pseudo-nulles.
# ATTENTION :
# Nous ne modifions pas les données.
# Elles sont seulement comptabilisées comme "null-like".
NULL_LIKE_VALUES = {
    "",
    " ",
    "na",
    "n/a",
    "nan",
    "null",
    "none",
    "unknown",
    "undefined",
    "not available",
    "not_available",
    "-",
}

NULL_IP_VALUES = {
    "0.0.0.0",
    "::",
    "::0",
    "0:0:0:0:0:0:0:0",
}


# ------------------------------------------------------------
# Seuils indicatifs
# ------------------------------------------------------------

HIGH_NULL_THRESHOLD = 0.90
VERY_HIGH_NULL_THRESHOLD = 0.95

LOW_CARDINALITY_RATIO = 0.01

RARE_CATEGORY_THRESHOLD = 0.001  # 0.1 %

HIGH_CORRELATION_THRESHOLD = 0.90

SKEW_THRESHOLD = 1.0

OUTLIER_IQR_FACTOR = 1.5

PORT_MIN = 0
PORT_MAX = 65535

MAX_NULL_CORRELATION_COLUMNS = 50


# ============================================================
# 3. COLONNES CONNUES / SEMANTIQUES
# ============================================================

# Ces listes ne prétendent pas remplacer la documentation Fortinet.
# Elles servent à donner au profiler un rôle initial.
#
# La décision finale doit être validée après observation des données
# et de la documentation FortiOS.

TIME_COLUMNS = {
    "itime",
    "date",
    "time",
    "eventtime",
    "tz",
}

IDENTIFIER_COLUMNS = {
    "id",
    "sessionid",
    "session_id",
    "incidentserialno",
    "serial",
    "serialno",
    "devid",
    "devname",
    "bid",
    "dvid",
    "epid",
    "euid",
    "dsteuid",
    "dstepid",
    "dstuuid",
    "srcuuid",
    "poluuid",
    "tunnelid",
    "logid",
    "logver",
    "identifier",
}

NETWORK_ID_COLUMNS = {
    "srcip",
    "dstip",
    "srcmac",
    "dstmac",
    "mastersrcmac",
    "masterdstmac",
    "tranip",
    "transip",
    "locip",
    "remip",
}

PORT_COLUMNS = {
    "srcport",
    "dstport",
    "tranport",
    "transport",
    "remport",
    "locport",
    "psrcport",
    "pdstport",
}

NUMERIC_BEHAVIOR_COLUMNS = {
    "duration",
    "durationdelta",
    "sentbyte",
    "rcvdbyte",
    "sentpkt",
    "rcvdpkt",
    "sentdelta",
    "rcvddelta",
    "sentpktdelta",
    "rcvdpktdelta",
    "count",
    "countapp",
    "countssl",
    "threatcnts",
    "threatlvls",
    "threatwgts",
    "crscore",
}

CATEGORICAL_COLUMNS = {
    "action",
    "type",
    "subtype",
    "proto",
    "service",
    "app",
    "appcat",
    "appid",
    "applist",
    "apprisk",
    "policyid",
    "policyname",
    "policytype",
    "profile",
    "srcintf",
    "srcintfrole",
    "dstintf",
    "dstintfrole",
    "srcfamily",
    "dstfamily",
    "srccountry",
    "dstcountry",
    "devtype",
    "dstdevtype",
    "srcserver",
    "dstserver",
    "srcswversion",
    "dstswversion",
    "srchwversion",
    "dsthwversion",
    "vpntype",
    "trandisp",
    "eventtype",
    "eventsubtype",
    "level",
    "severity",
    "threatlevel",
    "threattype",
    "role",
    "status",
    "result",
    "mode",
    "stage",
    "group",
    "tunneltype",
    "espauth",
    "esptransform",
    "authalgo",
    "cipher",
    "kxproto",
    "tlsver",
    "eventtype",
    "httpmethod",
    "direction",
    "utmaction",
    "appact",
    "sslaction",
}

TEXT_COLUMNS = {
    "msg",
    "url",
    "hostname",
    "sni",
    "agent",
    "cookies",
    "attack",
    "attackid",
    "cve",
    "ref",
    "referralurl",
    "forwardedfor",
    "trueclntip",
    "scertcname",
    "scertissuer",
    "peer_notif",
    "reason",
    "threats",
    "threattyps",
    "threatwgts",
    "threatlvls",
}


# ============================================================
# 4. DATA LEAKAGE
# ============================================================

# Cette liste est volontairement explicite.
#
# Ces champs sont potentiellement issus de mécanismes de sécurité
# natifs FortiGate ou décrivent directement une détection de menace.
#
# Ils ne doivent PAS être injectés aveuglément dans Isolation Forest.
#
# Ils peuvent être conservés pour analyse / évaluation.
#
# IMPORTANT :
# La liste devra être validée avec la documentation FortiOS
# et le comportement réel des données.

SECURITY_DETECTION_COLUMNS = {
    # Traffic
    "craction",
    "crlevel",
    "crscore",
    "threatcnts",
    "threatlvls",
    "threats",
    "threattyps",
    "threatwgts",
    "utmaction",

    # IPS
    "attack",
    "attackid",
    "cve",
    "incidentserialno",
    "severity",
    "threat",
    "threatlevel",
    "threattype",

    # Application / UTM
    "appact",
    "sslaction",

    # Certains champs doivent être inspectés avant décision définitive.
    # Ils ne sont pas automatiquement classés leakage ici.
}


# ============================================================
# 5. OUTILS GENERAUX
# ============================================================

def normalize_column_name(column):
    """
    Normalise légèrement le nom d'une colonne uniquement pour
    les comparaisons internes.

    Le nom original est conservé dans les sorties.
    """
    return str(column).strip().lower()


def safe_ratio(a, b):
    if b in (0, None) or pd.isna(b):
        return np.nan
    return a / b


def format_bytes(n_bytes):
    if n_bytes is None or pd.isna(n_bytes):
        return "N/A"

    n_bytes = float(n_bytes)

    units = ["B", "KB", "MB", "GB", "TB"]

    for unit in units:
        if abs(n_bytes) < 1024:
            return f"{n_bytes:.2f} {unit}"
        n_bytes /= 1024

    return f"{n_bytes:.2f} PB"


def is_string_like(series):
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or pd.api.types.is_categorical_dtype(series)
    )


def is_numeric(series):
    return pd.api.types.is_numeric_dtype(series)


def clean_for_analysis(series):
    """
    Crée une série de travail sans modifier le dataframe original.
    """
    s = series.copy()

    if is_string_like(s):
        s = s.astype("string").str.strip()

        lower = s.str.lower()

        null_mask = (
            s.isna()
            | lower.isin(NULL_LIKE_VALUES)
        )

        s = s.mask(null_mask)

    return s


def count_null_like(series):
    """
    Compte :
    - vrais NaN
    - chaînes vides
    - N/A
    - unknown, etc.
    """
    if is_string_like(series):
        s = series.astype("string").str.strip()
        lower = s.str.lower()

        mask = (
            s.isna()
            | lower.isin(NULL_LIKE_VALUES)
        )

        return int(mask.sum())

    return int(series.isna().sum())


def unique_non_null(series):
    s = clean_for_analysis(series)
    return int(s.dropna().nunique())


# ============================================================
# 6. INFERENCE DU TYPE SEMANTIQUE
# ============================================================

def infer_semantic_type(column_name, series):
    """
    Donne un type sémantique initial.
    """

    col = normalize_column_name(column_name)

    if col in TIME_COLUMNS:
        return "time"

    if col in NETWORK_ID_COLUMNS:
        return "network_identifier"

    if col in PORT_COLUMNS:
        return "port"

    if col in SECURITY_DETECTION_COLUMNS:
        return "security_detection_output"

    if col in IDENTIFIER_COLUMNS:
        return "identifier"

    if col in NUMERIC_BEHAVIOR_COLUMNS:
        return "numeric_behavior"

    if col in CATEGORICAL_COLUMNS:
        return "categorical"

    if col in TEXT_COLUMNS:
        return "text"

    if is_numeric(series):
        return "numeric_unknown"

    if is_string_like(series):
        return "categorical_or_text"

    return "unknown"


# ============================================================
# 7. INFERENCE DU ROLE
# ============================================================

def infer_initial_role(column_name, semantic_type):
    col = normalize_column_name(column_name)

    if semantic_type == "time":
        return "time"

    if semantic_type == "network_identifier":
        return "grouping_key"

    if semantic_type == "port":
        return "behavioral_feature"

    if semantic_type == "security_detection_output":
        return "security_detection_output"

    if semantic_type == "identifier":
        return "identifier"

    if semantic_type == "numeric_behavior":
        return "behavioral_feature"

    if semantic_type == "categorical":
        return "categorical_feature"

    if semantic_type == "text":
        return "text_feature_candidate"

    if semantic_type == "numeric_unknown":
        return "numeric_feature_candidate"

    if semantic_type == "categorical_or_text":
        return "categorical_or_text_candidate"

    return "unknown"


# ============================================================
# 8. IP ANALYSIS
# ============================================================

def analyze_ip_series(series):
    """
    Analyse une colonne IP sans convertir l'IP en valeur numérique
    destinée au modèle.
    """

    s = clean_for_analysis(series)

    # Exclusion des valeurs null-like et 0.0.0.0
    s_nonnull = s.dropna().astype(str).str.strip()

    if len(s_nonnull) == 0:
        return {
            "ip_valid_count": 0,
            "ip_invalid_count": 0,
            "private_ip_count": 0,
            "public_ip_count": 0,
            "private_ip_pct": np.nan,
            "public_ip_pct": np.nan,
        }

    try:
        import ipaddress

        valid = 0
        invalid = 0
        private = 0
        public = 0

        for value in s_nonnull:

            if value in NULL_IP_VALUES:
                continue

            try:
                ip = ipaddress.ip_address(value)
                valid += 1

                if ip.is_private:
                    private += 1
                else:
                    public += 1

            except ValueError:
                invalid += 1

        denominator = private + public

        return {
            "ip_valid_count": valid,
            "ip_invalid_count": invalid,
            "private_ip_count": private,
            "public_ip_count": public,
            "private_ip_pct": safe_ratio(private, denominator) * 100,
            "public_ip_pct": safe_ratio(public, denominator) * 100,
        }

    except Exception:
        return {
            "ip_valid_count": np.nan,
            "ip_invalid_count": np.nan,
            "private_ip_count": np.nan,
            "public_ip_count": np.nan,
            "private_ip_pct": np.nan,
            "public_ip_pct": np.nan,
        }


# ============================================================
# 9. NUMERIC ANALYSIS
# ============================================================

def numeric_statistics(series):
    """
    Statistiques numériques.
    """

    result = {
        "min": np.nan,
        "max": np.nan,
        "mean": np.nan,
        "median": np.nan,
        "std": np.nan,
        "q1": np.nan,
        "q3": np.nan,
        "iqr": np.nan,
        "coefficient_variation": np.nan,
        "skewness": np.nan,
        "kurtosis": np.nan,
        "zero_count": np.nan,
        "negative_count": np.nan,
        "outlier_count_iqr": np.nan,
        "outlier_pct_iqr": np.nan,
    }

    numeric = pd.to_numeric(series, errors="coerce").dropna()

    if numeric.empty:
        return result

    result["min"] = numeric.min()
    result["max"] = numeric.max()
    result["mean"] = numeric.mean()
    result["median"] = numeric.median()
    result["std"] = numeric.std()
    result["q1"] = numeric.quantile(0.25)
    result["q3"] = numeric.quantile(0.75)

    result["iqr"] = result["q3"] - result["q1"]

    if result["mean"] != 0:
        result["coefficient_variation"] = (
            result["std"] / abs(result["mean"])
        )

    result["zero_count"] = int((numeric == 0).sum())
    result["negative_count"] = int((numeric < 0).sum())

    if SCIPY_AVAILABLE and len(numeric) >= 3:
        result["skewness"] = float(skew(numeric, bias=False))

        if len(numeric) >= 4:
            result["kurtosis"] = float(
                kurtosis(numeric, bias=False)
            )

    lower = result["q1"] - OUTLIER_IQR_FACTOR * result["iqr"]
    upper = result["q3"] + OUTLIER_IQR_FACTOR * result["iqr"]

    outlier_mask = (
        (numeric < lower)
        | (numeric > upper)
    )

    result["outlier_count_iqr"] = int(outlier_mask.sum())

    result["outlier_pct_iqr"] = (
        100 * result["outlier_count_iqr"] / len(numeric)
    )

    return result


# ============================================================
# 10. CATEGORICAL ANALYSIS
# ============================================================

def categorical_statistics(series, top_n=20):

    s = clean_for_analysis(series).dropna().astype(str)

    result = {
        "top_values": [],
        "rare_category_count": np.nan,
    }

    if s.empty:
        return result

    counts = s.value_counts(dropna=False)

    total = len(s)

    top = []

    for value, count in counts.head(top_n).items():
        top.append({
            "value": str(value),
            "count": int(count),
            "percentage": float(100 * count / total),
        })

    result["top_values"] = top

    proportions = counts / total

    result["rare_category_count"] = int(
        (proportions < RARE_CATEGORY_THRESHOLD).sum()
    )

    return result


# ============================================================
# 11. COLUMN PROFILING
# ============================================================

def profile_column(column_name, series, dataset_name):

    semantic_type = infer_semantic_type(
        column_name,
        series
    )

    initial_role = infer_initial_role(
        column_name,
        semantic_type
    )

    null_count = count_null_like(series)

    n_rows = len(series)

    null_pct = safe_ratio(
        null_count,
        n_rows
    ) * 100

    cleaned = clean_for_analysis(series)

    n_unique = unique_non_null(series)

    unique_ratio = safe_ratio(
        n_unique,
        max(n_rows - null_count, 1)
    )

    constant = n_unique <= 1

    value_counts = cleaned.dropna().value_counts()

    if not value_counts.empty:
        top_value = str(value_counts.index[0])
        top_count = int(value_counts.iloc[0])
        top_pct = 100 * top_count / max(len(cleaned.dropna()), 1)
    else:
        top_value = None
        top_count = 0
        top_pct = np.nan

    row = {
        "dataset": dataset_name,
        "column": column_name,
        "pandas_dtype": str(series.dtype),
        "semantic_type": semantic_type,
        "initial_role": initial_role,

        "n_rows": n_rows,

        "null_count": null_count,
        "null_pct": null_pct,

        "n_unique": n_unique,
        "unique_ratio": unique_ratio,

        "constant": constant,

        "top_value": top_value,
        "top_count": top_count,
        "top_pct": top_pct,

        # Numeric fields
        "min": np.nan,
        "max": np.nan,
        "mean": np.nan,
        "median": np.nan,
        "std": np.nan,
        "q1": np.nan,
        "q3": np.nan,
        "iqr": np.nan,
        "coefficient_variation": np.nan,
        "skewness": np.nan,
        "kurtosis": np.nan,
        "zero_count": np.nan,
        "negative_count": np.nan,
        "outlier_count_iqr": np.nan,
        "outlier_pct_iqr": np.nan,

        # Categorical
        "rare_category_count": np.nan,
        "top_values_json": "",

        # IP
        "ip_valid_count": np.nan,
        "ip_invalid_count": np.nan,
        "private_ip_count": np.nan,
        "public_ip_count": np.nan,
        "private_ip_pct": np.nan,
        "public_ip_pct": np.nan,

        # Recommendation
        "decision": "",
        "decision_reason": "",
        "transformation": "",
        "leakage_flag": False,
        "evaluation_flag": False,
    }

    # --------------------------------------------------------
    # Numeric
    # --------------------------------------------------------

    if (
        is_numeric(series)
        or semantic_type in {
            "numeric_behavior",
            "port",
            "numeric_unknown"
        }
    ):

        stats = numeric_statistics(series)

        for key, value in stats.items():
            row[key] = value

    # --------------------------------------------------------
    # Categorical
    # --------------------------------------------------------

    if (
        is_string_like(series)
        or semantic_type in {
            "categorical",
            "categorical_or_text"
        }
    ):

        stats = categorical_statistics(series)

        row["rare_category_count"] = (
            stats["rare_category_count"]
        )

        try:
            row["top_values_json"] = json.dumps(
                stats["top_values"],
                ensure_ascii=False
            )
        except Exception:
            row["top_values_json"] = str(
                stats["top_values"]
            )

    # --------------------------------------------------------
    # IP
    # --------------------------------------------------------

    if semantic_type == "network_identifier":

        ip_stats = analyze_ip_series(series)

        row.update(ip_stats)

    # --------------------------------------------------------
    # Leakage
    # --------------------------------------------------------

    normalized = normalize_column_name(column_name)

    if normalized in SECURITY_DETECTION_COLUMNS:
        row["leakage_flag"] = True
        row["evaluation_flag"] = True

    return row


# ============================================================
# 12. DECISION ENGINE
# ============================================================

def decide_column(row):

    col = normalize_column_name(row["column"])

    semantic_type = row["semantic_type"]

    null_pct = row["null_pct"]

    n_unique = row["n_unique"]

    unique_ratio = row["unique_ratio"]

    constant = row["constant"]

    skewness = row["skewness"]

    leakage = row["leakage_flag"]

    # --------------------------------------------------------
    # 1. Security detection / leakage
    # --------------------------------------------------------

    if leakage:

        return (
            "EVALUATION_ONLY",
            "Champ potentiellement produit par ou directement lié "
            "à un mécanisme natif de détection/sécurité FortiGate.",
            "",
        )

    # --------------------------------------------------------
    # 2. Constant
    # --------------------------------------------------------

    if constant:

        return (
            "EXCLUDE",
            "Colonne constante : aucune information discriminante "
            "dans le dataset.",
            "",
        )

    # --------------------------------------------------------
    # 3. Excessive missing values
    # --------------------------------------------------------

    if null_pct >= VERY_HIGH_NULL_THRESHOLD * 100:

        return (
            "REVIEW",
            "Plus de 95% de valeurs manquantes. "
            "Vérifier si le champ est spécifique à un sous-type.",
            "",
        )

    if null_pct >= HIGH_NULL_THRESHOLD * 100:

        return (
            "REVIEW",
            "Plus de 90% de valeurs manquantes. "
            "Une exclusion est probable sauf justification métier.",
            "",
        )

    # --------------------------------------------------------
    # 4. Time
    # --------------------------------------------------------

    if semantic_type == "time":

        if col in {"eventtime", "itime"}:
            return (
                "TRANSFORM",
                "Variable temporelle à utiliser pour construire "
                "les fenêtres temporelles et les variables temporelles.",
                "datetime / temporal aggregation",
            )

        return (
            "TRANSFORM",
            "Variable temporelle à transformer avant utilisation.",
            "temporal features",
        )

    # --------------------------------------------------------
    # 5. Network identifiers
    # --------------------------------------------------------

    if semantic_type == "network_identifier":

        return (
            "KEY",
            "Identifiant réseau utilisé pour regrouper les événements "
            "et construire des statistiques comportementales. "
            "Ne pas encoder naïvement comme valeur numérique.",
            "grouping / aggregation",
        )

    # --------------------------------------------------------
    # 6. Generic identifiers
    # --------------------------------------------------------

    if semantic_type == "identifier":

        if unique_ratio >= 0.90:

            return (
                "EXCLUDE",
                "Identifiant à très forte cardinalité : "
                "ne décrit pas directement un comportement.",
                "",
            )

        return (
            "KEY",
            "Identifiant utile pour traçabilité ou rapprochement, "
            "mais pas nécessairement comme feature ML.",
            "identifier / join key",
        )

    # --------------------------------------------------------
    # 7. Ports
    # --------------------------------------------------------

    if semantic_type == "port":

        return (
            "TRANSFORM",
            "Port réseau utile mais pouvant être transformé "
            "en statistiques comportementales ou catégories.",
            "numeric validation / categorical or aggregation",
        )

    # --------------------------------------------------------
    # 8. Numeric
    # --------------------------------------------------------

    if semantic_type in {
        "numeric_behavior",
        "numeric_unknown"
    }:

        if pd.notna(skewness) and abs(skewness) > SKEW_THRESHOLD:

            return (
                "TRANSFORM",
                "Variable numérique fortement asymétrique : "
                "candidate à une transformation logarithmique.",
                "log1p candidate",
            )

        return (
            "KEEP",
            "Variable numérique potentiellement comportementale.",
            "",
        )

    # --------------------------------------------------------
    # 9. Categorical
    # --------------------------------------------------------

    if semantic_type == "categorical":

        if unique_ratio > 0.50:

            return (
                "REVIEW",
                "Variable catégorielle à forte cardinalité : "
                "un encodage naïf peut produire trop de dimensions.",
                "targeted encoding / aggregation / review",
            )

        return (
            "ENCODE",
            "Variable catégorielle potentiellement utile "
            "après encodage ou agrégation.",
            "categorical encoding",
        )

    # --------------------------------------------------------
    # 10. Text
    # --------------------------------------------------------

    if semantic_type == "text":

        return (
            "EXCLUDE",
            "Champ textuel libre. Son utilisation demanderait "
            "une méthodologie NLP/embedding séparée.",
            "",
        )

    # --------------------------------------------------------
    # 11. Unknown categorical/text
    # --------------------------------------------------------

    if semantic_type == "categorical_or_text":

        if unique_ratio >= 0.90:

            return (
                "EXCLUDE",
                "Très forte cardinalité : probablement identifiant "
                "ou texte libre.",
                "",
            )

        return (
            "REVIEW",
            "Type sémantique ambigu : inspection nécessaire.",
            "",
        )

    return (
        "REVIEW",
        "Type ou rôle non déterminé automatiquement.",
        "",
    )


def apply_decisions(profile_df):

    decisions = profile_df.apply(
        decide_column,
        axis=1
    )

    profile_df[
        [
            "decision",
            "decision_reason",
            "transformation"
        ]
    ] = pd.DataFrame(
        decisions.tolist(),
        index=profile_df.index
    )

    return profile_df


# ============================================================
# 13. TEMPORAL ANALYSIS
# ============================================================

def infer_eventtime(series):

    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    numeric_nonnull = numeric.dropna()

    if numeric_nonnull.empty:
        return pd.to_datetime(
            series,
            errors="coerce"
        )

    median_value = numeric_nonnull.median()

    # Approximation de l'unité à partir du nombre de chiffres.
    #
    # secondes      ~ 1e9
    # millisecondes ~ 1e12
    # microsecondes ~ 1e15
    # nanosecondes ~ 1e18

    if median_value > 1e17:
        unit = "ns"
    elif median_value > 1e14:
        unit = "us"
    elif median_value > 1e11:
        unit = "ms"
    else:
        unit = "s"

    return pd.to_datetime(
        numeric,
        unit=unit,
        errors="coerce",
        utc=True
    )


def temporal_analysis(df):

    result = {
        "rows": len(df),
        "eventtime_present": False,
        "eventtime_min": None,
        "eventtime_max": None,
        "duration_days": np.nan,
        "duration_hours": np.nan,
        "time_unit_inferred": None,
        "hourly_counts": pd.DataFrame(),
        "daily_counts": pd.DataFrame(),
    }

    if "eventtime" not in df.columns:
        return result

    result["eventtime_present"] = True

    event_dt = infer_eventtime(df["eventtime"])

    valid = event_dt.dropna()

    if valid.empty:
        return result

    result["eventtime_min"] = valid.min()
    result["eventtime_max"] = valid.max()

    delta = (
        result["eventtime_max"]
        - result["eventtime_min"]
    )

    result["duration_days"] = (
        delta.total_seconds() / 86400
    )

    result["duration_hours"] = (
        delta.total_seconds() / 3600
    )

    # --------------------------------------------------------
    # Hourly volume
    # --------------------------------------------------------

    hourly = (
        valid.dt.floor("h")
        .value_counts()
        .sort_index()
        .rename("count")
        .reset_index()
    )

    hourly.columns = [
        "datetime",
        "count"
    ]

    result["hourly_counts"] = hourly

    # --------------------------------------------------------
    # Daily volume
    # --------------------------------------------------------

    daily = (
        valid.dt.floor("D")
        .value_counts()
        .sort_index()
        .rename("count")
        .reset_index()
    )

    daily.columns = [
        "date",
        "count"
    ]

    result["daily_counts"] = daily

    return result


# ============================================================
# 14. DUPLICATES
# ============================================================

def duplicate_analysis(df):

    result = {
        "exact_duplicate_count": int(
            df.duplicated(keep=False).sum()
        ),
        "exact_duplicate_rows_removed_if_dedup": int(
            df.duplicated(keep="first").sum()
        ),
    }

    natural_keys = [
        ["sessionid", "eventtime"],
        ["srcip", "dstip", "srcport", "dstport", "eventtime"],
        ["srcip", "dstip", "eventtime"],
    ]

    for i, keys in enumerate(natural_keys, start=1):

        available = [
            c for c in keys
            if c in df.columns
        ]

        if len(available) >= 2:

            duplicates = df.duplicated(
                subset=available,
                keep=False
            )

            result[
                f"natural_key_{i}_columns"
            ] = ",".join(available)

            result[
                f"natural_key_{i}_duplicate_count"
            ] = int(duplicates.sum())

        else:

            result[
                f"natural_key_{i}_columns"
            ] = ""

            result[
                f"natural_key_{i}_duplicate_count"
            ] = np.nan

    return result


# ============================================================
# 15. DISTRIBUTIONS OF IMPORTANT COLUMNS
# ============================================================

def distribution_analysis(df):

    important_columns = [
        "type",
        "subtype",
        "logid",
        "action",
        "level",
        "result",
        "status",
        "proto",
        "service",
        "appcat",
        "apprisk",
    ]

    rows = []

    for col in important_columns:

        if col not in df.columns:
            continue

        s = clean_for_analysis(df[col]).dropna()

        if s.empty:
            continue

        counts = s.value_counts()

        for value, count in counts.head(30).items():

            rows.append({
                "column": col,
                "value": str(value),
                "count": int(count),
                "percentage": 100 * count / len(s),
            })

    return pd.DataFrame(rows)


# ============================================================
# 16. DEVID / VD / TZ
# ============================================================

def metadata_analysis(df):

    rows = []

    for col in ["devid", "vd", "tz"]:

        if col not in df.columns:
            continue

        s = clean_for_analysis(df[col]).dropna()

        rows.append({
            "column": col,
            "n_unique": int(s.nunique()),
            "values": " | ".join(
                map(str, s.value_counts().head(20).index)
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 17. NUMERIC CORRELATION
# ============================================================

def correlation_analysis(df):

    numeric_df = df.select_dtypes(
        include=[np.number]
    ).copy()

    if numeric_df.shape[1] < 2:
        return pd.DataFrame(), pd.DataFrame()

    corr = numeric_df.corr(
        method="pearson"
    )

    rows = []

    columns = list(corr.columns)

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            c1 = columns[i]
            c2 = columns[j]

            value = corr.loc[c1, c2]

            if pd.notna(value) and abs(value) >= HIGH_CORRELATION_THRESHOLD:

                rows.append({
                    "column_1": c1,
                    "column_2": c2,
                    "correlation": value,
                    "absolute_correlation": abs(value),
                    "recommendation": (
                        "REVIEW_REDUNDANCY"
                    ),
                })

    high_corr = pd.DataFrame(rows)

    return corr, high_corr


# ============================================================
# 18. POTENTIAL COLUMN DEPENDENCIES
# ============================================================

def dependency_analysis(df):

    candidate_pairs = [
        ("dstport", "service"),
        ("srcintf", "srcintfrole"),
        ("dstintf", "dstintfrole"),
        ("app", "appid"),
        ("app", "appcat"),
        ("policyid", "policyname"),
        ("srcip", "srccountry"),
        ("dstip", "dstcountry"),
    ]

    rows = []

    for col1, col2 in candidate_pairs:

        if col1 not in df.columns:
            continue

        if col2 not in df.columns:
            continue

        tmp = df[
            [col1, col2]
        ].copy()

        tmp[col1] = clean_for_analysis(
            tmp[col1]
        )

        tmp[col2] = clean_for_analysis(
            tmp[col2]
        )

        tmp = tmp.dropna()

        if tmp.empty:
            continue

        # Mesure simple :
        # pour chaque valeur de col1, combien de valeurs
        # différentes de col2 ?
        mapping = (
            tmp.groupby(col1)[col2]
            .nunique()
        )

        deterministic_ratio = (
            (mapping <= 1).mean()
        )

        rows.append({
            "column_1": col1,
            "column_2": col2,
            "rows_used": len(tmp),
            "deterministic_mapping_ratio": deterministic_ratio,
            "interpretation": (
                "POTENTIAL_DEPENDENCY"
                if deterministic_ratio >= 0.95
                else "NO_STRONG_DETERMINISM"
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 19. NULL CORRELATIONS
# ============================================================

def null_correlation_analysis(
    df,
    max_columns=MAX_NULL_CORRELATION_COLUMNS
):

    columns = list(df.columns)

    if len(columns) > max_columns:

        # Priorité aux colonnes les plus problématiques
        null_rates = {
            col: count_null_like(df[col]) / max(len(df), 1)
            for col in columns
        }

        columns = sorted(
            columns,
            key=lambda x: null_rates[x],
            reverse=True
        )[:max_columns]

    null_matrix = pd.DataFrame(index=df.index)

    for col in columns:

        null_matrix[col] = (
            df[col].isna()
            |
            (
                df[col]
                .astype("string")
                .str.strip()
                .str.lower()
                .isin(NULL_LIKE_VALUES)
            )
        ).astype(int)

    corr = null_matrix.corr()

    rows = []

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            c1 = columns[i]
            c2 = columns[j]

            value = corr.loc[c1, c2]

            if pd.notna(value) and abs(value) >= 0.90:

                rows.append({
                    "column_1": c1,
                    "column_2": c2,
                    "null_correlation": value,
                })

    return pd.DataFrame(rows)


# ============================================================
# 20. QUALITY / COHERENCE
# ============================================================

def quality_checks(df):

    rows = []

    # --------------------------------------------------------
    # Port values
    # --------------------------------------------------------

    for col in PORT_COLUMNS:

        if col not in df.columns:
            continue

        numeric = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        invalid = (
            numeric.notna()
            &
            (
                (numeric < PORT_MIN)
                |
                (numeric > PORT_MAX)
            )
        )

        rows.append({
            "column": col,
            "check": "port_range",
            "invalid_count": int(invalid.sum()),
            "description": "Port outside 0-65535",
        })

    # --------------------------------------------------------
    # Negative byte / packet / duration values
    # --------------------------------------------------------

    non_negative_columns = {
        "sentbyte",
        "rcvdbyte",
        "sentpkt",
        "rcvdpkt",
        "duration",
        "durationdelta",
        "sentdelta",
        "rcvddelta",
        "sentpktdelta",
        "rcvdpktdelta",
    }

    for col in non_negative_columns:

        if col not in df.columns:
            continue

        numeric = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        invalid = numeric < 0

        rows.append({
            "column": col,
            "check": "negative_value",
            "invalid_count": int(invalid.sum()),
            "description": "Negative value where non-negative expected",
        })

    # --------------------------------------------------------
    # Eventtime
    # --------------------------------------------------------

    if "eventtime" in df.columns:

        dt = infer_eventtime(
            df["eventtime"]
        )

        future = (
            dt > pd.Timestamp.now(tz="UTC")
        )

        rows.append({
            "column": "eventtime",
            "check": "future_timestamp",
            "invalid_count": int(future.sum()),
            "description": "Event timestamp in the future",
        })

    return pd.DataFrame(rows)


# ============================================================
# 21. DATE + TIME CONSISTENCY
# ============================================================

def datetime_consistency(df):

    rows = []

    if not {"date", "time"}.issubset(df.columns):
        return pd.DataFrame()

    combined = (
        df["date"].astype("string").str.strip()
        + " "
        + df["time"].astype("string").str.strip()
    )

    parsed = pd.to_datetime(
        combined,
        errors="coerce",
        utc=True
    )

    if "eventtime" in df.columns:

        event_dt = infer_eventtime(
            df["eventtime"]
        )

        valid = (
            parsed.notna()
            &
            event_dt.notna()
        )

        if valid.any():

            diff_seconds = (
                event_dt[valid] - parsed[valid]
            ).dt.total_seconds().abs()

            rows.append({
                "comparison": "eventtime_vs_date_time",
                "rows_compared": int(valid.sum()),
                "median_difference_seconds": float(
                    diff_seconds.median()
                ),
                "max_difference_seconds": float(
                    diff_seconds.max()
                ),
                "description": (
                    "Difference between eventtime and date+time. "
                    "Timezone interpretation must be reviewed."
                ),
            })

    return pd.DataFrame(rows)


# ============================================================
# 22. DELTA ANALYSIS
# ============================================================

def delta_analysis(df):

    rows = []

    delta_columns = [
        c for c in df.columns
        if normalize_column_name(c).endswith("delta")
    ]

    for col in delta_columns:

        s = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        valid = s.dropna()

        rows.append({
            "column": col,
            "filled_count": int(valid.size),
            "filled_pct": (
                100 * valid.size / max(len(df), 1)
            ),
            "median": (
                valid.median()
                if not valid.empty
                else np.nan
            ),
            "mean": (
                valid.mean()
                if not valid.empty
                else np.nan
            ),
            "description": (
                "Delta field. Verify whether it represents "
                "session-update increments before aggregation "
                "to avoid double counting."
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# 23. LOAD DATASETS
# ============================================================

def load_dataset(name, path):

    if not path.exists():

        print(
            f"[WARNING] Dataset not found: {path}"
        )

        return None

    print(
        f"[LOAD] {name}: {path}"
    )

    try:

        df = pd.read_parquet(path)

        print(
            f"       Rows={len(df):,} "
            f"Columns={len(df.columns)}"
        )

        return df

    except Exception as e:

        print(
            f"[ERROR] Cannot read {path}: {e}"
        )

        return None


# ============================================================
# 24. DATASET PROFILE
# ============================================================

def profile_dataset(name, df):

    print()
    print("=" * 80)
    print(f"DATASET: {name}")
    print("=" * 80)

    # --------------------------------------------------------
    # General
    # --------------------------------------------------------

    memory_usage = (
        df.memory_usage(
            deep=True
        ).sum()
    )

    temporal = temporal_analysis(df)

    duplicates = duplicate_analysis(df)

    dataset_summary = {
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
        "memory_bytes": memory_usage,
        "memory_human": format_bytes(memory_usage),

        "eventtime_present": temporal[
            "eventtime_present"
        ],

        "eventtime_min": temporal[
            "eventtime_min"
        ],

        "eventtime_max": temporal[
            "eventtime_max"
        ],

        "duration_days": temporal[
            "duration_days"
        ],

        "duration_hours": temporal[
            "duration_hours"
        ],

        **duplicates,
    }

    # --------------------------------------------------------
    # Column profiles
    # --------------------------------------------------------

    column_rows = []

    for column in df.columns:

        try:

            row = profile_column(
                column,
                df[column],
                name
            )

            column_rows.append(row)

        except Exception as e:

            print(
                f"[WARNING] Column profiling failed "
                f"for {column}: {e}"
            )

    profile_df = pd.DataFrame(
        column_rows
    )

    profile_df = apply_decisions(
        profile_df
    )

    # --------------------------------------------------------
    # Distributions
    # --------------------------------------------------------

    distributions = distribution_analysis(
        df
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = metadata_analysis(
        df
    )

    # --------------------------------------------------------
    # Correlations
    # --------------------------------------------------------

    corr_matrix, high_corr = (
        correlation_analysis(df)
    )

    # --------------------------------------------------------
    # Dependencies
    # --------------------------------------------------------

    dependencies = dependency_analysis(
        df
    )

    # --------------------------------------------------------
    # Null correlations
    # --------------------------------------------------------

    null_corr = null_correlation_analysis(
        df
    )

    # --------------------------------------------------------
    # Quality
    # --------------------------------------------------------

    quality = quality_checks(df)

    # --------------------------------------------------------
    # Datetime consistency
    # --------------------------------------------------------

    datetime_check = datetime_consistency(
        df
    )

    # --------------------------------------------------------
    # Delta
    # --------------------------------------------------------

    deltas = delta_analysis(
        df
    )

    return {
        "summary": dataset_summary,
        "profile": profile_df,
        "distributions": distributions,
        "metadata": metadata,
        "correlation": corr_matrix,
        "high_correlation": high_corr,
        "dependencies": dependencies,
        "null_correlation": null_corr,
        "quality": quality,
        "datetime": datetime_check,
        "deltas": deltas,
        "temporal": temporal,
    }


# ============================================================
# 25. SAVE DATASET REPORT
# ============================================================

def save_dataset_results(name, result):

    safe_name = name.lower()

    dataset_dir = (
        OUTPUT_DIR / safe_name
    )

    dataset_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    pd.DataFrame(
        [result["summary"]]
    ).to_csv(
        dataset_dir / "dataset_summary.csv",
        index=False
    )

    # --------------------------------------------------------
    # Column profile
    # --------------------------------------------------------

    result["profile"].to_csv(
        dataset_dir / "column_profile.csv",
        index=False
    )

    # --------------------------------------------------------
    # Distributions
    # --------------------------------------------------------

    result["distributions"].to_csv(
        dataset_dir / "distributions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    result["metadata"].to_csv(
        dataset_dir / "metadata.csv",
        index=False
    )

    # --------------------------------------------------------
    # Correlation
    # --------------------------------------------------------

    if not result["correlation"].empty:

        result["correlation"].to_csv(
            dataset_dir / "correlation_matrix.csv"
        )

    result["high_correlation"].to_csv(
        dataset_dir / "high_correlation_pairs.csv",
        index=False
    )

    # --------------------------------------------------------
    # Dependencies
    # --------------------------------------------------------

    result["dependencies"].to_csv(
        dataset_dir / "potential_dependencies.csv",
        index=False
    )

    # --------------------------------------------------------
    # Null correlations
    # --------------------------------------------------------

    result["null_correlation"].to_csv(
        dataset_dir / "null_correlations.csv",
        index=False
    )

    # --------------------------------------------------------
    # Quality
    # --------------------------------------------------------

    result["quality"].to_csv(
        dataset_dir / "quality_checks.csv",
        index=False
    )

    # --------------------------------------------------------
    # Datetime
    # --------------------------------------------------------

    result["datetime"].to_csv(
        dataset_dir / "datetime_consistency.csv",
        index=False
    )

    # --------------------------------------------------------
    # Delta
    # --------------------------------------------------------

    result["deltas"].to_csv(
        dataset_dir / "delta_analysis.csv",
        index=False
    )

    # --------------------------------------------------------
    # Hourly
    # --------------------------------------------------------

    temporal = result["temporal"]

    temporal["hourly_counts"].to_csv(
        dataset_dir / "hourly_volume.csv",
        index=False
    )

    temporal["daily_counts"].to_csv(
        dataset_dir / "daily_volume.csv",
        index=False
    )


# ============================================================
# 26. INTER-FILE TEMPORAL OVERLAP
# ============================================================

def interfile_temporal_analysis(results):

    rows = []

    names = list(results.keys())

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            n1 = names[i]
            n2 = names[j]

            t1 = results[n1]["temporal"]
            t2 = results[n2]["temporal"]

            if not t1["eventtime_present"]:
                continue

            if not t2["eventtime_present"]:
                continue

            min1 = t1["eventtime_min"]
            max1 = t1["eventtime_max"]

            min2 = t2["eventtime_min"]
            max2 = t2["eventtime_max"]

            if any(
                x is None
                for x in [min1, max1, min2, max2]
            ):
                continue

            overlap_start = max(
                min1,
                min2
            )

            overlap_end = min(
                max1,
                max2
            )

            if overlap_start <= overlap_end:

                overlap_seconds = (
                    overlap_end
                    - overlap_start
                ).total_seconds()

                overlap_hours = (
                    overlap_seconds / 3600
                )

                overlap = True

            else:

                overlap_hours = 0

                overlap = False

            rows.append({
                "dataset_1": n1,
                "dataset_2": n2,
                "start_1": min1,
                "end_1": max1,
                "start_2": min2,
                "end_2": max2,
                "temporal_overlap": overlap,
                "overlap_hours": overlap_hours,
            })

    return pd.DataFrame(rows)


# ============================================================
# 27. INTER-FILE COMMON KEYS
# ============================================================

def interfile_key_analysis(datasets):

    common_candidates = [
        "srcip",
        "dstip",
        "srcport",
        "dstport",
        "sessionid",
        "policyid",
        "eventtime",
        "proto",
    ]

    rows = []

    names = list(datasets.keys())

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            n1 = names[i]
            n2 = names[j]

            df1 = datasets[n1]
            df2 = datasets[n2]

            for key in common_candidates:

                if key not in df1.columns:
                    continue

                if key not in df2.columns:
                    continue

                s1 = clean_for_analysis(
                    df1[key]
                ).dropna()

                s2 = clean_for_analysis(
                    df2[key]
                ).dropna()

                set1 = set(
                    s1.astype(str)
                )

                set2 = set(
                    s2.astype(str)
                )

                intersection = (
                    set1 & set2
                )

                rows.append({
                    "dataset_1": n1,
                    "dataset_2": n2,
                    "key": key,
                    "unique_1": len(set1),
                    "unique_2": len(set2),
                    "shared_values": len(intersection),
                    "shared_pct_of_dataset_1": (
                        100 * len(intersection)
                        / max(len(set1), 1)
                    ),
                    "shared_pct_of_dataset_2": (
                        100 * len(intersection)
                        / max(len(set2), 1)
                    ),
                })

    return pd.DataFrame(rows)


# ============================================================
# 28. IPS / TRAFFIC ORDER OF MAGNITUDE
# ============================================================

# ============================================================
# 28. IPS / TRAFFIC ORDER OF MAGNITUDE
# ============================================================

def ips_traffic_analysis(datasets):

    rows = []

    # Recherche dynamique des clés contenant "Traffic" et "IPS"
    traffic_keys = [k for k in datasets.keys() if "Traffic" in k]
    ips_keys = [k for k in datasets.keys() if "IPS" in k]

    if not traffic_keys or not ips_keys:
        return pd.DataFrame()

    # Total des lignes pour tous les fichiers de trafic combinés et IPS
    traffic_rows = sum(len(datasets[k]) for k in traffic_keys)
    ips_rows = sum(len(datasets[k]) for k in ips_keys)

    rows.append({
        "traffic_rows": traffic_rows,
        "ips_rows": ips_rows,
        "ips_to_traffic_ratio": (
            ips_rows / max(traffic_rows, 1)
        ),
        "ips_percentage_of_traffic_rows": (
            100 * ips_rows / max(traffic_rows, 1)
        ),
        "interpretation": (
            "Order-of-magnitude reference only. "
            "This is NOT a ground-truth anomaly rate."
        ),
    })

    return pd.DataFrame(rows)


# ============================================================
# 29. FEATURE DECISION MATRIX
# ============================================================

def build_global_decision_matrix(results):

    frames = []

    for dataset_name, result in results.items():

        df = result["profile"].copy()

        frames.append(
            df[
                [
                    "dataset",
                    "column",
                    "pandas_dtype",
                    "semantic_type",
                    "initial_role",
                    "null_pct",
                    "n_unique",
                    "unique_ratio",
                    "constant",
                    "skewness",
                    "kurtosis",
                    "outlier_pct_iqr",
                    "decision",
                    "decision_reason",
                    "transformation",
                    "leakage_flag",
                    "evaluation_flag",
                ]
            ]
        )

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True
    )


# ============================================================
# 30. MARKDOWN REPORT
# ============================================================

def dataframe_to_markdown_safe(df, max_rows=30):

    if df is None or df.empty:
        return "_Aucune donnée disponible._\n"

    display_df = df.head(max_rows).copy()

    try:
        return display_df.to_markdown(
            index=False
        )
    except Exception:

        return (
            "```text\n"
            + display_df.to_string(index=False)
            + "\n```\n"
        )


def generate_markdown_report(
    results,
    global_decisions,
    temporal_overlap,
    key_overlap,
    ips_traffic
):

    path = OUTPUT_DIR / "FORTIGATE_PROFILING_REPORT.md"

    lines = []

    lines.append(
        "# FortiGate Log Profiling Report\n"
    )

    lines.append(
        "## Objectif\n"
    )

    lines.append(
        "Ce rapport décrit les datasets FortiGate fournis "
        "pour préparer la construction d'un dataset de "
        "détection d'anomalies basé sur Isolation Forest.\n"
    )

    lines.append(
        "Les décisions automatiques sont des recommandations "
        "et doivent être validées à partir de la sémantique "
        "FortiOS et du comportement réel des données.\n"
    )

    # --------------------------------------------------------
    # Dataset summary
    # --------------------------------------------------------

    lines.append(
        "## 1. Résumé des fichiers\n"
    )

    summary_rows = []

    for name, result in results.items():

        summary_rows.append(
            result["summary"]
        )

    summary_df = pd.DataFrame(
        summary_rows
    )

    lines.append(
        dataframe_to_markdown_safe(
            summary_df,
            max_rows=20
        )
    )

    # --------------------------------------------------------
    # Decisions
    # --------------------------------------------------------

    lines.append(
        "## 2. Matrice globale de décision\n"
    )

    decision_counts = (
        global_decisions
        .groupby(
            ["dataset", "decision"]
        )
        .size()
        .reset_index(
            name="count"
        )
    )

    lines.append(
        dataframe_to_markdown_safe(
            decision_counts,
            max_rows=100
        )
    )

    # --------------------------------------------------------
    # Leakage
    # --------------------------------------------------------

    lines.append(
        "## 3. Colonnes potentiellement liées à la détection native\n"
    )

    leakage = global_decisions[
        global_decisions["leakage_flag"] == True
    ]

    lines.append(
        dataframe_to_markdown_safe(
            leakage[
                [
                    "dataset",
                    "column",
                    "semantic_type",
                    "decision",
                    "decision_reason",
                ]
            ],
            max_rows=200
        )
    )

    # --------------------------------------------------------
    # Temporal overlap
    # --------------------------------------------------------

    lines.append(
        "## 4. Recouvrement temporel inter-fichiers\n"
    )

    lines.append(
        dataframe_to_markdown_safe(
            temporal_overlap,
            max_rows=100
        )
    )

    # --------------------------------------------------------
    # Key overlap
    # --------------------------------------------------------

    lines.append(
        "## 5. Clés communes inter-fichiers\n"
    )

    lines.append(
        dataframe_to_markdown_safe(
            key_overlap,
            max_rows=200
        )
    )

    # --------------------------------------------------------
    # IPS Traffic
    # --------------------------------------------------------

    lines.append(
        "## 6. IPS / Traffic\n"
    )

    lines.append(
        dataframe_to_markdown_safe(
            ips_traffic,
            max_rows=20
        )
    )

    # --------------------------------------------------------
    # Dataset details
    # --------------------------------------------------------

    for name, result in results.items():

        lines.append(
            f"## 7. Dataset : {name}\n"
        )

        lines.append(
            "### Colonnes proposées comme features comportementales\n"
        )

        behavioral = global_decisions[
            (global_decisions["dataset"] == name)
            &
            (
                global_decisions["decision"].isin(
                    [
                        "KEEP",
                        "TRANSFORM",
                        "ENCODE"
                    ]
                )
            )
        ]

        lines.append(
            dataframe_to_markdown_safe(
                behavioral[
                    [
                        "column",
                        "semantic_type",
                        "decision",
                        "transformation",
                        "decision_reason",
                    ]
                ],
                max_rows=200
            )
        )

        lines.append(
            "### Colonnes proposées comme clés\n"
        )

        keys = global_decisions[
            (global_decisions["dataset"] == name)
            &
            (
                global_decisions["decision"] == "KEY"
            )
        ]

        lines.append(
            dataframe_to_markdown_safe(
                keys[
                    [
                        "column",
                        "semantic_type",
                        "decision_reason",
                    ]
                ],
                max_rows=200
            )
        )

        lines.append(
            "### Colonnes à examiner\n"
        )

        review = global_decisions[
            (global_decisions["dataset"] == name)
            &
            (
                global_decisions["decision"] == "REVIEW"
            )
        ]

        lines.append(
            dataframe_to_markdown_safe(
                review[
                    [
                        "column",
                        "semantic_type",
                        "null_pct",
                        "n_unique",
                        "decision_reason",
                    ]
                ],
                max_rows=200
            )
        )

        lines.append(
            "### Corrélations fortes\n"
        )

        lines.append(
            dataframe_to_markdown_safe(
                result["high_correlation"],
                max_rows=100
            )
        )

        lines.append(
            "### Contrôles qualité\n"
        )

        lines.append(
            dataframe_to_markdown_safe(
                result["quality"],
                max_rows=100
            )
        )

        lines.append(
            "### Champs delta\n"
        )

        lines.append(
            dataframe_to_markdown_safe(
                result["deltas"],
                max_rows=100
            )
        )

    # --------------------------------------------------------
    # Methodological warning
    # --------------------------------------------------------

    lines.append(
        "## 8. Avertissements méthodologiques\n"
    )

    lines.append(
        """
### Isolation Forest

Le profiler ne construit pas encore le dataset final destiné à
Isolation Forest.

Les IP, identifiants, timestamps et autres champs de contexte
peuvent être utilisés pour construire des observations comportementales
par agrégation temporelle.

### IP

Les adresses IP ne doivent pas être converties naïvement en entiers
puis données directement au modèle comme une variable numérique.

Elles sont principalement considérées comme des clés de regroupement
pour construire des caractéristiques comportementales.

### Leakage

Les champs produits directement par des mécanismes natifs de
détection FortiGate ne doivent pas être utilisés aveuglément comme
features du modèle.

Ils peuvent servir à une évaluation ou une comparaison opérationnelle.

### IPS

La quantité de logs IPS par rapport aux logs Traffic donne seulement
un ordre de grandeur.

Elle ne constitue pas automatiquement le taux réel d'anomalies.

### Corrélation

Une corrélation supérieure à 0,9 constitue un signal de redondance
à examiner. Elle ne provoque pas automatiquement la suppression
d'une variable.

### Skewness

Une asymétrie supérieure à |1| signale une variable candidate
à une transformation logarithmique. La transformation finale doit
être validée pendant le preprocessing.

### Nulls

Une colonne avec plus de 90 ou 95% de valeurs manquantes est signalée
pour revue. Elle n'est pas automatiquement supprimée lorsqu'elle peut
être spécifique à un sous-type de log.
"""
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return path


# ============================================================
# 31. MAIN
# ============================================================

def main():

    print()
    print("=" * 80)
    print("FORTIGATE LOG PROFILER")
    print("=" * 80)

    print(
        f"Data directory   : {DATA_DIR}"
    )

    print(
        f"Output directory : {OUTPUT_DIR}"
    )

    print()

    datasets = {}

    results = {}

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    for category_name, file_paths in DATASETS.items():

        if not file_paths:
            print(f"[WARNING] Aucun fichier trouvé pour la catégorie : {category_name}")
            continue

        # On parcourt chaque fichier individuel trouvé pour cette catégorie
        for path in file_paths:
            # Crée un nom unique pour chaque fichier (ex: Traffic_Logs_traffic1)
            dataset_key = f"{category_name}_{path.stem}"

            df = load_dataset(
                dataset_key,
                path
            )

            if df is not None:
                datasets[dataset_key] = df

    if not datasets:

        print(
            "[ERROR] Aucun dataset trouvé."
        )

        print(
            "Vérifie les chemins dans DATASETS."
        )

        return

    # --------------------------------------------------------
    # Profile
    # --------------------------------------------------------

    for name, df in datasets.items():

        result = profile_dataset(
            name,
            df
        )

        results[name] = result

        save_dataset_results(
            name,
            result
        )

    # --------------------------------------------------------
    # Inter-file
    # --------------------------------------------------------

    print()
    print(
        "=" * 80
    )

    print(
        "INTER-FILE ANALYSIS"
    )

    print(
        "=" * 80
    )

    temporal_overlap = (
        interfile_temporal_analysis(
            results
        )
    )

    key_overlap = (
        interfile_key_analysis(
            datasets
        )
    )

    ips_traffic = (
        ips_traffic_analysis(
            datasets
        )
    )

    # --------------------------------------------------------
    # Save inter-file
    # --------------------------------------------------------

    temporal_overlap.to_csv(
        OUTPUT_DIR / "interfile_temporal_overlap.csv",
        index=False
    )

    key_overlap.to_csv(
        OUTPUT_DIR / "interfile_common_keys.csv",
        index=False
    )

    ips_traffic.to_csv(
        OUTPUT_DIR / "ips_traffic_analysis.csv",
        index=False
    )

    # --------------------------------------------------------
    # Global decision matrix
    # --------------------------------------------------------

    global_decisions = (
        build_global_decision_matrix(
            results
        )
    )

    global_decisions.to_csv(
        OUTPUT_DIR / "feature_decision_matrix.csv",
        index=False
    )

    # --------------------------------------------------------
    # Decision counts
    # --------------------------------------------------------

    decision_counts = (
        global_decisions
        .groupby(
            [
                "dataset",
                "decision"
            ]
        )
        .size()
        .reset_index(
            name="count"
        )
    )

    decision_counts.to_csv(
        OUTPUT_DIR / "decision_counts.csv",
        index=False
    )

    # --------------------------------------------------------
    # Leakage list
    # --------------------------------------------------------

    leakage = global_decisions[
        global_decisions["leakage_flag"] == True
    ]

    leakage.to_csv(
        OUTPUT_DIR / "potential_leakage_columns.csv",
        index=False
    )

    # --------------------------------------------------------
    # Markdown report
    # --------------------------------------------------------

    report_path = (
        generate_markdown_report(
            results,
            global_decisions,
            temporal_overlap,
            key_overlap,
            ips_traffic
        )
    )

    # --------------------------------------------------------
    # Final console summary
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("PROFILING FINISHED")
    print("=" * 80)

    print()

    print(
        f"Datasets analysed : {len(datasets)}"
    )

    print(
        f"Total columns     : {len(global_decisions)}"
    )

    print()

    print(
        "Decision counts:"
    )

    print(
        decision_counts.to_string(
            index=False
        )
    )

    print()

    print(
        "Main outputs:"
    )

    print(
        f" - {OUTPUT_DIR / 'feature_decision_matrix.csv'}"
    )

    print(
        f" - {OUTPUT_DIR / 'potential_leakage_columns.csv'}"
    )

    print(
        f" - {OUTPUT_DIR / 'interfile_temporal_overlap.csv'}"
    )

    print(
        f" - {OUTPUT_DIR / 'interfile_common_keys.csv'}"
    )

    print(
        f" - {OUTPUT_DIR / 'ips_traffic_analysis.csv'}"
    )

    print(
        f" - {report_path}"
    )

    print()
    print(
        "IMPORTANT : les fichiers Parquet originaux "
        "n'ont pas été modifiés."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning
    )

    main()