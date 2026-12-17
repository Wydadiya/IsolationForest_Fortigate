# ============================================================
# ÉTUDE DE L'UNITÉ D'OBSERVATION — LOGS FORTIGATE
# ============================================================
#
# Objectif :
#   Explorer les données Traffic1 et Traffic2 avant de décider
#   quelle unité d'observation est pertinente pour le modèle.
#
# Unités comparées :
#   1. Ligne de log
#   2. Session
#   3. Source IP × 30 secondes
#   4. Source IP × 60 secondes
#   5. Source IP × 300 secondes
#   6. Source IP × Destination IP × fenêtre
#   7. Source IP × Destination Port × fenêtre
#
# IMPORTANT :
#   - Aucun modèle ML
#   - Aucun Isolation Forest
#   - Aucun choix automatique de l'unité finale
#   - Traffic1 et Traffic2 restent séparés
#
# Correction importante :
#   eventtime = timestamp FortiGate sur 19 chiffres
#   -> conversion en datetime avec unit="ns"
#
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\A_ENSIAS\Stage\Stage d'été")

DATA_DIR = BASE_DIR / "data"

TRAFFIC1_PATH = DATA_DIR / "Logs_Traffic1.parquet"
TRAFFIC2_PATH = DATA_DIR / "Logs_Traffic2.parquet"

OUTPUT_DIR = BASE_DIR / "observation_unit_analysis_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

TABLES_DIR = OUTPUT_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


# Fenêtres candidates
WINDOWS = [30, 60, 300]


# ============================================================
# 2. OPTIONS D'AFFICHAGE
# ============================================================

pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)

warnings.filterwarnings("ignore")


# ============================================================
# 3. FONCTIONS UTILITAIRES
# ============================================================

def safe_name(value):
    """
    Transforme un nom en chaîne compatible avec un fichier.
    """
    return (
        str(value)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def find_column(df, candidates):
    """
    Retourne la première colonne candidate présente dans df.
    """
    for col in candidates:
        if col in df.columns:
            return col
    return None


def numeric_series(df, col):
    """
    Conversion robuste d'une colonne en numérique.
    """
    if col is None or col not in df.columns:
        return pd.Series(np.nan, index=df.index)

    return pd.to_numeric(df[col], errors="coerce")


def save_csv(df, filename):
    """
    Sauvegarde CSV dans TABLES_DIR.
    """
    path = TABLES_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_plot(filename):
    """
    Sauvegarde le graphique.
    """
    path = PLOTS_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ============================================================
# 4. CHARGEMENT ET PARSING TEMPOREL
# ============================================================

def load_dataset(path, dataset_name):
    print("\n" + "=" * 100)
    print(f"CHARGEMENT : {dataset_name}")
    print("=" * 100)

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}"
        )

    df = pd.read_parquet(path)

    print(f"Fichier : {path}")
    print(f"Lignes : {len(df):,}")
    print(f"Colonnes : {len(df.columns)}")

    # --------------------------------------------------------
    # eventtime
    # --------------------------------------------------------

    if "eventtime" not in df.columns:
        raise ValueError(
            f"{dataset_name}: colonne 'eventtime' absente."
        )

    print("\nAnalyse de eventtime avant conversion :")

    print("dtype :", df["eventtime"].dtype)
    print("non-null :", df["eventtime"].notna().sum())
    print("unique :", df["eventtime"].nunique())

    print("Exemples :")
    print(df["eventtime"].head(10).tolist())

    # Conversion robuste
    #
    # Les valeurs sont du type :
    # 1785860517236291713
    #
    # 19 chiffres => nanosecondes Unix.
    #
    eventtime_numeric = pd.to_numeric(
        df["eventtime"],
        errors="coerce"
    )

    df["eventtime_numeric"] = eventtime_numeric

    df["eventtime_dt"] = pd.to_datetime(
        eventtime_numeric,
        unit="ns",
        errors="coerce",
        utc=True
    )

    # --------------------------------------------------------
    # Vérification
    # --------------------------------------------------------

    valid = df["eventtime_dt"].notna()

    print("\nAprès conversion :")
    print("eventtime valides :", valid.sum())
    print("eventtime invalides :", (~valid).sum())

    if valid.any():
        print(
            "Début :",
            df.loc[valid, "eventtime_dt"].min()
        )
        print(
            "Fin :",
            df.loc[valid, "eventtime_dt"].max()
        )

        print(
            "Durée totale :",
            df.loc[valid, "eventtime_dt"].max()
            - df.loc[valid, "eventtime_dt"].min()
        )

    # --------------------------------------------------------
    # Contrôle avec date + time
    # --------------------------------------------------------

    if "date" in df.columns and "time" in df.columns:

        date_time = (
            df["date"].astype(str).str.strip()
            + " "
            + df["time"].astype(str).str.strip()
        )

        df["datetime_header"] = pd.to_datetime(
            date_time,
            errors="coerce",
            utc=True
        )

        if df["datetime_header"].notna().any():

            valid_header = df["datetime_header"].notna()

            print("\nContrôle date + time :")
            print(
                "Début header :",
                df.loc[valid_header, "datetime_header"].min()
            )
            print(
                "Fin header :",
                df.loc[valid_header, "datetime_header"].max()
            )

            # Différence eventtime / date+time
            both = (
                df["eventtime_dt"].notna()
                & df["datetime_header"].notna()
            )

            if both.any():

                delta = (
                    df.loc[both, "eventtime_dt"]
                    - df.loc[both, "datetime_header"]
                )

                print("\nDifférence eventtime - date/time :")
                print("min :", delta.min())
                print("max :", delta.max())
                print("median :", delta.median())

    return df


# ============================================================
# 5. STRUCTURE GÉNÉRALE
# ============================================================

def analyze_general_structure(df, dataset_name):

    print("\n" + "-" * 100)
    print(f"STRUCTURE GÉNÉRALE — {dataset_name}")
    print("-" * 100)

    results = {
        "dataset": dataset_name,
        "rows": len(df),
        "columns": len(df.columns),
        "sources": df["srcip"].nunique() if "srcip" in df.columns else np.nan,
        "destinations": df["dstip"].nunique() if "dstip" in df.columns else np.nan,
        "sessions": df["sessionid"].nunique() if "sessionid" in df.columns else np.nan,
        "eventtime_valid": df["eventtime_dt"].notna().sum(),
        "eventtime_invalid": df["eventtime_dt"].isna().sum(),
    }

    if df["eventtime_dt"].notna().any():

        results["start"] = df["eventtime_dt"].min()
        results["end"] = df["eventtime_dt"].max()

        duration = (
            df["eventtime_dt"].max()
            - df["eventtime_dt"].min()
        )

        results["duration_seconds"] = duration.total_seconds()

    else:
        results["start"] = pd.NaT
        results["end"] = pd.NaT
        results["duration_seconds"] = np.nan

    result_df = pd.DataFrame([results])

    print(result_df.to_string(index=False))

    save_csv(
        result_df,
        f"{dataset_name}_01_general_structure.csv"
    )

    return result_df


# ============================================================
# 6. ANALYSE DES LOGID
# ============================================================

def analyze_logid(df, dataset_name):

    print("\n" + "-" * 100)
    print(f"LOGID — {dataset_name}")
    print("-" * 100)

    if "logid" not in df.columns:
        print("Colonne logid absente.")
        return

    counts = (
        df["logid"]
        .value_counts(dropna=False)
        .rename_axis("logid")
        .reset_index(name="rows")
    )

    counts["percentage"] = (
        counts["rows"] / len(df) * 100
    )

    print(counts.to_string(index=False))

    save_csv(
        counts,
        f"{dataset_name}_02_logid_distribution.csv"
    )

    plt.figure(figsize=(10, 5))

    plt.bar(
        counts["logid"].astype(str),
        counts["rows"]
    )

    plt.title(f"Distribution des logid — {dataset_name}")
    plt.xlabel("logid")
    plt.ylabel("Nombre de lignes")
    plt.xticks(rotation=45)

    save_plot(
        f"{dataset_name}_02_logid_distribution.png"
    )


# ============================================================
# 7. ANALYSE DES SESSIONS
# ============================================================

def analyze_sessions(df, dataset_name):

    print("\n" + "-" * 100)
    print(f"ANALYSE DES SESSIONS — {dataset_name}")
    print("-" * 100)

    required = ["sessionid", "eventtime_dt"]

    if not all(col in df.columns for col in required):
        print("Colonnes nécessaires absentes.")
        return None

    group_cols = ["sessionid"]

    if "devid" in df.columns:
        group_cols = ["devid"] + group_cols

    if "vd" in df.columns:
        group_cols = group_cols[:1] + ["vd"] + group_cols[1:]

    session = (
        df.groupby(group_cols, dropna=False)
        .agg(
            rows=("sessionid", "size"),
            first_event=("eventtime_dt", "min"),
            last_event=("eventtime_dt", "max"),
            unique_eventtime=("eventtime_dt", "nunique")
        )
        .reset_index()
    )

    session["observed_span_seconds"] = (
        session["last_event"]
        - session["first_event"]
    ).dt.total_seconds()

    print("\nNombre de sessions :", len(session))

    print("\nDistribution du nombre de lignes par session :")
    print(
        session["rows"]
        .describe()
        .to_string()
    )

    print("\nSessions avec plusieurs lignes :")
    multi = session["rows"] > 1

    print(
        "Nombre :",
        multi.sum()
    )

    print(
        "Pourcentage :",
        round(multi.mean() * 100, 3),
        "%"
    )

    print(
        "\nNombre maximal de lignes dans une session :",
        session["rows"].max()
    )

    save_csv(
        session,
        f"{dataset_name}_03_session_summary.csv"
    )

    # Distribution des lignes/session
    dist = (
        session["rows"]
        .value_counts()
        .sort_index()
        .rename_axis("rows_per_session")
        .reset_index(name="sessions")
    )

    dist["percentage"] = (
        dist["sessions"] / len(session) * 100
    )

    save_csv(
        dist,
        f"{dataset_name}_04_session_rows_distribution.csv"
    )

    plt.figure(figsize=(10, 5))

    plt.bar(
        dist["rows_per_session"],
        dist["sessions"]
    )

    plt.title(
        f"Nombre de lignes par session — {dataset_name}"
    )

    plt.xlabel("Nombre de lignes dans une session")
    plt.ylabel("Nombre de sessions")

    save_plot(
        f"{dataset_name}_04_session_rows_distribution.png"
    )

    return session


# ============================================================
# 8. ANALYSE DES CHAMPS DELTA
# ============================================================

def analyze_delta_fields(df, dataset_name):

    print("\n" + "-" * 100)
    print(f"CHAMPS DELTA — {dataset_name}")
    print("-" * 100)

    delta_cols = [
        col for col in df.columns
        if "delta" in col.lower()
    ]

    results = []

    for col in delta_cols:

        numeric = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        results.append({
            "column": col,
            "non_null": numeric.notna().sum(),
            "percentage_non_null":
                numeric.notna().mean() * 100,
            "unique": numeric.nunique(),
            "sum": numeric.sum(),
            "mean": numeric.mean(),
            "median": numeric.median(),
            "max": numeric.max()
        })

    result_df = pd.DataFrame(results)

    if not result_df.empty:
        print(result_df.to_string(index=False))

        save_csv(
            result_df,
            f"{dataset_name}_05_delta_fields.csv"
        )


# ============================================================
# 9. ANALYSE TEMPORELLE
# ============================================================

def analyze_temporal_structure(df, dataset_name):

    print("\n" + "-" * 100)
    print(f"STRUCTURE TEMPORELLE — {dataset_name}")
    print("-" * 100)

    d = df.dropna(subset=["eventtime_dt"]).copy()

    if d.empty:
        print("Aucun eventtime valide.")
        return

    # --------------------------------------------------------
    # Tri temporel
    # --------------------------------------------------------

    d = d.sort_values("eventtime_dt")

    # --------------------------------------------------------
    # Inter-arrivée globale
    # --------------------------------------------------------

    d["interarrival_seconds"] = (
        d["eventtime_dt"]
        .diff()
        .dt.total_seconds()
    )

    interarrival = d["interarrival_seconds"].dropna()

    stats = pd.DataFrame([{
        "dataset": dataset_name,
        "count": len(interarrival),
        "min_seconds": interarrival.min(),
        "median_seconds": interarrival.median(),
        "mean_seconds": interarrival.mean(),
        "p90_seconds": interarrival.quantile(0.90),
        "p95_seconds": interarrival.quantile(0.95),
        "p99_seconds": interarrival.quantile(0.99),
        "max_seconds": interarrival.max()
    }])

    print("\nInter-arrivées :")
    print(stats.to_string(index=False))

    save_csv(
        stats,
        f"{dataset_name}_06_interarrival_stats.csv"
    )

    # --------------------------------------------------------
    # Logs par seconde
    # --------------------------------------------------------

    per_second = (
        d.set_index("eventtime_dt")
        .resample("1s")
        .size()
        .rename("events")
        .reset_index()
    )

    print("\nÉvénements par seconde :")
    print(
        per_second["events"]
        .describe()
        .to_string()
    )

    save_csv(
        per_second,
        f"{dataset_name}_07_events_per_second.csv"
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        per_second["eventtime_dt"],
        per_second["events"]
    )

    plt.title(
        f"Événements par seconde — {dataset_name}"
    )

    plt.xlabel("Temps")
    plt.ylabel("Nombre de logs")

    save_plot(
        f"{dataset_name}_07_events_per_second.png"
    )

    # --------------------------------------------------------
    # Activité par seconde
    # --------------------------------------------------------

    if "srcip" in d.columns:

        active_sources = (
            d.set_index("eventtime_dt")
            .groupby(pd.Grouper(freq="1s"))["srcip"]
            .nunique()
            .rename("active_sources")
            .reset_index()
        )

        save_csv(
            active_sources,
            f"{dataset_name}_08_active_sources_per_second.csv"
        )

        plt.figure(figsize=(12, 5))

        plt.plot(
            active_sources["eventtime_dt"],
            active_sources["active_sources"]
        )

        plt.title(
            f"Sources actives par seconde — {dataset_name}"
        )

        plt.xlabel("Temps")
        plt.ylabel("Sources IP uniques")

        save_plot(
            f"{dataset_name}_08_active_sources_per_second.png"
        )


# ============================================================
# 10. ACTIVITÉ PAR SOURCE
# ============================================================

def analyze_source_activity(df, dataset_name):

    print("\n" + "-" * 100)
    print(f"ACTIVITÉ DES SOURCES — {dataset_name}")
    print("-" * 100)

    if "srcip" not in df.columns:
        print("srcip absent.")
        return None

    group = df.groupby("srcip", dropna=False)

    source = group.agg(
        rows=("srcip", "size")
    ).reset_index()

    if "sessionid" in df.columns:
        sessions = (
            group["sessionid"]
            .nunique()
            .rename("sessions")
            .reset_index()
        )

        source = source.merge(
            sessions,
            on="srcip",
            how="left"
        )

    if "dstip" in df.columns:

        destinations = (
            group["dstip"]
            .nunique()
            .rename("unique_dstip")
            .reset_index()
        )

        source = source.merge(
            destinations,
            on="srcip",
            how="left"
        )

    if "dstport" in df.columns:

        ports = (
            group["dstport"]
            .nunique()
            .rename("unique_dstport")
            .reset_index()
        )

        source = source.merge(
            ports,
            on="srcip",
            how="left"
        )

    if "service" in df.columns:

        services = (
            group["service"]
            .nunique()
            .rename("unique_service")
            .reset_index()
        )

        source = source.merge(
            services,
            on="srcip",
            how="left"
        )

    if "proto" in df.columns:

        protocols = (
            group["proto"]
            .nunique()
            .rename("unique_proto")
            .reset_index()
        )

        source = source.merge(
            protocols,
            on="srcip",
            how="left"
        )

    # Première / dernière activité
    if "eventtime_dt" in df.columns:

        temporal = group["eventtime_dt"].agg(
            first_seen="min",
            last_seen="max"
        ).reset_index()

        source = source.merge(
            temporal,
            on="srcip",
            how="left"
        )

        source["active_span_seconds"] = (
            source["last_seen"]
            - source["first_seen"]
        ).dt.total_seconds()

    # --------------------------------------------------------
    # Statistiques
    # --------------------------------------------------------

    print("\nStatistiques des sources :")

    print(
        source[
            [
                c for c in [
                    "rows",
                    "sessions",
                    "unique_dstip",
                    "unique_dstport",
                    "unique_service",
                    "unique_proto",
                    "active_span_seconds"
                ]
                if c in source.columns
            ]
        ].describe()
    )

    save_csv(
        source,
        f"{dataset_name}_09_source_activity.csv"
    )

    # Top sources par nombre de logs
    top = source.sort_values(
        "rows",
        ascending=False
    ).head(30)

    save_csv(
        top,
        f"{dataset_name}_09_top_sources.csv"
    )

    plt.figure(figsize=(12, 6))

    plt.bar(
        range(len(top)),
        top["rows"]
    )

    plt.title(
        f"Top 30 sources par nombre de logs — {dataset_name}"
    )

    plt.xlabel("Source")
    plt.ylabel("Nombre de logs")

    save_plot(
        f"{dataset_name}_09_top_sources.png"
    )

    return source


# ============================================================
# 11. CONSTRUCTION D'UNE UNITÉ TEMPORAIRE
# ============================================================

def create_source_window(df, window_seconds):

    d = df.dropna(
        subset=["eventtime_dt"]
    ).copy()

    if d.empty:
        return pd.DataFrame()

    # Fenêtre temporelle basée sur l'heure de début
    origin = d["eventtime_dt"].min()

    elapsed = (
        d["eventtime_dt"] - origin
    ).dt.total_seconds()

    d["window_id"] = (
        elapsed // window_seconds
    ).astype("int64")

    d["window_start"] = (
        origin
        + pd.to_timedelta(
            d["window_id"] * window_seconds,
            unit="s"
        )
    )

    d["window_end"] = (
        d["window_start"]
        + pd.to_timedelta(
            window_seconds,
            unit="s"
        )
    )

    group_cols = [
        "srcip",
        "window_id",
        "window_start",
        "window_end"
    ]

    grouped = (
        d.groupby(group_cols, dropna=False)
        .agg(
            rows=("srcip", "size"),
            sessions=("sessionid", "nunique")
                if "sessionid" in d.columns
                else ("srcip", "size"),
            unique_dstip=("dstip", "nunique")
                if "dstip" in d.columns
                else ("srcip", "size"),
            unique_dstport=("dstport", "nunique")
                if "dstport" in d.columns
                else ("srcip", "size"),
            unique_service=("service", "nunique")
                if "service" in d.columns
                else ("srcip", "size"),
            unique_proto=("proto", "nunique")
                if "proto" in d.columns
                else ("srcip", "size")
        )
        .reset_index()
    )

    return grouped


# ============================================================
# 12. SOURCE × FENÊTRE
# ============================================================

def analyze_source_windows(df, dataset_name):

    print("\n" + "-" * 100)
    print(f"SOURCE × FENÊTRE — {dataset_name}")
    print("-" * 100)

    summary = []

    for window in WINDOWS:

        print(
            f"\nAnalyse source × {window}s..."
        )

        grouped = create_source_window(
            df,
            window
        )

        if grouped.empty:
            continue

        filename = (
            f"{dataset_name}_10_source_window_{window}s.csv"
        )

        save_csv(
            grouped,
            filename
        )

        summary.append({
            "window_seconds": window,
            "observations": len(grouped),
            "sources": grouped["srcip"].nunique(),
            "mean_rows_per_observation":
                grouped["rows"].mean(),
            "median_rows_per_observation":
                grouped["rows"].median(),
            "p95_rows_per_observation":
                grouped["rows"].quantile(0.95),
            "max_rows_per_observation":
                grouped["rows"].max(),
            "mean_sessions":
                grouped["sessions"].mean(),
            "median_sessions":
                grouped["sessions"].median(),
            "mean_dstip":
                grouped["unique_dstip"].mean(),
            "median_dstip":
                grouped["unique_dstip"].median(),
        })

    result = pd.DataFrame(summary)

    print("\nComparaison :")
    print(result.to_string(index=False))

    save_csv(
        result,
        f"{dataset_name}_11_temporal_units_comparison.csv"
    )

    return result


# ============================================================
# 13. CONCENTRATION DES OBSERVATIONS
# ============================================================

def analyze_temporal_concentration(df, dataset_name):

    print("\n" + "-" * 100)
    print(f"CONCENTRATION TEMPORELLE — {dataset_name}")
    print("-" * 100)

    results = []

    for window in WINDOWS:

        grouped = create_source_window(
            df,
            window
        )

        if grouped.empty:
            continue

        counts = (
            grouped
            .groupby("srcip")
            .size()
        )

        results.append({
            "window_seconds": window,
            "source_observations_mean":
                counts.mean(),
            "source_observations_median":
                counts.median(),
            "source_observations_p90":
                counts.quantile(0.90),
            "source_observations_p95":
                counts.quantile(0.95),
            "source_observations_p99":
                counts.quantile(0.99),
            "source_observations_max":
                counts.max()
        })

    result = pd.DataFrame(results)

    print(result.to_string(index=False))

    save_csv(
        result,
        f"{dataset_name}_12_temporal_concentration.csv"
    )

    return result


# ============================================================
# 14. NOMBRE DE SESSIONS PAR FENÊTRE
# ============================================================

def analyze_sessions_per_window(df, dataset_name):

    print("\n" + "-" * 100)
    print(f"SESSIONS PAR FENÊTRE — {dataset_name}")
    print("-" * 100)

    d = df.dropna(
        subset=["eventtime_dt"]
    ).copy()

    if "sessionid" not in d.columns:
        return

    origin = d["eventtime_dt"].min()

    elapsed = (
        d["eventtime_dt"] - origin
    ).dt.total_seconds()

    results = []

    for window in WINDOWS:

        d["window_id"] = (
            elapsed // window
        ).astype("int64")

        sessions = (
            d.groupby("window_id")["sessionid"]
            .nunique()
        )

        results.append({
            "window_seconds": window,
            "number_of_windows": len(sessions),
            "mean_sessions_per_window":
                sessions.mean(),
            "median_sessions_per_window":
                sessions.median(),
            "p90_sessions_per_window":
                sessions.quantile(0.90),
            "p95_sessions_per_window":
                sessions.quantile(0.95),
            "max_sessions_per_window":
                sessions.max()
        })

    result = pd.DataFrame(results)

    print(result.to_string(index=False))

    save_csv(
        result,
        f"{dataset_name}_13_sessions_per_window.csv"
    )

    return result


# ============================================================
# 15. UNITÉ SOURCE × DESTINATION × FENÊTRE
# ============================================================

def analyze_source_destination_windows(
    df,
    dataset_name
):

    print("\n" + "-" * 100)
    print(
        f"SOURCE × DESTINATION × FENÊTRE — {dataset_name}"
    )
    print("-" * 100)

    if "dstip" not in df.columns:
        print("dstip absent.")
        return

    d = df.dropna(
        subset=["eventtime_dt"]
    ).copy()

    origin = d["eventtime_dt"].min()

    elapsed = (
        d["eventtime_dt"] - origin
    ).dt.total_seconds()

    results = []

    for window in WINDOWS:

        d["window_id"] = (
            elapsed // window
        ).astype("int64")

        grouped = (
            d.groupby(
                [
                    "srcip",
                    "dstip",
                    "window_id"
                ],
                dropna=False
            )
            .size()
            .rename("rows")
            .reset_index()
        )

        results.append({
            "window_seconds": window,
            "observations": len(grouped),
            "sources":
                grouped["srcip"].nunique(),
            "source_destination_pairs":
                grouped[["srcip", "dstip"]]
                .drop_duplicates()
                .shape[0],
            "mean_rows":
                grouped["rows"].mean(),
            "median_rows":
                grouped["rows"].median(),
            "p95_rows":
                grouped["rows"].quantile(0.95),
            "max_rows":
                grouped["rows"].max()
        })

        save_csv(
            grouped,
            f"{dataset_name}_14_source_destination_{window}s.csv"
        )

    result = pd.DataFrame(results)

    print(result.to_string(index=False))

    save_csv(
        result,
        f"{dataset_name}_15_source_destination_comparison.csv"
    )

    return result


# ============================================================
# 16. SOURCE × DESTINATION PORT × FENÊTRE
# ============================================================

def analyze_source_port_windows(
    df,
    dataset_name
):

    print("\n" + "-" * 100)
    print(
        f"SOURCE × DESTINATION PORT × FENÊTRE — {dataset_name}"
    )
    print("-" * 100)

    if "dstport" not in df.columns:
        print("dstport absent.")
        return

    d = df.dropna(
        subset=["eventtime_dt"]
    ).copy()

    origin = d["eventtime_dt"].min()

    elapsed = (
        d["eventtime_dt"] - origin
    ).dt.total_seconds()

    results = []

    for window in WINDOWS:

        d["window_id"] = (
            elapsed // window
        ).astype("int64")

        grouped = (
            d.groupby(
                [
                    "srcip",
                    "dstport",
                    "window_id"
                ],
                dropna=False
            )
            .size()
            .rename("rows")
            .reset_index()
        )

        results.append({
            "window_seconds": window,
            "observations": len(grouped),
            "sources":
                grouped["srcip"].nunique(),
            "source_port_pairs":
                grouped[["srcip", "dstport"]]
                .drop_duplicates()
                .shape[0],
            "mean_rows":
                grouped["rows"].mean(),
            "median_rows":
                grouped["rows"].median(),
            "p95_rows":
                grouped["rows"].quantile(0.95),
            "max_rows":
                grouped["rows"].max()
        })

        save_csv(
            grouped,
            f"{dataset_name}_16_source_port_{window}s.csv"
        )

    result = pd.DataFrame(results)

    print(result.to_string(index=False))

    save_csv(
        result,
        f"{dataset_name}_17_source_port_comparison.csv"
    )

    return result


# ============================================================
# 17. COMPARAISON INFORMATION / AGRÉGATION
# ============================================================

def analyze_information_aggregation(
    df,
    session_df,
    dataset_name
):

    print("\n" + "-" * 100)
    print(
        f"INFORMATION / AGRÉGATION — {dataset_name}"
    )
    print("-" * 100)

    total_rows = len(df)

    total_sessions = (
        df["sessionid"].nunique()
        if "sessionid" in df.columns
        else np.nan
    )

    results = [
        {
            "unit": "log",
            "observations": total_rows,
            "aggregation_ratio":
                total_rows / total_rows
        },
        {
            "unit": "session",
            "observations": total_sessions,
            "aggregation_ratio":
                total_rows / total_sessions
                if total_sessions > 0
                else np.nan
        }
    ]

    for window in WINDOWS:

        grouped = create_source_window(
            df,
            window
        )

        if not grouped.empty:

            results.append({
                "unit": f"source_x_{window}s",
                "observations": len(grouped),
                "aggregation_ratio":
                    total_rows / len(grouped)
            })

    if "dstip" in df.columns:

        d = df.dropna(
            subset=["eventtime_dt"]
        ).copy()

        origin = d["eventtime_dt"].min()

        elapsed = (
            d["eventtime_dt"] - origin
        ).dt.total_seconds()

        for window in WINDOWS:

            d["window_id"] = (
                elapsed // window
            ).astype("int64")

            n = (
                d.groupby(
                    [
                        "srcip",
                        "dstip",
                        "window_id"
                    ]
                )
                .ngroups
            )

            results.append({
                "unit":
                    f"source_x_dst_{window}s",
                "observations": n,
                "aggregation_ratio":
                    total_rows / n
                    if n > 0
                    else np.nan
            })

    result = pd.DataFrame(results)

    print(result.to_string(index=False))

    save_csv(
        result,
        f"{dataset_name}_18_information_aggregation.csv"
    )

    return result


# ============================================================
# 18. COMPARAISON FINALE DES UNITÉS
# ============================================================

def build_candidate_units(
    df,
    dataset_name
):

    print("\n" + "-" * 100)
    print(
        f"COMPARAISON DES UNITÉS CANDIDATES — {dataset_name}"
    )
    print("-" * 100)

    total_rows = len(df)

    results = []

    # --------------------------------------------------------
    # LOG
    # --------------------------------------------------------

    results.append({
        "unit": "log",
        "window_seconds": np.nan,
        "observations": total_rows,
        "sources": (
            df["srcip"].nunique()
            if "srcip" in df.columns
            else np.nan
        ),
        "sessions": (
            df["sessionid"].nunique()
            if "sessionid" in df.columns
            else np.nan
        ),
        "aggregation_ratio":
            1.0
    })

    # --------------------------------------------------------
    # SESSION
    # --------------------------------------------------------

    if "sessionid" in df.columns:

        n_sessions = df["sessionid"].nunique()

        results.append({
            "unit": "session",
            "window_seconds": np.nan,
            "observations": n_sessions,
            "sources": (
                df["srcip"].nunique()
                if "srcip" in df.columns
                else np.nan
            ),
            "sessions": n_sessions,
            "aggregation_ratio":
                total_rows / n_sessions
                if n_sessions > 0
                else np.nan
        })

    # --------------------------------------------------------
    # SOURCE × WINDOW
    # --------------------------------------------------------

    for window in WINDOWS:

        grouped = create_source_window(
            df,
            window
        )

        if grouped.empty:
            continue

        results.append({
            "unit": f"source_x_{window}s",
            "window_seconds": window,
            "observations": len(grouped),
            "sources": grouped["srcip"].nunique(),
            "sessions": grouped["sessions"].sum(),
            "aggregation_ratio":
                total_rows / len(grouped)
        })

    # --------------------------------------------------------
    # SOURCE × DESTINATION × WINDOW
    # --------------------------------------------------------

    if "dstip" in df.columns:

        d = df.dropna(
            subset=["eventtime_dt"]
        ).copy()

        origin = d["eventtime_dt"].min()

        elapsed = (
            d["eventtime_dt"] - origin
        ).dt.total_seconds()

        for window in WINDOWS:

            d["window_id"] = (
                elapsed // window
            ).astype("int64")

            grouped = (
                d.groupby(
                    [
                        "srcip",
                        "dstip",
                        "window_id"
                    ],
                    dropna=False
                )
                .agg(
                    rows=("srcip", "size"),
                    sessions=("sessionid", "nunique")
                    if "sessionid" in d.columns
                    else ("srcip", "size")
                )
                .reset_index()
            )

            results.append({
                "unit":
                    f"source_x_dst_{window}s",
                "window_seconds": window,
                "observations": len(grouped),
                "sources": grouped["srcip"].nunique(),
                "sessions": grouped["sessions"].sum(),
                "aggregation_ratio":
                    total_rows / len(grouped)
            })

    result = pd.DataFrame(results)

    print(result.to_string(index=False))

    save_csv(
        result,
        f"{dataset_name}_19_candidate_units.csv"
    )

    return result


# ============================================================
# 19. RAPPORT MARKDOWN
# ============================================================

def generate_report(
    dataset_name,
    general,
    candidates
):

    report_path = OUTPUT_DIR / (
        f"{dataset_name}_synthesis.md"
    )

    lines = []

    lines.append(
        f"# Étude de l'unité d'observation — {dataset_name}"
    )

    lines.append("")

    lines.append(
        "## 1. Objectif"
    )

    lines.append(
        "Cette analyse vise à déterminer, sur une base "
        "exploratoire, quelle unité d'observation est la "
        "plus pertinente pour représenter le comportement "
        "réseau avant toute phase de Machine Learning."
    )

    lines.append("")

    lines.append(
        "## 2. Données temporelles"
    )

    if not general.empty:

        row = general.iloc[0]

        lines.append(
            f"- Nombre de lignes : {row['rows']:,}"
        )

        lines.append(
            f"- Nombre de colonnes : {row['columns']:,}"
        )

        lines.append(
            f"- Sources uniques : {row['sources']:,}"
        )

        lines.append(
            f"- Sessions uniques : {row['sessions']:,}"
        )

        lines.append(
            f"- Destinations uniques : {row['destinations']:,}"
        )

        lines.append(
            f"- eventtime valides : {row['eventtime_valid']:,}"
        )

        lines.append(
            f"- eventtime invalides : {row['eventtime_invalid']:,}"
        )

        lines.append(
            f"- Début : {row['start']}"
        )

        lines.append(
            f"- Fin : {row['end']}"
        )

        lines.append(
            f"- Durée : {row['duration_seconds']:.2f} secondes"
            if pd.notna(row["duration_seconds"])
            else "- Durée : non disponible"
        )

    lines.append("")

    lines.append(
        "## 3. Unités candidates"
    )

    lines.append(
        "Les unités suivantes ont été comparées :"
    )

    lines.append(
        "- une ligne de log ;"
    )

    lines.append(
        "- une session ;"
    )

    lines.append(
        "- source IP × 30 secondes ;"
    )

    lines.append(
        "- source IP × 60 secondes ;"
    )

    lines.append(
        "- source IP × 300 secondes ;"
    )

    lines.append(
        "- source IP × destination IP × fenêtre."
    )

    lines.append("")

    lines.append(
        "## 4. Comparaison quantitative"
    )

    lines.append("")

    lines.append(
        candidates.to_markdown(
            index=False
        )
    )

    lines.append("")

    lines.append(
        "## 5. Interprétation"
    )

    lines.append("")

    lines.append(
        "Cette analyse ne sélectionne pas automatiquement "
        "l'unité finale. La décision doit prendre en compte "
        "la structure temporelle des logs, la répétition des "
        "événements d'une même session, la concentration de "
        "l'activité par source, la perte d'information due "
        "à l'agrégation et la capacité de l'unité à représenter "
        "un comportement réseau."
    )

    lines.append("")

    lines.append(
        "La phase suivante devra comparer les unités "
        "candidates sur leurs distributions et leurs "
        "caractéristiques comportementales avant de "
        "construire définitivement les variables du modèle."
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return report_path


# ============================================================
# 20. ANALYSE D'UN DATASET
# ============================================================

def analyze_dataset(
    path,
    dataset_name
):

    print("\n\n")
    print("#" * 100)
    print(f"# ANALYSE COMPLÈTE : {dataset_name}")
    print("#" * 100)

    df = load_dataset(
        path,
        dataset_name
    )

    general = analyze_general_structure(
        df,
        dataset_name
    )

    analyze_logid(
        df,
        dataset_name
    )

    session_df = analyze_sessions(
        df,
        dataset_name
    )

    analyze_delta_fields(
        df,
        dataset_name
    )

    analyze_temporal_structure(
        df,
        dataset_name
    )

    source_df = analyze_source_activity(
        df,
        dataset_name
    )

    temporal_comparison = analyze_source_windows(
        df,
        dataset_name
    )

    concentration = analyze_temporal_concentration(
        df,
        dataset_name
    )

    sessions_window = analyze_sessions_per_window(
        df,
        dataset_name
    )

    source_dst = analyze_source_destination_windows(
        df,
        dataset_name
    )

    source_port = analyze_source_port_windows(
        df,
        dataset_name
    )

    information = analyze_information_aggregation(
        df,
        session_df,
        dataset_name
    )

    candidates = build_candidate_units(
        df,
        dataset_name
    )

    report = generate_report(
        dataset_name,
        general,
        candidates
    )

    print("\n" + "=" * 100)
    print(f"ANALYSE TERMINÉE — {dataset_name}")
    print("=" * 100)

    print("\nRapport :")
    print(report)

    print("\nDossier des résultats :")
    print(OUTPUT_DIR)

    return {
        "df": df,
        "general": general,
        "sessions": session_df,
        "sources": source_df,
        "temporal": temporal_comparison,
        "concentration": concentration,
        "sessions_window": sessions_window,
        "source_dst": source_dst,
        "source_port": source_port,
        "information": information,
        "candidates": candidates
    }


# ============================================================
# 21. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 100)
    print("ÉTUDE DE L'UNITÉ D'OBSERVATION — FORTIGATE")
    print("=" * 100)

    print("\nDonnées utilisées :")
    print("Traffic1 :", TRAFFIC1_PATH)
    print("Traffic2 :", TRAFFIC2_PATH)

    print("\nRésultats :")
    print(OUTPUT_DIR)

    # --------------------------------------------------------
    # Traffic1
    # --------------------------------------------------------

    result1 = analyze_dataset(
        TRAFFIC1_PATH,
        "Traffic1"
    )

    # --------------------------------------------------------
    # Traffic2
    # --------------------------------------------------------

    result2 = analyze_dataset(
        TRAFFIC2_PATH,
        "Traffic2"
    )

    # --------------------------------------------------------
    # Comparaison Traffic1 / Traffic2
    # --------------------------------------------------------

    print("\n\n")
    print("#" * 100)
    print("# COMPARAISON TRAFFIC1 / TRAFFIC2")
    print("#" * 100)

    comparison = pd.concat(
        [
            result1["general"],
            result2["general"]
        ],
        ignore_index=True
    )

    save_csv(
        comparison,
        "00_Traffic1_Traffic2_comparison.csv"
    )

    print(
        comparison.to_string(index=False)
    )

    # --------------------------------------------------------
    # Comparaison des unités candidates
    # --------------------------------------------------------

    candidate_comparison = pd.concat(
        [
            result1["candidates"]
            .assign(dataset="Traffic1"),

            result2["candidates"]
            .assign(dataset="Traffic2")
        ],
        ignore_index=True
    )

    save_csv(
        candidate_comparison,
        "00_candidate_units_Traffic1_Traffic2.csv"
    )

    print("\nComparaison des unités candidates :")
    print(
        candidate_comparison.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Rapport global
    # --------------------------------------------------------

    report_path = OUTPUT_DIR / "README_ANALYSIS.md"

    global_lines = [
        "# Étude de l'unité d'observation — FortiGate",
        "",
        "## Données analysées",
        "",
        "- Traffic1",
        "- Traffic2",
        "",
        "Les deux datasets sont analysés séparément.",
        "",
        "## Correction temporelle",
        "",
        "La colonne `eventtime` contient des timestamps "
        "FortiGate de 19 chiffres. Elle est convertie en "
        "datetime avec une unité nanoseconde (`ns`).",
        "",
        "Cette correction permet d'effectuer correctement "
        "l'analyse temporelle et la comparaison des fenêtres.",
        "",
        "## Unités étudiées",
        "",
        "- ligne de log",
        "- session",
        "- source IP × 30 s",
        "- source IP × 60 s",
        "- source IP × 300 s",
        "- source IP × destination IP × fenêtre",
        "- source IP × destination port × fenêtre",
        "",
        "## Important",
        "",
        "Aucun modèle de Machine Learning n'est entraîné "
        "dans cette phase.",
        "",
        "L'objectif est uniquement de comprendre la structure "
        "des données et de déterminer expérimentalement "
        "l'unité d'observation la plus défendable."
    ]

    report_path.write_text(
        "\n".join(global_lines),
        encoding="utf-8"
    )

    print("\n")
    print("=" * 100)
    print("TOUTE L'ANALYSE EST TERMINÉE")
    print("=" * 100)

    print("\nRésultats disponibles dans :")
    print(OUTPUT_DIR)

    print("\nFichier principal :")
    print(report_path)


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()