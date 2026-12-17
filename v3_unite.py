# ============================================================
# V3 — DÉTERMINATION DE L'UNITÉ D'OBSERVATION
# FortiGate Traffic Logs — Traffic1 / Traffic2
#
# Objectif :
#   Explorer rigoureusement les unités candidates avant
#   Feature Engineering et avant Isolation Forest.
#
# Candidats principaux :
#   1. Log
#   2. Session
#   3. Source IP × fenêtre 30s
#   4. Source IP × fenêtre 60s
#
# Candidats secondaires :
#   5. Source IP × Destination IP × 30s
#   6. Source IP × Destination IP × 60s
#
# IMPORTANT :
#   Ce script NE choisit PAS automatiquement l'unité finale.
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASETS = {
    "Traffic1": Path(
        r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic1.parquet"
    ),
    "Traffic2": Path(
        r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic2.parquet"
    ),
}

OUTPUT_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\data\observation_unit_analysis_v3"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOWS = [30, 60]

SOURCE_COL = "srcip"
DST_COL = "dstip"
SESSION_COL = "sessionid"

# Colonnes utilisées si elles existent
OPTIONAL_COLUMNS = [
    "devid",
    "vd",
    "eventtime",
    "date",
    "time",
    "itime",
    "logid",
    "duration",
    "durationdelta",
    "sentbyte",
    "sentbyte_delta",
    "sentdelta",
    "rcvdbyte",
    "rcvdbyte_delta",
    "rcvddelta",
    "sentpkt",
    "sentpkt_delta",
    "sentpktdelta",
    "rcvdpkt",
    "rcvdpkt_delta",
    "rcvdpktdelta",
    "action",
    "dstport",
    "service",
    "proto",
]


# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

def find_column(df, candidates):
    """
    Retourne la première colonne existante parmi candidates.
    """
    for col in candidates:
        if col in df.columns:
            return col
    return None


def quantile_summary(series):
    """
    Résumé statistique robuste.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()

    if len(s) == 0:
        return {
            "count": 0,
            "min": np.nan,
            "p25": np.nan,
            "median": np.nan,
            "p75": np.nan,
            "p90": np.nan,
            "p95": np.nan,
            "p99": np.nan,
            "max": np.nan,
            "mean": np.nan,
        }

    return {
        "count": len(s),
        "min": s.min(),
        "p25": s.quantile(0.25),
        "median": s.median(),
        "p75": s.quantile(0.75),
        "p90": s.quantile(0.90),
        "p95": s.quantile(0.95),
        "p99": s.quantile(0.99),
        "max": s.max(),
        "mean": s.mean(),
    }


def save_quantile_table(series_dict, output_path):
    """
    series_dict = {"variable": Series}
    """
    rows = []

    for name, series in series_dict.items():
        stats = quantile_summary(series)
        stats["variable"] = name
        rows.append(stats)

    result = pd.DataFrame(rows)

    cols = [
        "variable",
        "count",
        "min",
        "p25",
        "median",
        "p75",
        "p90",
        "p95",
        "p99",
        "max",
        "mean",
    ]

    result = result[cols]
    result.to_csv(output_path, index=False)

    return result


# ============================================================
# 3. CHARGEMENT + PRÉPARATION
# ============================================================

def load_dataset(name, path):

    print("\n" + "=" * 80)
    print(f"CHARGEMENT : {name}")
    print("=" * 80)

    df = pd.read_parquet(path)

    print(f"Nombre de lignes : {len(df):,}")
    print(f"Nombre de colonnes : {len(df.columns):,}")

    # --------------------------------------------------------
    # eventtime → datetime
    # --------------------------------------------------------

    if "eventtime" not in df.columns:
        raise ValueError(
            f"{name}: colonne 'eventtime' absente."
        )

    eventtime_numeric = pd.to_numeric(
        df["eventtime"],
        errors="coerce"
    )

    df["eventtime_dt"] = pd.to_datetime(
        eventtime_numeric,
        unit="ns",
        errors="coerce",
        utc=True
    )

    valid_time = df["eventtime_dt"].notna().sum()

    print(
        f"eventtime valide : "
        f"{valid_time:,}/{len(df):,} "
        f"({valid_time / len(df) * 100:.2f} %)"
    )

    if valid_time == 0:
        raise ValueError(
            f"{name}: aucun eventtime valide."
        )

    # --------------------------------------------------------
    # Vérification session
    # --------------------------------------------------------

    if SESSION_COL not in df.columns:
        raise ValueError(
            f"{name}: colonne '{SESSION_COL}' absente."
        )

    # --------------------------------------------------------
    # Clé session robuste
    #
    # On privilégie devid + vd + sessionid lorsque disponibles.
    # Cela évite de considérer comme identiques deux sessions
    # provenant de contextes FortiGate différents.
    # --------------------------------------------------------

    session_components = []

    for col in ["devid", "vd", "sessionid"]:
        if col in df.columns:
            session_components.append(col)

    if not session_components:
        raise ValueError(
            f"{name}: impossible de construire une clé session."
        )

    df["session_key"] = (
        df[session_components]
        .astype(str)
        .fillna("NA")
        .agg("|".join, axis=1)
    )

    # --------------------------------------------------------
    # Tri temporel
    # --------------------------------------------------------

    df = df.sort_values("eventtime_dt").reset_index(drop=True)

    start = df["eventtime_dt"].min()
    end = df["eventtime_dt"].max()

    duration_seconds = (
        end - start
    ).total_seconds()

    print(f"Début : {start}")
    print(f"Fin   : {end}")
    print(f"Durée : {duration_seconds:.3f} secondes")

    unique_sessions = df["session_key"].nunique()

    print(
        f"Sessions uniques "
        f"(clé robuste) : {unique_sessions:,}"
    )

    return df


# ============================================================
# 4. ANALYSE SESSION
# ============================================================

def analyze_sessions(df, dataset_name):

    print("\n" + "-" * 80)
    print(f"[{dataset_name}] ANALYSE DE LA STRUCTURE DES SESSIONS")
    print("-" * 80)

    grouped = df.groupby("session_key", sort=False)

    session = grouped.agg(
        rows=("session_key", "size"),
        first_event=("eventtime_dt", "min"),
        last_event=("eventtime_dt", "max"),
    ).reset_index()

    session["observed_span_seconds"] = (
        session["last_event"] -
        session["first_event"]
    ).dt.total_seconds()

    # --------------------------------------------------------
    # Nombre de logids par session
    # --------------------------------------------------------

    if "logid" in df.columns:

        logid_counts = (
            df.groupby(["session_key", "logid"])
            .size()
            .unstack(fill_value=0)
        )

        logid_counts.columns = [
            f"logid_{c}"
            for c in logid_counts.columns
        ]

        session = session.merge(
            logid_counts.reset_index(),
            on="session_key",
            how="left"
        )

    # --------------------------------------------------------
    # Nombre de destinations
    # --------------------------------------------------------

    if DST_COL in df.columns:

        dst_stats = (
            df.groupby("session_key")[DST_COL]
            .nunique()
            .rename("unique_dstip")
        )

        session = session.merge(
            dst_stats.reset_index(),
            on="session_key",
            how="left"
        )

    # --------------------------------------------------------
    # Nombre de ports
    # --------------------------------------------------------

    if "dstport" in df.columns:

        port_stats = (
            df.groupby("session_key")["dstport"]
            .nunique()
            .rename("unique_dstport")
        )

        session = session.merge(
            port_stats.reset_index(),
            on="session_key",
            how="left"
        )

    # --------------------------------------------------------
    # Delta fields
    # --------------------------------------------------------

    delta_candidates = [
        "durationdelta",
        "sentdelta",
        "rcvddelta",
        "sentbyte_delta",
        "rcvdbyte_delta",
        "sentpktdelta",
        "rcvdpktdelta",
    ]

    existing_delta_cols = [
        c for c in delta_candidates
        if c in df.columns
    ]

    if existing_delta_cols:

        delta_presence = (
            df[existing_delta_cols]
            .notna()
            .any(axis=1)
        )

        delta_by_session = (
            pd.DataFrame({
                "session_key": df["session_key"],
                "has_delta": delta_presence
            })
            .groupby("session_key")["has_delta"]
            .any()
            .rename("has_delta")
        )

        session = session.merge(
            delta_by_session.reset_index(),
            on="session_key",
            how="left"
        )

    # --------------------------------------------------------
    # Durée FortiGate si disponible
    # --------------------------------------------------------

    if "duration" in df.columns:

        duration_numeric = pd.to_numeric(
            df["duration"],
            errors="coerce"
        )

        fortigate_duration = (
            pd.DataFrame({
                "session_key": df["session_key"],
                "duration": duration_numeric
            })
            .groupby("session_key")["duration"]
            .max()
            .rename("fortigate_duration_max")
        )

        session = session.merge(
            fortigate_duration.reset_index(),
            on="session_key",
            how="left"
        )

        session["duration_difference"] = (
            session["observed_span_seconds"]
            - session["fortigate_duration_max"]
        )

    # --------------------------------------------------------
    # Résumé
    # --------------------------------------------------------

    print("\nDistribution du nombre de lignes par session :")

    print(
        pd.Series(
            quantile_summary(session["rows"])
        ).to_string()
    )

    print("\nDistribution du span temporel observé :")

    print(
        pd.Series(
            quantile_summary(
                session["observed_span_seconds"]
            )
        ).to_string()
    )

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    output_file = (
        OUTPUT_DIR /
        f"{dataset_name}_session_analysis.csv"
    )

    session.to_csv(
        output_file,
        index=False
    )

    return session


# ============================================================
# 5. CONSTRUCTION DES FENÊTRES TEMPORELLES
# ============================================================

def build_source_window(df, window_seconds):

    start = df["eventtime_dt"].min()

    elapsed = (
        df["eventtime_dt"] - start
    ).dt.total_seconds()

    df = df.copy()

    df["window_id"] = (
        elapsed // window_seconds
    ).astype(int)

    df["window_start"] = (
        start
        + pd.to_timedelta(
            df["window_id"] * window_seconds,
            unit="s"
        )
    )

    df["window_end"] = (
        df["window_start"]
        + pd.to_timedelta(
            window_seconds,
            unit="s"
        )
    )

    group_cols = [
        SOURCE_COL,
        "window_id",
        "window_start",
        "window_end",
    ]

    aggregations = {
        "rows": ("session_key", "size"),
        "sessions": ("session_key", "nunique"),
    }

    if DST_COL in df.columns:
        aggregations["unique_dstip"] = (
            DST_COL,
            "nunique"
        )

    if "dstport" in df.columns:
        aggregations["unique_dstport"] = (
            "dstport",
            "nunique"
        )

    if "service" in df.columns:
        aggregations["unique_service"] = (
            "service",
            "nunique"
        )

    if "proto" in df.columns:
        aggregations["unique_proto"] = (
            "proto",
            "nunique"
        )

    # --------------------------------------------------------
    # Agrégations quantitatives
    # --------------------------------------------------------

    numeric_candidates = [
        "sentbyte",
        "rcvdbyte",
        "sentpkt",
        "rcvdpkt",
        "duration",
    ]

    for col in numeric_candidates:

        if col in df.columns:

            numeric = pd.to_numeric(
                df[col],
                errors="coerce"
            )

            temp_col = f"__numeric_{col}"

            df[temp_col] = numeric

            aggregations[f"sum_{col}"] = (
                temp_col,
                "sum"
            )

            aggregations[f"mean_{col}"] = (
                temp_col,
                "mean"
            )

    grouped = (
        df
        .groupby(group_cols, dropna=False)
        .agg(**aggregations)
        .reset_index()
    )

    # --------------------------------------------------------
    # Durée d'activité observée dans la fenêtre
    # --------------------------------------------------------

    activity = (
        df.groupby(group_cols)["eventtime_dt"]
        .agg(["min", "max"])
        .reset_index()
    )

    activity["active_span_seconds"] = (
        activity["max"] -
        activity["min"]
    ).dt.total_seconds()

    activity = activity.drop(
        columns=["min", "max"]
    )

    grouped = grouped.merge(
        activity,
        on=group_cols,
        how="left"
    )

    return grouped


# ============================================================
# 6. ANALYSE SESSION × FENÊTRE
# ============================================================

def analyze_session_window_crossing(df, dataset_name):

    results = []

    for window_seconds in WINDOWS:

        print("\n" + "-" * 80)
        print(
            f"[{dataset_name}] "
            f"SESSIONS TRAVERSANT LES FENÊTRES {window_seconds}s"
        )
        print("-" * 80)

        start = df["eventtime_dt"].min()

        elapsed = (
            df["eventtime_dt"] - start
        ).dt.total_seconds()

        temp = df[[
            "session_key",
            "eventtime_dt"
        ]].copy()

        temp["window_id"] = (
            elapsed // window_seconds
        ).astype(int)

        # ----------------------------------------------------
        # Nombre de fenêtres par session
        # ----------------------------------------------------

        session_windows = (
            temp.groupby("session_key")["window_id"]
            .nunique()
            .rename("n_windows")
            .reset_index()
        )

        # Distribution
        distribution = (
            session_windows["n_windows"]
            .value_counts()
            .sort_index()
            .rename_axis("n_windows")
            .reset_index(name="sessions")
        )

        distribution["percentage"] = (
            distribution["sessions"]
            / len(session_windows)
            * 100
        )

        distribution["window_seconds"] = window_seconds

        distribution["dataset"] = dataset_name

        results.append(distribution)

        # ----------------------------------------------------
        # Résumé
        # ----------------------------------------------------

        one_window = (
            session_windows["n_windows"] == 1
        ).mean() * 100

        multi_window = (
            session_windows["n_windows"] > 1
        ).mean() * 100

        max_windows = (
            session_windows["n_windows"].max()
        )

        print(
            f"Sessions présentes dans une seule fenêtre : "
            f"{one_window:.2f}%"
        )

        print(
            f"Sessions traversant plusieurs fenêtres : "
            f"{multi_window:.2f}%"
        )

        print(
            f"Nombre maximal de fenêtres traversées : "
            f"{max_windows}"
        )

        print("\nDistribution :")
        print(distribution.to_string(index=False))

    result_df = pd.concat(
        results,
        ignore_index=True
    )

    result_df.to_csv(
        OUTPUT_DIR /
        f"{dataset_name}_session_window_crossing.csv",
        index=False
    )

    return result_df


# ============================================================
# 7. ANALYSE SOURCE × FENÊTRE
# ============================================================

def analyze_source_windows(df, dataset_name):

    all_results = {}

    for window_seconds in WINDOWS:

        print("\n" + "=" * 80)
        print(
            f"[{dataset_name}] SOURCE × {window_seconds}s"
        )
        print("=" * 80)

        source_window = build_source_window(
            df,
            window_seconds
        )

        all_results[window_seconds] = source_window

        # ----------------------------------------------------
        # Résumé des distributions
        # ----------------------------------------------------

        variables = {
            "rows": source_window["rows"],
            "sessions": source_window["sessions"],
        }

        if "unique_dstip" in source_window.columns:
            variables["unique_dstip"] = (
                source_window["unique_dstip"]
            )

        if "unique_dstport" in source_window.columns:
            variables["unique_dstport"] = (
                source_window["unique_dstport"]
            )

        if "unique_service" in source_window.columns:
            variables["unique_service"] = (
                source_window["unique_service"]
            )

        if "unique_proto" in source_window.columns:
            variables["unique_proto"] = (
                source_window["unique_proto"]
            )

        quantile_table = save_quantile_table(
            variables,
            OUTPUT_DIR /
            f"{dataset_name}_source_window_{window_seconds}s_quantiles.csv"
        )

        print("\nDistribution :")
        print(
            quantile_table.to_string(index=False)
        )

        # ----------------------------------------------------
        # Combien d'observations ont 1 / >1 session ?
        # ----------------------------------------------------

        one_session = (
            source_window["sessions"] == 1
        ).mean() * 100

        multi_session = (
            source_window["sessions"] > 1
        ).mean() * 100

        one_destination = np.nan
        multi_destination = np.nan

        if "unique_dstip" in source_window.columns:

            one_destination = (
                source_window["unique_dstip"] == 1
            ).mean() * 100

            multi_destination = (
                source_window["unique_dstip"] > 1
            ).mean() * 100

        print(
            f"\nObservations avec exactement 1 session : "
            f"{one_session:.2f}%"
        )

        print(
            f"Observations avec >1 session : "
            f"{multi_session:.2f}%"
        )

        if not np.isnan(one_destination):

            print(
                f"Observations avec exactement 1 destination : "
                f"{one_destination:.2f}%"
            )

            print(
                f"Observations avec >1 destination : "
                f"{multi_destination:.2f}%"
            )

        # ----------------------------------------------------
        # Concentration
        # ----------------------------------------------------

        total_rows = source_window["rows"].sum()

        sorted_obs = source_window.sort_values(
            "rows",
            ascending=False
        ).reset_index(drop=True)

        n = len(sorted_obs)

        concentration_rows = []

        for percentage in [1, 5, 10]:

            k = max(
                1,
                int(np.ceil(n * percentage / 100))
            )

            share = (
                sorted_obs.iloc[:k]["rows"].sum()
                / total_rows
                * 100
            )

            concentration_rows.append({
                "top_percentage_observations": percentage,
                "n_observations": k,
                "share_of_logs_percent": share
            })

        concentration = pd.DataFrame(
            concentration_rows
        )

        concentration["window_seconds"] = (
            window_seconds
        )

        concentration.to_csv(
            OUTPUT_DIR /
            f"{dataset_name}_source_window_{window_seconds}s_concentration.csv",
            index=False
        )

        print("\nConcentration des logs :")
        print(
            concentration.to_string(index=False)
        )

        # ----------------------------------------------------
        # Top 20
        # ----------------------------------------------------

        top20 = source_window.sort_values(
            "rows",
            ascending=False
        ).head(20)

        top20.to_csv(
            OUTPUT_DIR /
            f"{dataset_name}_source_window_{window_seconds}s_top20.csv",
            index=False
        )

    return all_results


# ============================================================
# 8. SOURCE × DESTINATION × FENÊTRE
# ============================================================

def analyze_source_destination_windows(
    df,
    dataset_name
):

    results = []

    if DST_COL not in df.columns:

        print(
            f"{dataset_name}: "
            f"'{DST_COL}' absente, analyse ignorée."
        )

        return None

    for window_seconds in WINDOWS:

        start = df["eventtime_dt"].min()

        elapsed = (
            df["eventtime_dt"] - start
        ).dt.total_seconds()

        temp = df.copy()

        temp["window_id"] = (
            elapsed // window_seconds
        ).astype(int)

        group_cols = [
            SOURCE_COL,
            DST_COL,
            "window_id"
        ]

        grouped = (
            temp.groupby(group_cols)
            .agg(
                rows=("session_key", "size"),
                sessions=("session_key", "nunique")
            )
            .reset_index()
        )

        results.append(
            {
                "dataset": dataset_name,
                "window_seconds": window_seconds,
                "observations": len(grouped),
                "sources": grouped[SOURCE_COL].nunique(),
                "destinations": grouped[DST_COL].nunique(),
                "aggregation_ratio": (
                    len(df) / len(grouped)
                ),
                "median_rows": grouped["rows"].median(),
                "p95_rows": grouped["rows"].quantile(0.95),
                "median_sessions": grouped["sessions"].median(),
                "p95_sessions": grouped["sessions"].quantile(0.95),
            }
        )

        grouped.to_csv(
            OUTPUT_DIR /
            f"{dataset_name}_source_destination_{window_seconds}s.csv",
            index=False
        )

    result = pd.DataFrame(results)

    result.to_csv(
        OUTPUT_DIR /
        f"{dataset_name}_source_destination_summary.csv",
        index=False
    )

    return result


# ============================================================
# 9. ANALYSE DE L'ACTIVITÉ DES SOURCES
# ============================================================

def analyze_source_temporal_activity(
    df,
    dataset_name
):

    results = []

    start = df["eventtime_dt"].min()

    for window_seconds in WINDOWS:

        temp = df.copy()

        elapsed = (
            temp["eventtime_dt"] - start
        ).dt.total_seconds()

        temp["window_id"] = (
            elapsed // window_seconds
        ).astype(int)

        source_activity = (
            temp.groupby(SOURCE_COL)["window_id"]
            .nunique()
            .rename("active_windows")
            .reset_index()
        )

        source_activity["window_seconds"] = (
            window_seconds
        )

        results.append(
            source_activity
        )

        distribution = (
            source_activity["active_windows"]
            .value_counts()
            .sort_index()
            .rename_axis("active_windows")
            .reset_index(name="sources")
        )

        distribution["percentage"] = (
            distribution["sources"]
            / len(source_activity)
            * 100
        )

        distribution["window_seconds"] = (
            window_seconds
        )

        distribution.to_csv(
            OUTPUT_DIR /
            f"{dataset_name}_source_activity_{window_seconds}s.csv",
            index=False
        )

        print("\n" + "-" * 80)
        print(
            f"{dataset_name} — activité des sources — "
            f"{window_seconds}s"
        )
        print("-" * 80)

        print(
            distribution.to_string(index=False)
        )

    return results


# ============================================================
# 10. COMPARAISON DES UNITÉS
# ============================================================

def build_unit_comparison(
    df,
    dataset_name,
    source_window_results,
    source_destination_summary
):

    n_logs = len(df)
    n_sessions = df["session_key"].nunique()
    n_sources = df[SOURCE_COL].nunique()

    rows = []

    # --------------------------------------------------------
    # Log
    # --------------------------------------------------------

    rows.append({
        "dataset": dataset_name,
        "unit": "log",
        "window_seconds": np.nan,
        "observations": n_logs,
        "sources": n_sources,
        "sessions": n_sessions,
        "aggregation_ratio": 1.0,
        "median_rows_per_obs": 1.0,
        "p95_rows_per_obs": 1.0,
        "median_sessions_per_obs": 1.0,
        "p95_sessions_per_obs": 1.0,
    })

    # --------------------------------------------------------
    # Session
    # --------------------------------------------------------

    rows.append({
        "dataset": dataset_name,
        "unit": "session",
        "window_seconds": np.nan,
        "observations": n_sessions,
        "sources": n_sources,
        "sessions": n_sessions,
        "aggregation_ratio": (
            n_logs / n_sessions
        ),
        "median_rows_per_obs": np.nan,
        "p95_rows_per_obs": np.nan,
        "median_sessions_per_obs": 1.0,
        "p95_sessions_per_obs": 1.0,
    })

    # --------------------------------------------------------
    # Source × fenêtre
    # --------------------------------------------------------

    for window_seconds, sw in source_window_results.items():

        rows.append({
            "dataset": dataset_name,
            "unit": "source_x_window",
            "window_seconds": window_seconds,
            "observations": len(sw),
            "sources": sw[SOURCE_COL].nunique(),
            "sessions": sw["sessions"].sum(),
            "aggregation_ratio": (
                n_logs / len(sw)
            ),
            "median_rows_per_obs": (
                sw["rows"].median()
            ),
            "p95_rows_per_obs": (
                sw["rows"].quantile(0.95)
            ),
            "median_sessions_per_obs": (
                sw["sessions"].median()
            ),
            "p95_sessions_per_obs": (
                sw["sessions"].quantile(0.95)
            ),
        })

    # --------------------------------------------------------
    # Source × destination × fenêtre
    # --------------------------------------------------------

    if source_destination_summary is not None:

        for _, row in source_destination_summary.iterrows():

            rows.append({
                "dataset": dataset_name,
                "unit": "source_x_destination_x_window",
                "window_seconds": row["window_seconds"],
                "observations": row["observations"],
                "sources": row["sources"],
                "sessions": np.nan,
                "aggregation_ratio": row["aggregation_ratio"],
                "median_rows_per_obs": row["median_rows"],
                "p95_rows_per_obs": row["p95_rows"],
                "median_sessions_per_obs": row["median_sessions"],
                "p95_sessions_per_obs": row["p95_sessions"],
            })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR /
        f"{dataset_name}_unit_comparison.csv",
        index=False
    )

    return comparison


# ============================================================
# 11. GRAPHIQUES
# ============================================================

def create_plots(
    dataset_name,
    source_window_results
):

    for window_seconds, df_window in source_window_results.items():

        # ----------------------------------------------------
        # Distribution rows / observation
        # ----------------------------------------------------

        plt.figure(figsize=(9, 5))

        plt.hist(
            np.log1p(df_window["rows"]),
            bins=50
        )

        plt.xlabel(
            "log(1 + nombre de lignes)"
        )

        plt.ylabel(
            "Nombre d'observations"
        )

        plt.title(
            f"{dataset_name} — "
            f"Distribution des lignes par source × {window_seconds}s"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"{dataset_name}_rows_source_window_{window_seconds}s.png",
            dpi=150
        )

        plt.close()

        # ----------------------------------------------------
        # Sessions / observation
        # ----------------------------------------------------

        plt.figure(figsize=(9, 5))

        plt.hist(
            np.log1p(df_window["sessions"]),
            bins=50
        )

        plt.xlabel(
            "log(1 + nombre de sessions)"
        )

        plt.ylabel(
            "Nombre d'observations"
        )

        plt.title(
            f"{dataset_name} — "
            f"Sessions par source × {window_seconds}s"
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR /
            f"{dataset_name}_sessions_source_window_{window_seconds}s.png",
            dpi=150
        )

        plt.close()

        # ----------------------------------------------------
        # Destinations
        # ----------------------------------------------------

        if "unique_dstip" in df_window.columns:

            plt.figure(figsize=(9, 5))

            plt.hist(
                np.log1p(
                    df_window["unique_dstip"]
                ),
                bins=50
            )

            plt.xlabel(
                "log(1 + destinations uniques)"
            )

            plt.ylabel(
                "Nombre d'observations"
            )

            plt.title(
                f"{dataset_name} — "
                f"Diversité destination — {window_seconds}s"
            )

            plt.tight_layout()

            plt.savefig(
                OUTPUT_DIR /
                f"{dataset_name}_dstip_source_window_{window_seconds}s.png",
                dpi=150
            )

            plt.close()


# ============================================================
# 12. RAPPORT MARKDOWN
# ============================================================

def generate_report(
    dataset_name,
    df,
    session_df,
    source_window_results,
    source_destination_summary
):

    report = []

    report.append(
        f"# Détermination de l'unité d'observation — {dataset_name}\n"
    )

    report.append("## 1. Contexte\n")

    report.append(
        "Cette analyse vise à déterminer, sur une base exploratoire, "
        "quelle unité d'observation est la plus pertinente pour "
        "la détection d'anomalies réseau. "
        "Aucun modèle de Machine Learning n'est entraîné à cette étape.\n"
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    start = df["eventtime_dt"].min()
    end = df["eventtime_dt"].max()

    duration = (
        end - start
    ).total_seconds()

    report.append("## 2. Structure du jeu de données\n")

    report.append(
        f"- Nombre de logs : **{len(df):,}**\n"
    )

    report.append(
        f"- Nombre de sessions uniques : "
        f"**{df['session_key'].nunique():,}**\n"
    )

    report.append(
        f"- Nombre de sources : "
        f"**{df[SOURCE_COL].nunique():,}**\n"
    )

    report.append(
        f"- Début : **{start}**\n"
    )

    report.append(
        f"- Fin : **{end}**\n"
    )

    report.append(
        f"- Durée totale : **{duration:.2f} s**\n"
    )

    # --------------------------------------------------------
    # Session
    # --------------------------------------------------------

    report.append(
        "\n## 3. Analyse de l'unité session\n"
    )

    session_stats = quantile_summary(
        session_df["rows"]
    )

    report.append(
        f"- Médiane des logs par session : "
        f"**{session_stats['median']:.2f}**\n"
    )

    report.append(
        f"- P95 des logs par session : "
        f"**{session_stats['p95']:.2f}**\n"
    )

    report.append(
        f"- Maximum : "
        f"**{session_stats['max']:.2f}**\n"
    )

    # --------------------------------------------------------
    # Windows
    # --------------------------------------------------------

    report.append(
        "\n## 4. Analyse source × fenêtre temporelle\n"
    )

    for window_seconds, sw in source_window_results.items():

        report.append(
            f"\n### Fenêtre de {window_seconds} secondes\n"
        )

        report.append(
            f"- Nombre d'observations : **{len(sw):,}**\n"
        )

        report.append(
            f"- Ratio d'agrégation : "
            f"**{len(df) / len(sw):.2f}**\n"
        )

        report.append(
            f"- Médiane des lignes par observation : "
            f"**{sw['rows'].median():.2f}**\n"
        )

        report.append(
            f"- P95 des lignes par observation : "
            f"**{sw['rows'].quantile(.95):.2f}**\n"
        )

        report.append(
            f"- Médiane des sessions par observation : "
            f"**{sw['sessions'].median():.2f}**\n"
        )

        report.append(
            f"- P95 des sessions par observation : "
            f"**{sw['sessions'].quantile(.95):.2f}**\n"
        )

        if "unique_dstip" in sw.columns:

            report.append(
                f"- Médiane des destinations uniques : "
                f"**{sw['unique_dstip'].median():.2f}**\n"
            )

            report.append(
                f"- P95 des destinations uniques : "
                f"**{sw['unique_dstip'].quantile(.95):.2f}**\n"
            )

    # --------------------------------------------------------
    # Conclusion méthodologique
    # --------------------------------------------------------

    report.append(
        "\n## 5. Critères à utiliser pour la décision finale\n"
    )

    report.append(
        """
La sélection finale de l'unité d'observation ne doit pas être
effectuée uniquement sur le nombre d'observations obtenu après
agrégation.

Les critères à examiner sont :

1. **Granularité comportementale**  
   L'unité doit représenter un comportement réseau suffisamment
   cohérent pour permettre la construction de variables pertinentes.

2. **Réduction de la redondance**  
   L'agrégation doit réduire les répétitions introduites par les
   mises à jour de sessions sans supprimer excessivement
   l'information utile.

3. **Contexte temporel**  
   Une fenêtre temporelle doit être suffisamment courte pour
   conserver les variations rapides du trafic mais suffisamment
   longue pour observer un comportement.

4. **Diversité des destinations**  
   Une unité intéressante doit permettre de distinguer un accès
   isolé d'un comportement caractérisé par une multiplication
   des destinations.

5. **Diversité des sessions**  
   Il faut vérifier si les observations représentent réellement
   plusieurs sessions ou restent essentiellement équivalentes
   à une seule session.

6. **Sessions traversant plusieurs fenêtres**  
   Une fragmentation excessive d'une même session entre plusieurs
   observations peut constituer un inconvénient.

7. **Concentration**  
   Quelques sources très actives ne doivent pas dominer
   artificiellement l'ensemble des observations.

8. **Compatibilité avec la détection d'anomalies**  
   L'unité doit permettre de construire des caractéristiques
   comportementales adaptées à un algorithme non supervisé tel
   qu'Isolation Forest.

La décision finale doit donc être prise après comparaison des
résultats de cette exploration et non avant celle-ci.
"""
    )

    output_file = (
        OUTPUT_DIR /
        f"{dataset_name}_observation_unit_report.md"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "\n".join(report)
        )

    return output_file


# ============================================================
# 13. PIPELINE PRINCIPAL
# ============================================================

all_comparisons = []

for dataset_name, path in DATASETS.items():

    print("\n\n")
    print("#" * 100)
    print(f"# DATASET : {dataset_name}")
    print("#" * 100)

    # --------------------------------------------------------
    # Chargement
    # --------------------------------------------------------

    df = load_dataset(
        dataset_name,
        path
    )

    # --------------------------------------------------------
    # VALIDATION CRITIQUE
    # --------------------------------------------------------

    expected_sessions = df["session_key"].nunique()

    assert (
        expected_sessions ==
        df["session_key"].nunique()
    ), (
        f"{dataset_name}: incohérence dans le nombre "
        f"de sessions."
    )

    # --------------------------------------------------------
    # Session
    # --------------------------------------------------------

    session_df = analyze_sessions(
        df,
        dataset_name
    )

    # Vérification
    assert (
        len(session_df) ==
        df["session_key"].nunique()
    ), (
        f"{dataset_name}: le nombre de sessions dans "
        f"session_df ne correspond pas au dataframe."
    )

    # --------------------------------------------------------
    # Session × fenêtre
    # --------------------------------------------------------

    crossing = analyze_session_window_crossing(
        df,
        dataset_name
    )

    # --------------------------------------------------------
    # Source × fenêtre
    # --------------------------------------------------------

    source_window_results = analyze_source_windows(
        df,
        dataset_name
    )

    # --------------------------------------------------------
    # Source × destination × fenêtre
    # --------------------------------------------------------

    source_destination_summary = (
        analyze_source_destination_windows(
            df,
            dataset_name
        )
    )

    # --------------------------------------------------------
    # Activité temporelle des sources
    # --------------------------------------------------------

    analyze_source_temporal_activity(
        df,
        dataset_name
    )

    # --------------------------------------------------------
    # Comparaison globale
    # --------------------------------------------------------

    comparison = build_unit_comparison(
        df,
        dataset_name,
        source_window_results,
        source_destination_summary
    )

    all_comparisons.append(
        comparison
    )

    print("\n")
    print("=" * 80)
    print(
        f"COMPARAISON DES UNITÉS — {dataset_name}"
    )
    print("=" * 80)

    print(
        comparison.to_string(index=False)
    )

    # --------------------------------------------------------
    # Graphiques
    # --------------------------------------------------------

    create_plots(
        dataset_name,
        source_window_results
    )

    # --------------------------------------------------------
    # Rapport
    # --------------------------------------------------------

    report_file = generate_report(
        dataset_name,
        df,
        session_df,
        source_window_results,
        source_destination_summary
    )

    print(
        f"\nRapport généré : {report_file}"
    )


# ============================================================
# 14. COMPARAISON TRAFFIC1 / TRAFFIC2
# ============================================================

global_comparison = pd.concat(
    all_comparisons,
    ignore_index=True
)

global_comparison.to_csv(
    OUTPUT_DIR /
    "Traffic1_Traffic2_unit_comparison.csv",
    index=False
)

print("\n\n")
print("#" * 100)
print("# COMPARAISON GLOBALE TRAFFIC1 / TRAFFIC2")
print("#" * 100)

print(
    global_comparison.to_string(index=False)
)

print("\n")
print("=" * 100)
print("ANALYSE V3 TERMINÉE")
print("=" * 100)

print(
    f"\nTous les résultats sont disponibles dans :\n"
    f"{OUTPUT_DIR}"
)