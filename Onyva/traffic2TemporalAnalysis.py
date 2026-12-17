
from pathlib import Path
import pandas as pd

BASE_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
)

INPUT = (
    BASE_DIR / "data_filtered" / "final_test"
    / "traffic2_final_results.parquet"
)

OUT = (
    BASE_DIR / "data_filtered" / "final_test"
    / "investigation"
)
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.133472

df = pd.read_parquet(INPUT)
df["detected"] = df["anomaly_score"] >= THRESHOLD

# Conversion robuste de l'horodatage.
# eventtime_dt est prioritaire s'il est déjà présent.
if "eventtime_dt" in df.columns:
    df["timestamp"] = pd.to_datetime(
        df["eventtime_dt"], errors="coerce", utc=True
    )
elif "eventtime" in df.columns:
    # Ne pas supposer l'unité d'eventtime sans la vérifier.
    # eventtime_dt devrait normalement être privilégié.
    raise ValueError(
        "eventtime_dt absent : vérifier l'unité de eventtime "
        "avant de convertir."
    )
else:
    raise ValueError("Aucune colonne temporelle exploitable.")

df = df.dropna(subset=["timestamp"]).copy()

# 1. Activité par tranche de 5 minutes
df["time_bin"] = df["timestamp"].dt.floor("5min")

temporal = (
    df.groupby("time_bin")
    .agg(
        total_sessions=("detected", "size"),
        detected_sessions=("detected", "sum"),
        median_score=("anomaly_score", "median"),
        max_score=("anomaly_score", "max"),
    )
    .reset_index()
)

temporal["detection_rate_pct"] = (
    100 * temporal["detected_sessions"]
    / temporal["total_sessions"]
)

temporal.to_csv(
    OUT / "traffic2_temporal_5min.csv",
    index=False,
    encoding="utf-8-sig"
)

# 2. Chronologie des seuls PING signalés
ping = df[
    (df["detected"])
    & (df["service"].astype(str) == "PING")
].copy()

if not ping.empty:
    ping["time_bin"] = ping["timestamp"].dt.floor("5min")

    ping_temporal = (
        ping.groupby("time_bin")
        .agg(
            detected_ping_sessions=("anomaly_score", "size"),
            median_score=("anomaly_score", "median"),
            max_score=("anomaly_score", "max"),
            unique_sources=("srcip", "nunique"),
            unique_destinations=("dstip", "nunique"),
        )
        .reset_index()
    )

    ping_temporal.to_csv(
        OUT / "traffic2_ping_temporal_5min.csv",
        index=False,
        encoding="utf-8-sig"
    )

# 3. Chronologie de TCP_9300 signalé
tcp9300 = df[
    (df["detected"])
    & (df["service"].astype(str) == "TCP_9300")
].copy()

if not tcp9300.empty:
    tcp9300["time_bin"] = tcp9300["timestamp"].dt.floor("5min")

    tcp_temporal = (
        tcp9300.groupby("time_bin")
        .agg(
            detected_sessions=("anomaly_score", "size"),
            unique_sources=("srcip", "nunique"),
            unique_destinations=("dstip", "nunique"),
            median_score=("anomaly_score", "median"),
            max_score=("anomaly_score", "max"),
        )
        .reset_index()
    )

    tcp_temporal.to_csv(
        OUT / "traffic2_tcp9300_temporal_5min.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n=== Périodes avec le plus de détections ===")
print(
    temporal.sort_values(
        "detected_sessions", ascending=False
    ).head(15).to_string(index=False)
)

print("\n=== Périodes PING à examiner ===")
if not ping.empty:
    print(
        ping_temporal.sort_values(
            "detected_ping_sessions", ascending=False
        ).head(10).to_string(index=False)
    )

print("\n=== Périodes TCP_9300 à examiner ===")
if not tcp9300.empty:
    print(
        tcp_temporal.sort_values(
            "detected_sessions", ascending=False
        ).head(10).to_string(index=False)
    )

print(f"\nFichiers temporels enregistrés dans : {OUT}")
