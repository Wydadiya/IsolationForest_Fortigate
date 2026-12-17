import pandas as pd
from pathlib import Path

BASE = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
    r"\data_filtered\final_test"
)
OUT = BASE / "investigation"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(BASE / "traffic2_final_results.parquet")
df["eventtime_dt"] = pd.to_datetime(
    df["eventtime_dt"], utc=True, errors="coerce"
)
df = df.dropna(subset=["eventtime_dt"]).copy()

# Fenêtres prioritaires de 10 secondes, en UTC
hot_windows = [
    pd.Timestamp("2026-08-05 09:05:00", tz="UTC"),
    pd.Timestamp("2026-08-05 09:05:40", tz="UTC"),
    pd.Timestamp("2026-08-05 09:06:20", tz="UTC"),
    pd.Timestamp("2026-08-05 09:07:00", tz="UTC"),
    pd.Timestamp("2026-08-05 09:07:10", tz="UTC"),
]

df["time_bin"] = df["eventtime_dt"].dt.floor("10s")
hot = df[df["time_bin"].isin(hot_windows)].copy()
det = hot[hot["anomaly"].astype(bool)].copy()

print("Sessions dans les fenêtres prioritaires :", len(hot))
print("Sessions détectées dans ces fenêtres :", len(det))

# Répartition des détections par fenêtre et service
service_cols = ["time_bin", "service"]
if all(c in det.columns for c in service_cols):
    by_service = (
        det.groupby(service_cols, dropna=False)
        .agg(
            detections=("anomaly", "size"),
            score_median=("anomaly_score", "median"),
            score_max=("anomaly_score", "max"),
            sources=("srcip", "nunique"),
            destinations=("dstip", "nunique"),
        )
        .reset_index()
        .sort_values("detections", ascending=False)
    )
    by_service.to_csv(
        OUT / "traffic2_hot_windows_services.csv", index=False
    )
    print("\n=== Services détectés par fenêtre ===")
    print(by_service.head(25).to_string(index=False))

# Sources les plus fréquentes parmi les détections
if "srcip" in det.columns:
    by_source = (
        det.groupby("srcip", dropna=False)
        .agg(
            detections=("anomaly", "size"),
            score_max=("anomaly_score", "max"),
            destinations=("dstip", "nunique"),
            services=("service", "nunique"),
        )
        .reset_index()
        .sort_values("detections", ascending=False)
    )
    by_source.to_csv(
        OUT / "traffic2_hot_windows_sources.csv", index=False
    )
    print("\n=== Sources les plus fréquentes ===")
    print(by_source.head(20).to_string(index=False))

print("\nRésultats enregistrés dans :", OUT)