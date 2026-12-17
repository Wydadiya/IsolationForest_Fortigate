import pandas as pd
from pathlib import Path

OUT_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
    r"\data_filtered\final_test\investigation"
)

df = pd.read_parquet(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
    r"\data_filtered\final_test\traffic2_final_results.parquet"
)

df["eventtime_dt"] = pd.to_datetime(
    df["eventtime_dt"], utc=True, errors="coerce"
)
df = df.dropna(subset=["eventtime_dt"]).copy()

for interval in ["30s", "10s"]:
    df["time_bin"] = df["eventtime_dt"].dt.floor(interval)

    summary = (
        df.groupby("time_bin")
        .agg(
            total_sessions=("anomaly", "size"),
            detected_sessions=("anomaly", "sum"),
            median_score=("anomaly_score", "median"),
            max_score=("anomaly_score", "max"),
        )
        .reset_index()
    )

    summary["detection_rate_pct"] = (
        100 * summary["detected_sessions"]
        / summary["total_sessions"]
    )

    summary.to_csv(
        OUT_DIR / f"traffic2_temporal_{interval}.csv",
        index=False
    )

    print(f"\n=== Fenêtres de {interval} les plus suspectes ===")
    print(
        summary.sort_values(
            ["detected_sessions", "detection_rate_pct"],
            ascending=False
        ).head(15).to_string(index=False)
    )