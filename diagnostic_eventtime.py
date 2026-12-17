import pandas as pd
from pathlib import Path

TRAFFIC1_PATH = Path("D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic1.parquet")
TRAFFIC2_PATH = Path("D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic2.parquet")


def inspect_eventtime(path, name):

    print("=" * 80)
    print(name)
    print("=" * 80)

    df = pd.read_parquet(path)

    print("\nColonnes contenant 'time' ou 'date' :")

    time_cols = [
        c for c in df.columns
        if "time" in c.lower()
        or "date" in c.lower()
    ]

    print(time_cols)

    print("\nTypes :")

    for col in time_cols:
        print(
            f"\n--- {col} ---"
        )
        print("dtype :", df[col].dtype)
        print("non-null :", df[col].notna().sum())
        print("unique :", df[col].nunique())

        print("Exemples :")
        print(
            df[col]
            .dropna()
            .head(10)
            .tolist()
        )

    if "eventtime" in df.columns:

        print("\n\nEVENTTIME DÉTAILLÉ")
        print("-" * 80)

        print("dtype :", df["eventtime"].dtype)

        print(
            df["eventtime"]
            .head(20)
            .to_string()
        )

        print("\nValeurs uniques exemples :")

        print(
            df["eventtime"]
            .dropna()
            .astype(str)
            .head(20)
            .tolist()
        )


inspect_eventtime(
    TRAFFIC1_PATH,
    "Traffic1"
)

inspect_eventtime(
    TRAFFIC2_PATH,
    "Traffic2"
)