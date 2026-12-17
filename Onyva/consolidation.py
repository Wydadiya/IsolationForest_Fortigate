"""
Consolidation des logs Fortinet en sessions.
Une session = (devid, vd, sessionid)
"""

import pandas as pd
import numpy as np

NUMERIC_CUMULATIVE = [
    "duration",
    "sentbyte",
    "rcvdbyte",
    "sentpkt",
    "rcvdpkt",
]


def consolidate_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Consolide les lignes de logs bruts en une ligne par session.

    - Prend la dernière ligne de chaque session
    - Récupère la dernière valeur valide des compteurs cumulatifs
    - Calcule session_start_time / session_end_time
    - Ajoute les indicateurs has_final_log / has_failure_log / n_log_lines
    """
    df = df.copy()

    # --------------------------------------------------
    # 1. Conversions
    # --------------------------------------------------
    df["eventtime_ns"] = pd.to_numeric(df["eventtime"], errors="coerce")
    df["eventtime_dt"] = pd.to_datetime(
        df["eventtime_ns"],
        unit="ns",
        errors="coerce",
        utc=True,
    )

    for col in NUMERIC_CUMULATIVE:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # On enlève les lignes sans timestamp valide
    df = df.dropna(subset=["eventtime_dt"])

    # --------------------------------------------------
    # 2. Tri chronologique (stable)
    # --------------------------------------------------
    df = df.sort_values(
        ["devid", "vd", "sessionid", "eventtime_dt"],
        kind="mergesort",
    )

    session_key = ["devid", "vd", "sessionid"]

    # --------------------------------------------------
    # 3. Dernière ligne de chaque session
    # --------------------------------------------------
    last = (
        df.groupby(session_key, sort=False, dropna=False)
        .tail(1)
        .copy()
    )

    # --------------------------------------------------
    # 4. Dernière valeur valide des compteurs
    # --------------------------------------------------
    for col in NUMERIC_CUMULATIVE:
        mask = df[col].notna()

        last_valid = (
            df[mask]
            .groupby(session_key, sort=False)
            .tail(1)
            .set_index(session_key)[col]
        )

        last = last.set_index(session_key)
        last[col] = last.index.map(last_valid)
        last = last.reset_index()

    # --------------------------------------------------
    # 5. Indicateurs structurels + temps de début / fin
    # --------------------------------------------------
    logid_str = df["logid"].astype(str)

    stats = (
        df.assign(
            is_final=logid_str.eq("0000000013"),
            is_failure=logid_str.eq("0000000011"),
        )
        .groupby(session_key, sort=False)
        .agg(
            session_start_time=("eventtime_dt", "min"),
            session_end_time=("eventtime_dt", "max"),
            has_final_log=("is_final", "any"),
            has_failure_log=("is_failure", "any"),
            n_log_lines=("logid", "size"),
        )
        .astype({
            "has_final_log": "int8",
            "has_failure_log": "int8",
        })
    )

    # Jointure
    last = last.set_index(session_key)
    last = last.join(stats)
    last = last.reset_index()

    # --------------------------------------------------
    # 6. Tri final
    # --------------------------------------------------
    last = last.sort_values("session_start_time").reset_index(drop=True)

    return last
