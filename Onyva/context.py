"""
Ajout des features de contexte temporel par source IP.
Fenêtres : 10s et 30s.

Le contexte utilise uniquement les sessions précédentes
de la même source IP qui sont déjà terminées avant le début
de la session courante.

Pour une session i :

C_h(i) = {j :
    srcip_j = srcip_i
    et
    t_i - h <= session_end_j < t_i
}

où t_i = session_start_time_i.
"""

import pandas as pd
import numpy as np


CONTEXT_WINDOWS = {
    "10s": pd.Timedelta(seconds=10),
    "30s": pd.Timedelta(seconds=30),
}


def add_context_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # --------------------------------------------------
    # 1. Vérifications
    # --------------------------------------------------

    required = [
        "srcip",
        "dstip",
        "dstport",
        "session_start_time",
        "session_end_time",
        "sentbyte",
        "rcvdbyte",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Colonnes manquantes : {missing}"
        )

    # --------------------------------------------------
    # 2. Types
    # --------------------------------------------------

    df["session_start_time"] = pd.to_datetime(
        df["session_start_time"],
        utc=True,
        errors="coerce",
    )

    df["session_end_time"] = pd.to_datetime(
        df["session_end_time"],
        utc=True,
        errors="coerce",
    )

    df["sentbyte"] = pd.to_numeric(
        df["sentbyte"],
        errors="coerce",
    )

    df["rcvdbyte"] = pd.to_numeric(
        df["rcvdbyte"],
        errors="coerce",
    )

    # --------------------------------------------------
    # 3. Vérification des timestamps
    # --------------------------------------------------

    if df["session_start_time"].isna().any():
        raise ValueError(
            "Certaines sessions ont un session_start_time invalide."
        )

    if df["session_end_time"].isna().any():
        raise ValueError(
            "Certaines sessions ont un session_end_time invalide."
        )

    # --------------------------------------------------
    # 4. Index original
    # --------------------------------------------------

    df["_original_index"] = np.arange(len(df))

    # --------------------------------------------------
    # 5. Tri par source + fin de session
    # --------------------------------------------------

    df = df.sort_values(
        ["srcip", "session_end_time"],
        kind="mergesort",
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 6. Calcul des fenêtres
    # --------------------------------------------------

    for name, window in CONTEXT_WINDOWS.items():

        sessions_count = np.zeros(
            len(df),
            dtype=np.int32,
        )

        unique_dstip = np.zeros(
            len(df),
            dtype=np.int32,
        )

        unique_dstport = np.zeros(
            len(df),
            dtype=np.int32,
        )

        sentbyte_sum = np.zeros(
            len(df),
            dtype=np.float64,
        )

        rcvdbyte_sum = np.zeros(
            len(df),
            dtype=np.float64,
        )

        # --------------------------------------------------
        # Source par source
        # --------------------------------------------------

        for srcip, group_idx in df.groupby(
            "srcip",
            sort=False
        ).groups.items():

            idx = np.asarray(group_idx)

            starts = (
                df.loc[idx, "session_start_time"]
                .values
            )

            ends = (
                df.loc[idx, "session_end_time"]
                .values
            )

            dstips = (
                df.loc[idx, "dstip"]
                .values
            )

            dstports = (
                df.loc[idx, "dstport"]
                .values
            )

            sent = (
                pd.to_numeric(
                    df.loc[idx, "sentbyte"],
                    errors="coerce",
                )
                .fillna(0)
                .values
            )

            received = (
                pd.to_numeric(
                    df.loc[idx, "rcvdbyte"],
                    errors="coerce",
                )
                .fillna(0)
                .values
            )

            # --------------------------------------------------
            # Session courante
            # --------------------------------------------------

            for local_pos, current_idx in enumerate(idx):

                t_start = starts[local_pos]

                lower_bound = (
                    t_start - window
                )

                # IMPORTANT :
                # uniquement les sessions déjà terminées
                # avant le début de la session courante
                mask = (
                    (ends >= lower_bound)
                    &
                    (ends < t_start)
                )

                sessions_count[current_idx] = (
                    mask.sum()
                )

                if mask.any():

                    unique_dstip[current_idx] = (
                        pd.Series(
                            dstips[mask]
                        ).nunique()
                    )

                    unique_dstport[current_idx] = (
                        pd.Series(
                            dstports[mask]
                        ).nunique()
                    )

                    sentbyte_sum[current_idx] = (
                        sent[mask].sum()
                    )

                    rcvdbyte_sum[current_idx] = (
                        received[mask].sum()
                    )

        # --------------------------------------------------
        # 7. Ajout des features
        # --------------------------------------------------

        df[f"src_sessions_{name}"] = (
            sessions_count
        )

        df[f"src_unique_dstip_{name}"] = (
            unique_dstip
        )

        df[f"src_unique_dstport_{name}"] = (
            unique_dstport
        )

        df[f"src_sentbyte_{name}"] = (
            sentbyte_sum
        )

        df[f"src_rcvdbyte_{name}"] = (
            rcvdbyte_sum
        )

        # --------------------------------------------------
        # 8. Upload ratio
        # --------------------------------------------------

        total = (
            df[f"src_sentbyte_{name}"]
            +
            df[f"src_rcvdbyte_{name}"]
        )

        df[f"upload_ratio_{name}"] = np.where(
            total > 0,
            df[f"src_sentbyte_{name}"] / total,
            0.0,
        )

    # --------------------------------------------------
    # 9. Recent share
    # --------------------------------------------------
    #
    # Pas de EPS :
    #
    # X10 / X30 si X30 > 0
    # 0 sinon
    #
    # Cela permet d'avoir exactement 1 lorsque
    # X10 == X30.
    # --------------------------------------------------

    df["session_recent_share"] = np.where(
        df["src_sessions_30s"] > 0,
        (
            df["src_sessions_10s"]
            /
            df["src_sessions_30s"]
        ),
        0.0,
    )

    df["dstip_recent_share"] = np.where(
        df["src_unique_dstip_30s"] > 0,
        (
            df["src_unique_dstip_10s"]
            /
            df["src_unique_dstip_30s"]
        ),
        0.0,
    )

    df["dstport_recent_share"] = np.where(
        df["src_unique_dstport_30s"] > 0,
        (
            df["src_unique_dstport_10s"]
            /
            df["src_unique_dstport_30s"]
        ),
        0.0,
    )

    # --------------------------------------------------
    # 10. Contrôle des ratios
    # --------------------------------------------------

    ratio_cols = [
        "session_recent_share",
        "dstip_recent_share",
        "dstport_recent_share",
        "upload_ratio_10s",
        "upload_ratio_30s",
    ]

    for col in ratio_cols:

        if not df[col].between(
            0,
            1,
            inclusive="both",
        ).all():

            raise ValueError(
                f"Valeurs hors [0,1] détectées dans {col}"
            )

    # --------------------------------------------------
    # 11. Restauration de l'ordre initial
    # --------------------------------------------------

    df = (
        df
        .sort_values("_original_index")
        .drop(columns="_original_index")
        .reset_index(drop=True)
    )

    return df