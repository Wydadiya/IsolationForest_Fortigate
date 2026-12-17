import pandas as pd
from pathlib import Path


# ============================================================
# 1. CHEMINS DES FICHIERS
# ============================================================

TRAFFIC1 = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\data_filtered\Traffic1_VDOM_WEB.parquet"
)

TRAFFIC2 = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\data_filtered\Traffic2_VDOM_WEB.parquet"
)


# ============================================================
# 2. PARAMÈTRES
# ============================================================

COLS_TO_CHECK = [
    "duration",
    "sentbyte",
    "rcvdbyte",
    "sentpkt",
    "rcvdpkt"
]

REQUIRED_COLS = [
    "sessionid",
    "eventtime",
    "logid"
] + COLS_TO_CHECK


# ============================================================
# 3. FONCTION D'ANALYSE
# ============================================================

def analyse_logid(path):
    print("\n" + "=" * 80)
    print(f"FICHIER : {path.name}")
    print("=" * 80)

    # --------------------------------------------------------
    # Chargement
    # --------------------------------------------------------

    df = pd.read_parquet(path)

    print(f"\nNombre de lignes : {len(df):,}")
    print(f"Nombre de colonnes : {len(df.columns)}")

    # Vérification colonnes
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]

    if missing_cols:
        print("\nERREUR : colonnes absentes :")
        print(missing_cols)
        return

    # --------------------------------------------------------
    # Conversion eventtime
    # --------------------------------------------------------

    df["eventtime_num"] = pd.to_numeric(
        df["eventtime"],
        errors="coerce"
    )

    df["eventtime_dt"] = pd.to_datetime(
        df["eventtime_num"],
        unit="ns",
        errors="coerce",
        utc=True
    )

    # --------------------------------------------------------
    # Tri temporel par session
    # --------------------------------------------------------

    df = df.sort_values(
        ["sessionid", "eventtime_num"]
    ).copy()

    # ========================================================
    # A. DISTRIBUTION DES LOGID
    # ========================================================

    print("\n" + "-" * 80)
    print("A. DISTRIBUTION DES LOGID")
    print("-" * 80)

    logid_counts = (
        df["logid"]
        .value_counts(dropna=False)
        .rename_axis("logid")
        .reset_index(name="nb_lignes")
    )

    logid_counts["pourcentage"] = (
        logid_counts["nb_lignes"] / len(df) * 100
    ).round(2)

    print(logid_counts.to_string(index=False))

    # ========================================================
    # B. SEQUENCES DE LOGID PAR SESSION
    # ========================================================

    print("\n" + "-" * 80)
    print("B. SEQUENCES DE LOGID PAR SESSION")
    print("-" * 80)

    sequences = (
        df.groupby("sessionid")["logid"]
        .apply(lambda x: " → ".join(x.astype(str)))
        .value_counts()
        .rename_axis("sequence_logid")
        .reset_index(name="nb_sessions")
    )

    nb_sessions = df["sessionid"].nunique()

    sequences["pourcentage"] = (
        sequences["nb_sessions"] / nb_sessions * 100
    ).round(2)

    print(f"\nNombre de sessions : {nb_sessions:,}")
    print("\nSéquences observées :")
    print(sequences.to_string(index=False))

    # ========================================================
    # C. LOGID FINAL DE CHAQUE SESSION
    # ========================================================

    print("\n" + "-" * 80)
    print("C. LOGID FINAL DE CHAQUE SESSION")
    print("-" * 80)

    last_logid = (
        df.groupby("sessionid")
        .tail(1)["logid"]
        .value_counts()
        .rename_axis("logid_final")
        .reset_index(name="nb_sessions")
    )

    last_logid["pourcentage"] = (
        last_logid["nb_sessions"] / nb_sessions * 100
    ).round(2)

    print(last_logid.to_string(index=False))

    # ========================================================
    # D. LOGID FINAL SELON LA SEQUENCE
    # ========================================================

    print("\n" + "-" * 80)
    print("D. SEQUENCE + LOGID FINAL")
    print("-" * 80)

    session_info = (
        df.groupby("sessionid")
        .agg(
            sequence_logid=(
                "logid",
                lambda x: " → ".join(x.astype(str))
            ),
            nb_lignes=("logid", "size")
        )
        .reset_index()
    )

    final_logid = (
        df.groupby("sessionid")
        .tail(1)[["sessionid", "logid"]]
        .rename(columns={"logid": "logid_final"})
    )

    session_info = session_info.merge(
        final_logid,
        on="sessionid",
        how="left"
    )

    sequence_final = (
        session_info
        .groupby(
            ["sequence_logid", "logid_final"]
        )
        .size()
        .reset_index(name="nb_sessions")
        .sort_values("nb_sessions", ascending=False)
    )

    print(sequence_final.to_string(index=False))

    # ========================================================
    # E. VALEURS DES VARIABLES PAR LOGID
    # ========================================================

    print("\n" + "-" * 80)
    print("E. MISSINGNESS ET VALEURS PAR LOGID")
    print("-" * 80)

    for logid_value, group in df.groupby("logid", dropna=False):

        print(f"\n### LOGID = {logid_value}")
        print(f"Nombre de lignes : {len(group):,}")

        rows = []

        for col in COLS_TO_CHECK:

            missing_pct = group[col].isna().mean() * 100

            rows.append({
                "variable": col,
                "missing_%": round(missing_pct, 2),
                "nb_valeurs": group[col].notna().sum()
            })

        result = pd.DataFrame(rows)

        print(result.to_string(index=False))

    # ========================================================
    # F. POUR LES SESSIONS MULTI-LIGNES :
    #    COMPARER PREMIERE / DERNIERE VALEUR
    # ========================================================

    print("\n" + "-" * 80)
    print("F. SESSIONS MULTI-LIGNES : PREMIERE VS DERNIERE VALEUR")
    print("-" * 80)

    session_sizes = (
        df.groupby("sessionid")
        .size()
    )

    multi_sessions = session_sizes[
        session_sizes >= 2
    ].index

    df_multi = df[
        df["sessionid"].isin(multi_sessions)
    ].copy()

    print(
        f"\nSessions avec >=2 lignes : "
        f"{len(multi_sessions):,}"
    )

    if len(multi_sessions) > 0:

        first_rows = (
            df_multi
            .groupby("sessionid")
            .head(1)
            .set_index("sessionid")
        )

        last_rows = (
            df_multi
            .groupby("sessionid")
            .tail(1)
            .set_index("sessionid")
        )

        for col in COLS_TO_CHECK:

            first = pd.to_numeric(
                first_rows[col],
                errors="coerce"
            )

            last = pd.to_numeric(
                last_rows[col],
                errors="coerce"
            )

            valid = first.notna() & last.notna()

            if valid.sum() == 0:
                continue

            equal = (
                first[valid] == last[valid]
            ).sum()

            changed = (
                first[valid] != last[valid]
            ).sum()

            print(f"\nVariable : {col}")
            print(f"  Comparaisons valides : {valid.sum():,}")
            print(f"  Identiques            : {equal:,}")
            print(f"  Différentes           : {changed:,}")

    # ========================================================
    # G. VERIFICATION DE LA MONOTONICITE
    # ========================================================

    print("\n" + "-" * 80)
    print("G. MONOTONICITE DES VALEURS PAR SESSION")
    print("-" * 80)

    for col in COLS_TO_CHECK:

        numeric = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        temp = df.copy()
        temp["_value"] = numeric

        def check_monotonic(group):
            values = group["_value"].dropna()

            if len(values) < 2:
                return None

            return values.is_monotonic_increasing

        result = (
            temp.groupby("sessionid")
            .apply(check_monotonic, include_groups=False)
            .dropna()
        )

        if len(result) == 0:
            continue

        pct_monotonic = result.mean() * 100

        print(
            f"{col:12s} : "
            f"{pct_monotonic:.2f}% des sessions multi-valeurs "
            f"sont non-décroissantes"
        )

    # ========================================================
    # H. CAS PARTICULIERS : 11 -> 13
    # ========================================================

    print("\n" + "-" * 80)
    print("H. CAS 11 → 13")
    print("-" * 80)

    seq_11_13 = session_info[
        session_info["sequence_logid"] == "11 → 13"
    ]

    print(
        f"Nombre de sessions 11 → 13 : "
        f"{len(seq_11_13):,}"
    )

    if len(seq_11_13) > 0:

        ids = seq_11_13["sessionid"]

        subset = df[
            df["sessionid"].isin(ids)
        ][
            [
                "sessionid",
                "eventtime_dt",
                "logid"
            ] + COLS_TO_CHECK
        ]

        print("\nExemples :")
        print(
            subset
            .head(20)
            .to_string(index=False)
        )

    # ========================================================
    # I. CAS AVEC LOGID 20
    # ========================================================

    print("\n" + "-" * 80)
    print("I. SESSIONS CONTENANT LOGID 20")
    print("-" * 80)

    sessions_20 = (
        df.loc[df["logid"].astype(str) == "0000000020", "sessionid"]
        .unique()
    )

    print(
        f"Sessions contenant logid 20 : "
        f"{len(sessions_20):,}"
    )

    if len(sessions_20) > 0:

        examples_20 = (
            df[df["sessionid"].isin(sessions_20)]
            [
                [
                    "sessionid",
                    "eventtime_dt",
                    "logid"
                ] + COLS_TO_CHECK
            ]
            .head(30)
        )

        print("\nExemples :")
        print(examples_20.to_string(index=False))

    # ========================================================
    # J. EXPORT DES SEQUENCES
    # ========================================================

    output_path = path.with_name(
        path.stem + "_logid_analysis.csv"
    )

    sequences.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 80)
    print(f"Analyse terminée.")
    print(f"Résultat exporté : {output_path}")
    print("=" * 80)


# ============================================================
# 4. EXECUTION
# ============================================================

analyse_logid(TRAFFIC1)
analyse_logid(TRAFFIC2)