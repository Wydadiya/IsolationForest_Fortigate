# -*- coding: utf-8 -*-
"""
Exploration de l'unité d'observation pour Traffic1_WEB et Traffic2_WEB.
Aucun entraînement ML, aucune modification des fichiers sources.
Dépendances : pandas, numpy, matplotlib, pyarrow (pour Parquet).
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ========= CONFIGURATION : MODIFIER CES DEUX CHEMINS =========
TRAIN_PATH = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic1.parquet")
TEST_PATH  = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic2.parquet")
OUT = Path("rapport_unite_observation")
WINDOWS_SECONDS = [10, 30, 60]
TOP_N = 30

SESSION = "sessionid"
SRCIP = "srcip"
DSTIP = "dstip"
SRCPORT = "srcport"
DSTPORT = "dstport"
PROTO = "proto"
LOGID = "logid"
ACTION = "action"
VDOM = "vd"
DEVICE = "devid"


def save_json(obj, path):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if pd.isna(x):
            return None
        if isinstance(x, (pd.Timestamp,)):
            return x.isoformat()
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def pct(a, b):
    return round(100 * a / b, 4) if b else None


def parse_timestamp(df):
    # Priorité aux colonnes date + time, déjà validées dans les analyses précédentes.
    if {"date", "time"}.issubset(df.columns):
        raw_dt = df["date"].astype("string").str.strip() + " " + df["time"].astype("string").str.strip()
        # Les logs FortiGate peuvent porter l'heure locale et une colonne tz
        # (ex. +0100). Respecter ce décalage lorsqu'il est disponible.
        if "tz" in df.columns:
            offsets = df["tz"].dropna().astype(str).str.strip().unique()
            if len(offsets) == 1:
                offset = offsets[0]
                try:
                    ts = pd.to_datetime(raw_dt + offset, errors="coerce", utc=True)
                    if ts.notna().mean() > 0.8:
                        return ts, f"date + time + tz ({offset}, converti en UTC)"
                except Exception:
                    pass
        ts = pd.to_datetime(raw_dt, errors="coerce", utc=True)
        if ts.notna().mean() > 0.8:
            return ts, "date + time interprété en UTC (vérifier la colonne tz)"
    if "itime" in df.columns:
        raw = df["itime"]
        ts = pd.to_datetime(raw, errors="coerce", utc=True)
        if ts.notna().mean() > 0.8:
            return ts, "itime parsé comme datetime"
        num = pd.to_numeric(raw, errors="coerce")
        med = num.dropna().abs().median() if num.notna().any() else 0
        unit = "us" if med >= 1e14 else "ms" if med >= 1e11 else "s" if med >= 1e9 else None
        if unit:
            ts = pd.to_datetime(num, unit=unit, errors="coerce", utc=True)
            if ts.notna().mean() > 0.8:
                return ts, f"itime epoch ({unit})"
    if "eventtime" in df.columns:
        num = pd.to_numeric(df["eventtime"], errors="coerce")
        med = num.dropna().abs().median() if num.notna().any() else 0
        unit = "us" if med >= 1e14 else "ms" if med >= 1e11 else "s" if med >= 1e9 else None
        if unit:
            ts = pd.to_datetime(num, unit=unit, errors="coerce", utc=True)
            if ts.notna().mean() > 0.8:
                return ts, f"eventtime epoch ({unit})"
    return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]"), "timestamp non reconnu"


def load(path, name):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path.resolve()}\nModifie le chemin dans la configuration.")
    ext = path.suffix.lower()
    if ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext == ".csv":
        df = pd.read_csv(path, low_memory=False)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Format non pris en charge : {ext}")
    df.columns = [str(c).strip().lower() for c in df.columns]
    ts, method = parse_timestamp(df)
    df["_ts"] = ts
    df["_dataset"] = name
    return df, method


def profile_general(df, name, method):
    source = df.drop(columns=["_ts", "_dataset"])
    ts = df["_ts"].dropna()
    info = {
        "dataset": name,
        "rows": len(df),
        "source_columns": len(source.columns),
        "timestamp_method": method,
        "timestamp_valid_pct": pct(df["_ts"].notna().sum(), len(df)),
        "start_utc": ts.min().isoformat() if len(ts) else None,
        "end_utc": ts.max().isoformat() if len(ts) else None,
        "duration_seconds": (ts.max() - ts.min()).total_seconds() if len(ts) > 1 else None,
        "exact_duplicate_rows": int(source.duplicated().sum()),
        "missing_cells_pct": round(source.isna().to_numpy().mean() * 100, 3),
    }
    for c in [VDOM, DEVICE, "devname", "type", "subtype", LOGID, ACTION, "policyid"]:
        if c in df:
            info[c + "_nunique"] = int(df[c].nunique(dropna=True))
            info[c + "_top"] = {str(k): int(v) for k, v in df[c].value_counts().head(10).items()}
    save_json(info, OUT / f"01_profil_general_{name}.json")

    rows = []
    for c in source.columns:
        s = source[c]
        row = {
            "colonne": c, "type_pandas": str(s.dtype), "missing_pct": round(s.isna().mean()*100, 3),
            "non_null": int(s.notna().sum()), "n_unique": int(s.nunique(dropna=True))
        }
        num = pd.to_numeric(s, errors="coerce")
        if len(s.dropna()) and num.notna().sum() >= max(10, 0.5 * len(s.dropna())):
            v = num.dropna()
            row.update({
                "type_estime": "numeric", "mean": v.mean(), "std": v.std(),
                "min": v.min(), "q01": v.quantile(.01), "q25": v.quantile(.25),
                "median": v.median(), "q75": v.quantile(.75), "q99": v.quantile(.99),
                "max": v.max(), "zeros": int((v == 0).sum()), "negative": int((v < 0).sum())
            })
        else:
            row["type_estime"] = "categorical_or_text"
            row["top_values"] = json.dumps({str(k): int(v) for k, v in s.value_counts().head(8).items()}, ensure_ascii=False)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / f"02_profil_colonnes_{name}.csv", index=False, encoding="utf-8-sig")

    for c in [VDOM, DEVICE, "devname", "type", "subtype", LOGID, ACTION, PROTO, "policyid"]:
        if c in df:
            tab = df[c].astype("string").fillna("<MANQUANT>").value_counts().head(TOP_N)
            tab.rename_axis(c).rename("nombre").to_csv(OUT / f"03_frequence_{name}_{c}.csv", encoding="utf-8-sig")
    return info


def analyze_sessions(df, name):
    if SESSION not in df:
        save_json({"dataset": name, "status": f"Colonne {SESSION} absente"}, OUT / f"04_sessions_{name}.json")
        return None
    valid = df[df[SESSION].notna()].copy()
    counts = valid.groupby(SESSION).size()
    repeated = counts[counts > 1]
    info = {
        "dataset": name, "rows": len(df), "rows_sessionid_present": len(valid),
        "rows_sessionid_missing": int(df[SESSION].isna().sum()),
        "unique_sessionids": int(counts.size),
        "sessions_with_multiple_rows": int((counts > 1).sum()),
        "pct_sessions_multiple_rows": pct(int((counts > 1).sum()), len(counts)),
        "rows_inside_repeated_sessions": int(repeated.sum()),
        "pct_rows_inside_repeated_sessions": pct(int(repeated.sum()), len(valid)),
        "median_rows_per_session": float(counts.median()) if len(counts) else None,
        "p95_rows_per_session": float(counts.quantile(.95)) if len(counts) else None,
        "p99_rows_per_session": float(counts.quantile(.99)) if len(counts) else None,
        "max_rows_per_session": int(counts.max()) if len(counts) else None,
    }
    candidates = [c for c in [LOGID, ACTION, "subtype", SRCIP, DSTIP, SRCPORT, DSTPORT, PROTO, "policyid"] if c in valid]
    nun = valid.groupby(SESSION)[candidates].nunique() if candidates else pd.DataFrame()
    for c in candidates:
        info[f"pct_sessions_with_multiple_{c}"] = pct(int((nun[c] > 1).sum()), len(nun))
        info[f"median_distinct_{c}_per_session"] = float(nun[c].median())
    save_json(info, OUT / f"04_sessions_{name}.json")
    counts.value_counts().sort_index().rename_axis("rows_per_session").rename("number_sessions").to_csv(
        OUT / f"04_session_size_distribution_{name}.csv", encoding="utf-8-sig"
    )
    repeated.sort_values(ascending=False).head(100).rename("rows").to_csv(
        OUT / f"04_top_repeated_sessions_{name}.csv", encoding="utf-8-sig"
    )
    identity = [c for c in [SRCIP, DSTIP, SRCPORT, DSTPORT, PROTO] if c in valid]
    if identity:
        idn = valid.groupby(SESSION)[identity].nunique()
        pd.DataFrame([{
            "field": c, "sessions_with_multiple_values": int((idn[c] > 1).sum()),
            "pct_sessions_affected": pct(int((idn[c] > 1).sum()), len(idn))
        } for c in identity]).to_csv(OUT / f"04_session_identity_consistency_{name}.csv",
                                    index=False, encoding="utf-8-sig")
    return info


def analyze_time(df, name):
    ts = df["_ts"].dropna().sort_values()
    if ts.empty:
        save_json({"dataset": name, "status": "Aucun timestamp valide"}, OUT / f"05_temps_{name}.json")
        return
    per_sec = ts.dt.floor("s").value_counts().sort_index()
    per_min = ts.dt.floor("min").value_counts().sort_index()
    per_sec.rename_axis("second_utc").rename("log_count").to_csv(OUT / f"05_logs_per_second_{name}.csv", encoding="utf-8-sig")
    per_min.rename_axis("minute_utc").rename("log_count").to_csv(OUT / f"05_logs_per_minute_{name}.csv", encoding="utf-8-sig")
    diffs = ts.diff().dt.total_seconds().dropna()
    unique_ts = pd.Series(ts.unique()).sort_values()
    unique_diffs = unique_ts.diff().dt.total_seconds().dropna()
    info = {
        "dataset": name, "valid_timestamps": len(ts), "occupied_seconds": len(per_sec),
        "mean_logs_per_occupied_second": float(per_sec.mean()),
        "median_logs_per_occupied_second": float(per_sec.median()),
        "p95_logs_per_occupied_second": float(per_sec.quantile(.95)),
        "max_logs_per_second": int(per_sec.max()),
        "pct_rows_in_seconds_over_100_logs": pct(int(per_sec[per_sec > 100].sum()), len(ts)),
        "row_timestamp_gaps_seconds": {
            "median": float(diffs.median()) if len(diffs) else None,
            "p95": float(diffs.quantile(.95)) if len(diffs) else None,
            "max": float(diffs.max()) if len(diffs) else None,
            "pct_zero": pct(int((diffs == 0).sum()), len(diffs)) if len(diffs) else None
        },
        "distinct_timestamp_gaps_seconds": {
            "median": float(unique_diffs.median()) if len(unique_diffs) else None,
            "p95": float(unique_diffs.quantile(.95)) if len(unique_diffs) else None,
            "max": float(unique_diffs.max()) if len(unique_diffs) else None
        }
    }
    save_json(info, OUT / f"05_temps_{name}.json")
    for series, title, filename, xlabel in [
        (per_sec, f"{name}: logs par seconde", f"05_logs_per_second_{name}.png", "Seconde UTC"),
        (per_min, f"{name}: logs par minute", f"05_logs_per_minute_{name}.png", "Minute UTC")
    ]:
        fig, ax = plt.subplots(figsize=(12, 4))
        series.plot(kind="bar", ax=ax)
        ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Nombre de logs")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout(); fig.savefig(OUT / filename, dpi=140); plt.close(fig)


def analyze_source_ips(df, name):
    if SRCIP not in df:
        return
    valid = df[df[SRCIP].notna()]
    group_cols = [c for c in [DSTIP, DSTPORT, SRCPORT, PROTO, SESSION, LOGID, ACTION] if c in valid]
    agg = {"log_count": (SRCIP, "size")}
    for c in group_cols:
        agg[f"{c}_distinct"] = (c, "nunique")
    by_ip = valid.groupby(SRCIP).agg(**agg).reset_index().sort_values("log_count", ascending=False)
    by_ip.to_csv(OUT / f"06_activity_by_source_ip_{name}.csv", index=False, encoding="utf-8-sig")
    top10 = by_ip.head(10)
    info = {
        "dataset": name, "rows_with_srcip": len(valid), "unique_source_ips": int(valid[SRCIP].nunique()),
        "median_logs_per_ip": float(by_ip.log_count.median()),
        "mean_logs_per_ip": float(by_ip.log_count.mean()),
        "p95_logs_per_ip": float(by_ip.log_count.quantile(.95)),
        "max_logs_per_ip": int(by_ip.log_count.max()),
        "top1_ip_share_pct": pct(int(top10.iloc[0].log_count), len(valid)) if len(top10) else None,
        "top10_ip_share_pct": pct(int(top10.log_count.sum()), len(valid))
    }
    save_json(info, OUT / f"06_source_ip_summary_{name}.json")
    top = by_ip.head(TOP_N).set_index(SRCIP)["log_count"]
    fig, ax = plt.subplots(figsize=(12, 4)); top.plot(kind="bar", ax=ax)
    ax.set_title(f"{name}: principales IP sources"); ax.set_xlabel("IP source"); ax.set_ylabel("Nombre de logs")
    ax.tick_params(axis="x", rotation=45); fig.tight_layout()
    fig.savefig(OUT / f"06_top_source_ips_{name}.png", dpi=140); plt.close(fig)


def compare_candidate_units(df, name):
    n = len(df)
    rows = [{
        "dataset": name, "unit": "one_log_row", "observations": n,
        "rows_covered_pct": 100.0,
        "interpretation": "Chaque ligne est une observation",
        "warning": "Plusieurs lignes peuvent appartenir à une même session ou activité"
    }]
    if SESSION in df:
        count = int(df[SESSION].nunique(dropna=True))
        rows.append({
            "dataset": name, "unit": "sessionid", "observations": count,
            "rows_covered_pct": pct(int(df[SESSION].notna().sum()), n),
            "interpretation": "Une observation par sessionid distinct",
            "warning": "Valider la sémantique et la stabilité de sessionid"
        })
    tdf = df[df["_ts"].notna()].copy()
    if len(tdf):
        epoch = tdf["_ts"].astype("int64") // 10**9
        for sec in WINDOWS_SECONDS:
            bins = (epoch // sec).astype("int64")
            rows.append({
                "dataset": name, "unit": f"global_window_{sec}s",
                "observations": int(bins.nunique()), "rows_covered_pct": 100.0,
                "interpretation": f"Une observation par fenêtre globale de {sec}s",
                "warning": "Les fenêtres peuvent être trop peu nombreuses sur une durée courte"
            })
            if SRCIP in tdf:
                tmp = pd.DataFrame({"bin": bins.to_numpy(),
                                    "srcip": tdf[SRCIP].astype("string").fillna("<MISSING>").to_numpy()})
                n_units = int(tmp.drop_duplicates(["bin", "srcip"]).shape[0])
                rows.append({
                    "dataset": name, "unit": f"source_ip_x_window_{sec}s",
                    "observations": n_units, "rows_covered_pct": 100.0,
                    "interpretation": f"Une observation par IP source et fenêtre de {sec}s",
                    "warning": "Décrire seulement les IP actives; vérifier la sparsité"
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"07_candidate_units_{name}.csv", index=False, encoding="utf-8-sig")
    return out


def compare_datasets(train, test):
    a = set(train.columns) - {"_ts", "_dataset"}
    b = set(test.columns) - {"_ts", "_dataset"}
    save_json({
        "train_columns": len(a), "test_columns": len(b),
        "common_columns": len(a & b), "train_only": sorted(a-b), "test_only": sorted(b-a)
    }, OUT / "08_schema_comparison.json")

    fields = [SESSION, SRCIP, DSTIP, SRCPORT, DSTPORT, PROTO, LOGID, ACTION, "subtype", "policyid", VDOM, DEVICE]
    rows = []
    for c in fields:
        if c not in train and c not in test:
            continue
        sa = set(train[c].dropna().astype(str)) if c in train else set()
        sb = set(test[c].dropna().astype(str)) if c in test else set()
        inter = sa & sb
        rows.append({
            "column": c, "in_train": c in train, "in_test": c in test,
            "train_unique": len(sa), "test_unique": len(sb), "common_values": len(inter),
            "train_common_pct": pct(len(inter), len(sa)), "test_common_pct": pct(len(inter), len(sb))
        })
    pd.DataFrame(rows).to_csv(OUT / "08_common_values_train_test.csv", index=False, encoding="utf-8-sig")

    if SESSION in train and SESSION in test:
        sa = set(train[SESSION].dropna().astype(str))
        sb = set(test[SESSION].dropna().astype(str))
        inter = sa & sb
        save_json({
            "train_unique_sessionids": len(sa), "test_unique_sessionids": len(sb),
            "common_sessionids": len(inter), "train_share_common_pct": pct(len(inter), len(sa)),
            "test_share_common_pct": pct(len(inter), len(sb)),
            "examples": sorted(inter)[:50],
            "warning": "Identifiant commun ne signifie pas nécessairement même session réelle."
        }, OUT / "08_common_sessionids.json")

    sig_cols = [c for c in [VDOM, SRCIP, DSTIP, SRCPORT, DSTPORT, PROTO, "policyid"] if c in train and c in test]
    if len(sig_cols) >= 4:
        sig_train = train[sig_cols].astype("string").fillna("<NA>").astype(str).agg("|".join, axis=1)
        sig_test = test[sig_cols].astype("string").fillna("<NA>").astype(str).agg("|".join, axis=1)
        ua, ub = set(sig_train), set(sig_test)
        inter = ua & ub
        save_json({
            "signature_fields": sig_cols, "train_distinct_signatures": len(ua),
            "test_distinct_signatures": len(ub), "common_signatures": len(inter),
            "train_common_pct": pct(len(inter), len(ua)), "test_common_pct": pct(len(inter), len(ub)),
            "warning": "Une signature commune peut être du trafic récurrent, pas un doublon exact."
        }, OUT / "08_common_flow_signatures.json")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, method_train = load(TRAIN_PATH, "Traffic1_WEB")
    test, method_test = load(TEST_PATH, "Traffic2_WEB")

    print(f"Traffic1_WEB : {len(train):,} lignes ; temps = {method_train}")
    print(f"Traffic2_WEB : {len(test):,} lignes ; temps = {method_test}")
    for name, df in [("train", train), ("test", test)]:
        if VDOM in df:
            vdoms = sorted(df[VDOM].dropna().astype(str).unique().tolist())
            if vdoms != ["VDOM_WEB"]:
                print(f"ATTENTION : {name} contient ces VDOM : {vdoms}. Le script ne filtre pas automatiquement.")

    p1 = profile_general(train, "Traffic1_WEB", method_train)
    p2 = profile_general(test, "Traffic2_WEB", method_test)
    s1 = analyze_sessions(train, "Traffic1_WEB")
    s2 = analyze_sessions(test, "Traffic2_WEB")
    analyze_time(train, "Traffic1_WEB")
    analyze_time(test, "Traffic2_WEB")
    analyze_source_ips(train, "Traffic1_WEB")
    analyze_source_ips(test, "Traffic2_WEB")
    u1 = compare_candidate_units(train, "Traffic1_WEB")
    u2 = compare_candidate_units(test, "Traffic2_WEB")
    compare_datasets(train, test)

    save_json({
        "profiles": [p1, p2],
        "sessions": [s1, s2],
        "candidate_units": {"train": u1.to_dict("records"), "test": u2.to_dict("records")},
        "interpretation_guidance": [
            "Ne pas choisir seulement l'unité qui produit le plus d'observations.",
            "Valider la sémantique de sessionid avant de traiter chaque session comme une unité.",
            "Les fenêtres globales risquent de produire trop peu d'observations sur quelques minutes.",
            "Une unité IP source x fenêtre peut être pertinente pour des comportements comme scans ou rafales.",
            "Une signature de flux commune n'est pas automatiquement un doublon."
        ]
    }, OUT / "00_resume_global.json")

    print("\nAnalyse terminée. Dossier de sortie :", OUT.resolve())
    print("À examiner d'abord :")
    print("  00_resume_global.json")
    print("  04_sessions_Traffic1_WEB.json et 04_sessions_Traffic2_WEB.json")
    print("  05_temps_Traffic1_WEB.json et 05_temps_Traffic2_WEB.json")
    print("  06_source_ip_summary_Traffic1_WEB.json et ...Traffic2_WEB.json")
    print("  07_candidate_units_Traffic1_WEB.csv et ...Traffic2_WEB.csv")
    print("  08_common_sessionids.json")


if __name__ == "__main__":
    main()
