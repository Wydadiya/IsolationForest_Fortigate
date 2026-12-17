#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
triage_colonnes_web.py : tri des colonnes de Traffic1 (train) et Traffic2 (test) filtrés sur VDOM_WEB.

Principe (rôle documenté d'abord, statistiques ensuite) :
  1. Le rôle de chaque colonne vient de `dictionnaire_colonnes.csv` (ta documentation + vérifications
     dans la doc Fortinet). Il ne dépend pas des données.
  2. On filtre sur le VDOM puis on calcule l'hygiène (valeurs manquantes, constantes, doublons
     d'information) sur le TRAIN seulement ; le test sert uniquement à vérifier que le schéma et le
     taux de remplissage ne dérivent pas.
  3. Décision finale par colonne = rôle documenté + hygiène, avec la raison.
  4. Contrôle des sessions à lignes multiples : les compteurs (octets, durée) sont-ils cumulatifs ?
     (si oui, il ne faut pas additionner les lignes d'une même session)

Aucun parquet n'est modifié.

Usage :
    python triage_colonnes_web.py --data data --train Logs_Traffic1.parquet --test Logs_Traffic2.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RACINE = Path(__file__).resolve().parent

SEUIL_NULLS = 0.95        # au-delà : colonne trop vide pour servir de variable
SEUIL_DERIVE = 0.10       # écart de remplissage train/test (en fraction) jugé suspect
SEUIL_CUMUL = 0.90        # part de paires de lignes non décroissantes pour parler de compteur cumulatif


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #

def non_vide(s: pd.Series) -> pd.Series:
    return s.notna() & s.astype(str).str.strip().ne("")


def vers_ns(serie: pd.Series) -> pd.Series:
    sortie = pd.Series(pd.array([pd.NA] * len(serie), dtype="Int64"), index=serie.index)
    s = serie[non_vide(serie)]
    num = pd.to_numeric(s, errors="coerce").dropna()
    if num.empty:
        return sortie
    med = float(num.median())
    facteur = 1 if med > 1e17 else 10 ** 3 if med > 1e14 else 10 ** 6 if med > 1e11 else 10 ** 9
    sortie.loc[num.index] = num.astype("int64").values * facteur
    return sortie


def en_markdown(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(vide)_\n"
    d = df.astype(object).where(df.notna(), "").apply(lambda c: c.map(str))
    ent = "| " + " | ".join(d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    lig = ["| " + " | ".join(v.replace("|", "/") for v in r) + " |" for r in d.values]
    return "\n".join([ent, sep, *lig]) + "\n"


def localiser(nom: str, dossiers: list[Path]) -> Path | None:
    p = Path(nom)
    if p.exists():
        return p
    for d in dossiers:
        for c in [d / nom, *d.rglob(nom)]:
            if c.exists():
                return c
    return None


def charger_filtre(chemin: Path, vd: str) -> pd.DataFrame:
    """Toutes les colonnes du fichier, filtrées sur le VDOM, avec _t en nanosecondes."""
    schema = pq.read_schema(chemin).names
    if "vd" not in schema or "eventtime" not in schema:
        raise SystemExit(f"{chemin.name} : colonnes `vd` et `eventtime` indispensables")
    df = pd.read_parquet(chemin)
    df = df[df["vd"].astype(str).str.strip() == vd].reset_index(drop=True)
    df["_t"] = vers_ns(df["eventtime"])
    return df


def statistiques(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    lignes = []
    for c in df.columns:
        if c == "_t":
            continue
        s = df[c]
        ok = non_vide(s)
        vc = s[ok].astype(str).value_counts()
        lignes.append({"colonne": c, "null_frac": 1 - ok.mean() if n else np.nan,
                       "n_unique": int(len(vc)),
                       "top_part_pct": round(100 * vc.iloc[0] / max(int(ok.sum()), 1), 2) if len(vc) else np.nan})
    return pd.DataFrame(lignes).set_index("colonne")


# --------------------------------------------------------------------------- #
# Contrôle des sessions à lignes multiples
# --------------------------------------------------------------------------- #

def controle_sessions(df: pd.DataFrame) -> pd.DataFrame:
    cles = [c for c in ("devid", "vd", "sessionid") if c in df.columns]
    if "sessionid" not in cles or df["_t"].isna().all():
        return pd.DataFrame()
    cols = cles + ["_t"] + [c for c in ("sentbyte", "rcvdbyte", "duration", "logid") if c in df.columns]
    d = df[cols].copy()
    for c in ("sentbyte", "rcvdbyte", "duration"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.sort_values(cles + ["_t"], kind="stable")
    taille = d.groupby(cles, sort=False)["_t"].transform("size")
    multi = d[taille >= 2]
    lignes = [{"mesure": "sessions", "valeur": int(d.groupby(cles, sort=False).ngroups)},
              {"mesure": "sessions à ≥ 2 lignes", "valeur": int(multi.groupby(cles, sort=False).ngroups)},
              {"mesure": "lignes dans ces sessions", "valeur": int(len(multi))}]
    if "logid" in multi.columns and len(multi):
        compo = multi.groupby(cles, sort=False)["logid"].agg(lambda s: "+".join(sorted(set(s.astype(str)))))
        top = compo.value_counts().head(5)
        lignes.append({"mesure": "combinaisons de logid (top 5)", "valeur": "; ".join(f"{k}:{v}" for k, v in top.items())})
    for c in ("sentbyte", "rcvdbyte", "duration"):
        if c in multi.columns and len(multi):
            diff = multi.groupby(cles, sort=False)[c].diff().dropna()
            part = float((diff >= 0).mean()) if len(diff) else np.nan
            verdict = ("compteur plutôt CUMULATIF : ne pas additionner les lignes d'une même session"
                       if part >= SEUIL_CUMUL else "pas clairement cumulatif : à examiner")
            lignes.append({"mesure": f"{c} : part des paires de lignes non décroissantes",
                           "valeur": f"{100 * part:.1f} % -> {verdict}" if part == part else "n/a"})
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------- #
# Décision finale
# --------------------------------------------------------------------------- #

def decider(col: str, dico: pd.DataFrame, st_train: pd.DataFrame, st_test: pd.DataFrame,
            communes: set[str]) -> tuple[str, str]:
    if col not in dico.index:
        return "A_REVOIR", "absente du dictionnaire : à documenter avant toute utilisation"
    dec = dico.loc[col, "decision"]
    role = dico.loc[col, "role"]
    if col not in communes:
        if dec in ("garder", "conditionnel", "cle"):
            return "HORS_SCHEMA_COMMUN", f"colonne utile ({dec}) absente d'un des deux fichiers : ne pas l'utiliser"
        return "EXCLURE_DOC", f"{role} ; absente d'un des fichiers"
    if dec == "reserve_evaluation":
        return "RESERVE_EVALUATION", "détection native : jamais en variable, seulement pour comparer"
    if dec in ("garder", "conditionnel"):
        nf = st_train.loc[col, "null_frac"]
        if st_train.loc[col, "n_unique"] <= 1:
            return "EXCLURE_HYGIENE", "constante sur le train après filtre"
        if nf >= SEUIL_NULLS:
            return "EXCLURE_HYGIENE", f"{100 * nf:.1f} % de valeurs manquantes sur le train"
        deriv = abs(st_test.loc[col, "null_frac"] - nf)
        base = "GARDER" if dec == "garder" else "CONDITIONNEL"
        if deriv > SEUIL_DERIVE:
            return base, f"ATTENTION : remplissage différent train/test ({100 * nf:.1f} % vs {100 * st_test.loc[col, 'null_frac']:.1f} % de nulls)"
        return base, "documentée et exploitable" if dec == "garder" else "optionnelle (version 2 ou variante)"
    if dec == "cle":
        return "CLE", "clé de regroupement ou d'identité, pas une variable brute"
    if dec == "filtre":
        return "FILTRE", "utilisée pour le filtre VDOM"
    return "EXCLURE_DOC", f"{role} : exclue par la documentation"


def main() -> None:
    p = argparse.ArgumentParser(description="Tri des colonnes Traffic1/Traffic2 filtrés sur un VDOM")
    p.add_argument("--data", nargs="+", default=[str(RACINE / "data_filtered")])
    p.add_argument("--train", default="Traffic1_VDOM_WEB.parquet")
    p.add_argument("--test", default="Traffic2_VDOM_WEB.parquet")
    p.add_argument("--vd", default="VDOM_WEB")
    p.add_argument("--dictionnaire", default=str(RACINE / "dictionnaire_colonnes.csv"))
    p.add_argument("--sortie", default=str(RACINE / "reports" / "triage_colonnes"))
    a = p.parse_args()

    dossiers = [Path(d) for d in a.data]
    ch_train, ch_test = localiser(a.train, dossiers), localiser(a.test, dossiers)
    if ch_train is None or ch_test is None:
        raise SystemExit(f"Fichier introuvable : train={ch_train} test={ch_test}")
    ch_dico = Path(a.dictionnaire)
    if not ch_dico.exists():
        raise SystemExit(f"Dictionnaire introuvable : {ch_dico}")
    dico = pd.read_csv(ch_dico, encoding="utf-8-sig").drop_duplicates("colonne").set_index("colonne")

    train = charger_filtre(ch_train, a.vd)
    print(f"[train] {ch_train.name}[{a.vd}] : {len(train)} lignes, {train.shape[1] - 1} colonnes")
    st_train = statistiques(train)
    sessions = controle_sessions(train)
    cols_train = set(st_train.index)
    del train
    test = charger_filtre(ch_test, a.vd)
    print(f"[test]  {ch_test.name}[{a.vd}] : {len(test)} lignes, {test.shape[1] - 1} colonnes")
    st_test = statistiques(test)
    cols_test = set(st_test.index)
    del test

    communes = cols_train & cols_test
    toutes = sorted(cols_train | cols_test | set(dico.index))
    lignes = []
    for c in toutes:
        dec, raison = decider(c, dico, st_train, st_test, communes) if c in communes or c in dico.index or c in cols_train | cols_test \
            else ("A_REVOIR", "")
        # colonnes du dictionnaire absentes des deux fichiers : on les signale sans les décider
        if c not in cols_train and c not in cols_test:
            dec, raison = "ABSENTE_DES_DONNEES", "décrite dans le dictionnaire mais absente des deux fichiers"
        lignes.append({
            "colonne": c,
            "presente_train": c in cols_train, "presente_test": c in cols_test,
            "role": dico.loc[c, "role"] if c in dico.index else "",
            "decision_doc": dico.loc[c, "decision"] if c in dico.index else "",
            "source_doc": dico.loc[c, "source"] if c in dico.index else "",
            "null_pct_train": round(100 * st_train.loc[c, "null_frac"], 2) if c in st_train.index else np.nan,
            "null_pct_test": round(100 * st_test.loc[c, "null_frac"], 2) if c in st_test.index else np.nan,
            "n_unique_train": int(st_train.loc[c, "n_unique"]) if c in st_train.index else np.nan,
            "top_part_pct_train": st_train.loc[c, "top_part_pct"] if c in st_train.index else np.nan,
            "decision_finale": dec, "raison": raison,
            "remarque_doc": dico.loc[c, "remarque"] if c in dico.index else ""})
    t = pd.DataFrame(lignes)
    ordre = {"GARDER": 0, "CONDITIONNEL": 1, "CLE": 2, "FILTRE": 3, "RESERVE_EVALUATION": 4, "A_REVOIR": 5,
             "HORS_SCHEMA_COMMUN": 6, "EXCLURE_HYGIENE": 7, "EXCLURE_DOC": 8, "ABSENTE_DES_DONNEES": 9}
    t = t.sort_values(by=["decision_finale", "colonne"], key=lambda s: s.map(ordre) if s.name == "decision_finale" else s)

    resume = t["decision_finale"].value_counts().rename_axis("decision_finale").reset_index(name="colonnes")
    print("\n" + resume.to_string(index=False))
    revoir = t[t["decision_finale"].isin(["A_REVOIR", "HORS_SCHEMA_COMMUN"])]
    if not revoir.empty:
        print("\nÀ REVOIR / hors schéma commun :", ", ".join(revoir["colonne"]))
    print("\nSessions à lignes multiples (train) :\n" + (sessions.to_string(index=False) if not sessions.empty else "n/a"))

    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    t.to_csv(sortie / "triage_colonnes.csv", index=False, encoding="utf-8-sig")
    sessions.to_csv(sortie / "controle_sessions.csv", index=False, encoding="utf-8-sig")
    retenues = []
    for etiquette in ("GARDER", "CONDITIONNEL", "CLE", "FILTRE", "RESERVE_EVALUATION"):
        cols = list(t.loc[t["decision_finale"] == etiquette, "colonne"])
        retenues.append(f"[{etiquette}] ({len(cols)}) : {', '.join(cols)}")
    (sortie / "colonnes_retenues_v1.txt").write_text("\n".join(retenues) + "\n", encoding="utf-8")
    md = [f"# Tri des colonnes : {ch_train.name} (train) / {ch_test.name} (test), vd = {a.vd}\n",
          "## Résumé\n", en_markdown(resume), "## Colonnes retenues\n", "```\n" + "\n".join(retenues) + "\n```\n",
          "## Contrôle des sessions à lignes multiples (train)\n", en_markdown(sessions),
          "## Détail par colonne\n", en_markdown(t)]
    (sortie / "rapport_triage_colonnes.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nRapports écrits dans {sortie}")


if __name__ == "__main__":
    main()
