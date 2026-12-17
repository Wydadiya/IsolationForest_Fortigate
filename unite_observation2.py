#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eda_unite_observation.py : explorer les données AVANT de choisir l'unité d'observation.

Trois unités candidates :
  A. Session            : une ligne de log (≈ une session)
  B. Source x fenêtre   : une `srcip` sur une fenêtre fixe de temps (10 / 30 / 60 s)
  C. Session + contexte : une ligne enrichie de l'historique récent de sa source

Pour chacune, le script mesure ce qui décide de sa viabilité sur TES données :
  A : doublons de lignes/sessions, cardinalité des variables catégorielles (coût de l'encodage),
      lignes quasi identiques (densité), distributions numériques (asymétrie, zéros)
  B : nombre d'entités, événements par entité, ports/destinations distincts, refus,
      concentration (qui parle le plus), persistance des sources, sources « type scan »
  C : part des lignes sans historique complet (démarrage à froid), richesse du contexte

Aucun parquet n'est modifié. Les seuils sont des repères de travail, pas des règles.

Usage :
    python eda_unite_observation.py --data data --train Logs_Traffic1.parquet --test Logs_Traffic2.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RACINE = Path(__file__).resolve().parent

COLONNES = ["id", "eventtime", "vd", "devid", "sessionid", "logid", "action", "srcip", "dstip",
            "dstport", "proto", "service", "srcintf", "dstintf", "policyid",
            "sentbyte", "rcvdbyte", "sentpkt", "rcvdpkt", "duration"]
NUM = ["sentbyte", "rcvdbyte", "sentpkt", "rcvdpkt", "duration"]
CAT = ["service", "dstport", "policyid", "srcintf", "dstintf", "proto", "action"]
FENETRES = [10, 30, 60]
HORIZONS = [5, 10, 30, 60]

# Repères indicatifs
SEUIL_PORTS_SCAN = 20          # ports distincts pour une source dans une fenêtre
SEUIL_DENY_EVT = 20            # événements minimum pour parler de rafale de refus
SEUIL_DENY_PART = 0.5
SEUIL_RARE = 0.001             # modalité rare : < 0,1 % des lignes
MAX_MODALITES_OK = 100
SURPLUS_OK = 10.0              # % de lignes en surplus par rapport aux sessions
DENSITE_ATTENTION = 0.50       # part des lignes dans des combinaisons répétées >= 10 fois
ENTITES_OK = 300
PART_GE3_OK = 0.15
SANS_HISTORIQUE_OK = 0.30
CONTEXTE_OK = 0.30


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


# --------------------------------------------------------------------------- #
# Un jeu filtré sur un VDOM
# --------------------------------------------------------------------------- #

class Jeu:
    def __init__(self, role: str, chemin: Path, vd: str):
        self.role, self.chemin, self.vd = role, chemin, vd

    def charger(self) -> "Jeu":
        schema = pq.read_schema(self.chemin).names
        manquantes = [c for c in ("vd", "eventtime", "srcip") if c not in schema]
        if manquantes:
            raise SystemExit(f"[{self.role}] colonnes indispensables absentes : {manquantes}")
        df = pd.read_parquet(self.chemin, columns=[c for c in COLONNES if c in schema])
        df = df[df["vd"].astype(str).str.strip() == self.vd].reset_index(drop=True)
        t = vers_ns(df["eventtime"])
        df = df[t.notna()].reset_index(drop=True)
        t = t[t.notna()].reset_index(drop=True).astype("int64")
        self.t_min = int(t.min())
        df["_s"] = (t - self.t_min) / 1e9
        self.duree_s = float(df["_s"].max())
        for c in NUM + ["dstport"]:
            if c in df.columns and c != "dstport":
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df["_deny"] = (df["action"].astype(str).str.strip() == "deny") if "action" in df else False
        df["_octets"] = df.get("sentbyte", 0).fillna(0) + df.get("rcvdbyte", 0).fillna(0) \
            if "sentbyte" in df else 0.0
        self.df = df
        return self

    # -- A. session ----------------------------------------------------------
    def a_sessions(self) -> dict:
        df, n = self.df, len(self.df)
        cles = [c for c in ("devid", "vd", "sessionid") if c in df.columns]
        r = {"jeu": self.role, "lignes": n}
        if "sessionid" in cles:
            tailles = df.groupby(cles, dropna=False).size()
            r.update({"sessions": int(len(tailles)),
                      "surplus_lignes_pct": round(100 * (1 - len(tailles) / n), 2),
                      "max_lignes_par_session": int(tailles.max())})
        if "logid" in df.columns:
            r["repartition_logid"] = "; ".join(f"{k}:{v}" for k, v in df["logid"].value_counts().head(5).items())
        return r

    def a_categorielles(self) -> pd.DataFrame:
        df, n, lignes = self.df, len(self.df), []
        for c in CAT:
            if c not in df.columns:
                continue
            vc = df[c].astype(str).value_counts()
            cumul = vc.cumsum() / n
            lignes.append({"jeu": self.role, "variable": c, "modalites": len(vc),
                           "modalites_pour_99pct_des_lignes": int((cumul < 0.99).sum() + 1),
                           "part_lignes_modalite_rare_pct": round(100 * vc[vc / n < SEUIL_RARE].sum() / n, 2),
                           "colonnes_si_un_binaire_par_modalite": len(vc)})
        return pd.DataFrame(lignes)

    def a_numeriques(self) -> pd.DataFrame:
        lignes = []
        for c in NUM:
            if c in self.df.columns:
                x = self.df[c].dropna()
                lignes.append({"jeu": self.role, "variable": c, "part_zeros_pct": round(100 * (x == 0).mean(), 2),
                               "p50": x.quantile(.5), "p90": x.quantile(.9), "p99": x.quantile(.99),
                               "max": x.max(), "asymetrie": round(float(x.skew()), 2)})
        return pd.DataFrame(lignes)

    def a_densite(self) -> dict:
        cols = [c for c in ("proto", "service", "dstport", "sentbyte", "rcvdbyte", "duration") if c in self.df.columns]
        tailles = self.df.groupby(cols, dropna=False).size()
        lignes_dans = int(tailles[tailles >= 10].sum())
        return {"jeu": self.role, "variables": "+".join(cols), "combinaisons_distinctes": int(len(tailles)),
                "part_lignes_dans_combinaisons_ge10": round(lignes_dans / len(self.df), 4),
                "combinaison_la_plus_frequente": int(tailles.max())}

    # -- B. source x fenêtre -------------------------------------------------
    def b_entites(self, w: int) -> tuple[dict, pd.DataFrame]:
        d = self.df.copy()
        d["fen"] = (d["_s"] // w).astype(int)
        complete = (d["fen"] + 1) * w <= self.duree_s + 1e-9
        retirees = int((~complete).sum())
        d = d[complete]
        g = d.groupby(["srcip", "fen"]).agg(n=("srcip", "size"), ports=("dstport", "nunique"),
                                            dsts=("dstip", "nunique"), deny=("_deny", "sum"),
                                            octets=("_octets", "sum")).reset_index()
        n = g["n"]
        src_par_ligne = d["srcip"].value_counts()
        persist = (g.groupby("srcip")["fen"].nunique() >= 2).mean()
        r = {"jeu": self.role, "fenetre_s": w, "fenetres_completes": int(d["fen"].nunique()),
             "lignes_retirees_fenetre_incomplete": retirees, "entites": int(len(g)),
             "sources": int(g["srcip"].nunique()),
             "evt_p50": float(n.quantile(.5)), "evt_p90": float(n.quantile(.9)),
             "evt_p99": float(n.quantile(.99)), "evt_max": int(n.max()),
             "part_ge3_evt": round(float((n >= 3).mean()), 3), "part_ge10_evt": round(float((n >= 10).mean()), 3),
             "ports_p99": float(g["ports"].quantile(.99)), "ports_max": int(g["ports"].max()),
             "dsts_max": int(g["dsts"].max()),
             "entites_type_scan(ports>=%d)" % SEUIL_PORTS_SCAN: int((g["ports"] >= SEUIL_PORTS_SCAN).sum()),
             "entites_rafale_refus": int(((g["n"] >= SEUIL_DENY_EVT) & (g["deny"] / g["n"] >= SEUIL_DENY_PART)).sum()),
             "part_lignes_top10_sources": round(float(src_par_ligne.head(10).sum() / len(d)), 3),
             "part_sources_vues_dans_2_fenetres": round(float(persist), 3)}
        return r, g

    def b_top(self, g: pd.DataFrame, w: int, k: int = 5) -> pd.DataFrame:
        sorties = []
        for crit in ("ports", "n", "deny", "octets"):
            t = g.sort_values(crit, ascending=False).head(k).copy()
            t.insert(0, "critere", crit)
            t.insert(0, "fenetre_s", w)
            t.insert(0, "jeu", self.role)
            sorties.append(t)
        return pd.concat(sorties, ignore_index=True)

    # -- C. session + contexte ----------------------------------------------
    def c_contexte(self) -> pd.DataFrame:
        d = self.df
        codes, _ = pd.factorize(d["srcip"])
        ms = (d["_s"] * 1000).round().astype("int64").to_numpy()
        cle = codes.astype("int64") * 10 ** 9 + ms
        ordre = np.argsort(cle, kind="stable")
        cle, codes_tri = cle[ordre], codes[ordre].astype("int64")
        debut = np.searchsorted(cle, codes_tri * 10 ** 9, side="left")
        idx = np.arange(len(cle))
        s_tri = d["_s"].to_numpy()[ordre]
        lignes = []
        for h in HORIZONS:
            gauche = np.maximum(np.searchsorted(cle, cle - h * 1000, side="left"), debut)
            prior = idx - gauche
            lignes.append({"jeu": self.role, "horizon_s": h,
                           "part_lignes_sans_historique_complet": round(float((s_tri < h).mean()), 3),
                           "part_contexte_ge1": round(float((prior >= 1).mean()), 3),
                           "part_contexte_ge3": round(float((prior >= 3).mean()), 3),
                           "contexte_p90": float(np.quantile(prior, .9))})
        return pd.DataFrame(lignes)


# --------------------------------------------------------------------------- #
# Exploration complète + lecture
# --------------------------------------------------------------------------- #

def explorer(jeux: list[Jeu]) -> dict[str, pd.DataFrame]:
    t: dict[str, list] = {k: [] for k in ("a_sessions", "a_cat", "a_num", "a_dens", "b_res", "b_top", "c_ctx")}
    for j in jeux:
        t["a_sessions"].append(pd.DataFrame([j.a_sessions()]))
        t["a_cat"].append(j.a_categorielles())
        t["a_num"].append(j.a_numeriques())
        t["a_dens"].append(pd.DataFrame([j.a_densite()]))
        for w in FENETRES:
            res, g = j.b_entites(w)
            t["b_res"].append(pd.DataFrame([res]))
            if w == 30:
                t["b_top"].append(j.b_top(g, w))
        t["c_ctx"].append(j.c_contexte())
    return {k: pd.concat(v, ignore_index=True) for k, v in t.items()}


def lecture(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    L: list[dict] = []

    def ajouter(unite, critere, valeur, statut, commentaire):
        L.append({"unite": unite, "critere": critere, "valeur": valeur, "statut": statut,
                  "commentaire": commentaire})

    # A
    surplus = float(t["a_sessions"]["surplus_lignes_pct"].max())
    ajouter("A session", "Surplus de lignes vs sessions (max)", f"{surplus:.1f} %",
            "OK" if surplus <= SURPLUS_OK else "ATTENTION",
            "une ligne ≈ une session" if surplus <= SURPLUS_OK else "sessions loguées plusieurs fois : agréger d'abord")
    mod = int(t["a_cat"]["modalites"].max())
    var = t["a_cat"].loc[t["a_cat"]["modalites"].idxmax(), "variable"]
    ajouter("A session", "Modalités max d'une variable catégorielle", f"{mod} ({var})",
            "OK" if mod <= MAX_MODALITES_OK else "ATTENTION",
            "un binaire par modalité = beaucoup de colonnes ; l'Isolation Forest signalera surtout des valeurs rares"
            if mod > MAX_MODALITES_OK else "encodage raisonnable")
    dens = float(t["a_dens"]["part_lignes_dans_combinaisons_ge10"].max())
    ajouter("A session", "Part des lignes dans des combinaisons répétées >= 10 fois", f"{100 * dens:.1f} %",
            "OK" if dens < DENSITE_ATTENTION else "ATTENTION",
            "beaucoup de lignes quasi identiques : un comportement répétitif (scan) est « dense », donc difficile à isoler"
            if dens >= DENSITE_ATTENTION else "")
    # B (30 s)
    b = t["b_res"][t["b_res"]["fenetre_s"] == 30]
    mn = int(b["entites"].min())
    ajouter("B source x 30 s", "Entités (min train/test)", mn, "OK" if mn >= ENTITES_OK else "ATTENTION", "")
    fc = int(b["fenetres_completes"].min())
    ajouter("B source x 30 s", "Fenêtres complètes (min train/test)", fc, "OK" if fc >= 3 else "ATTENTION",
            "il faut au moins 3 fenêtres pour séparer entraînement et réglage dans le temps")
    g3 = float(b["part_ge3_evt"].min())
    ajouter("B source x 30 s", "Part des entités avec >= 3 événements (min)", f"{100 * g3:.1f} %",
            "OK" if g3 >= PART_GE3_OK else "ATTENTION", "sinon la plupart des entités sont triviales (1 ou 2 événements)")
    scan_col = [c for c in b.columns if c.startswith("entites_type_scan")][0]
    nscan = int(b[scan_col].sum())
    ajouter("B source x 30 s", "Entités de type scan (ports distincts élevés), train+test", nscan,
            "OK" if nscan > 0 else "ATTENTION",
            "des comportements candidats existent dans les données" if nscan > 0
            else "aucun comportement de type scan : l'évaluation reposera presque entièrement sur l'injection")
    raf = int(b["entites_rafale_refus"].sum())
    ajouter("B source x 30 s", "Entités en rafale de refus, train+test", raf, "OK" if raf > 0 else "ATTENTION", "")
    # C (30 s)
    c = t["c_ctx"][t["c_ctx"]["horizon_s"] == 30]
    sh = float(c["part_lignes_sans_historique_complet"].max())
    ajouter("C session + contexte 30 s", "Part des lignes sans historique complet (max)", f"{100 * sh:.1f} %",
            "OK" if sh <= SANS_HISTORIQUE_OK else "ATTENTION", "démarrage à froid : ces lignes ont un contexte tronqué")
    cx = float(c["part_contexte_ge1"].min())
    ajouter("C session + contexte 30 s", "Part des lignes avec au moins 1 événement récent de la même source (min)",
            f"{100 * cx:.1f} %", "OK" if cx >= CONTEXTE_OK else "ATTENTION",
            "sinon le contexte est vide pour la plupart des lignes")
    return pd.DataFrame(L)


def afficher(df: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    for u, g in df.groupby("unite", sort=False):
        ok = int((g["statut"] == "OK").sum())
        print(f"\n{u}  ({ok}/{len(g)} OK)")
        for _, r in g.iterrows():
            print(f"  [{r['statut']:<9}] {r['critere']} : {r['valeur']}")
            if r["commentaire"]:
                print(f"              -> {r['commentaire']}")
    print("\nCes chiffres éclairent le choix ; ils ne le font pas à ta place.\n" + "=" * 100)


def main() -> None:
    p = argparse.ArgumentParser(description="Exploration pour choisir l'unité d'observation")
    p.add_argument("--data", nargs="+", default=[str(RACINE / "data")])
    p.add_argument("--train", default="Logs_Traffic1.parquet")
    p.add_argument("--test", default="Logs_Traffic2.parquet")
    p.add_argument("--vd", default="VDOM_WEB")
    p.add_argument("--sortie", default=str(RACINE / "reports" / "eda_unite"))
    a = p.parse_args()
    dossiers = [Path(d) for d in a.data]
    ch_train, ch_test = localiser(a.train, dossiers), localiser(a.test, dossiers)
    if ch_train is None or ch_test is None:
        raise SystemExit(f"Fichier introuvable : train={ch_train} test={ch_test}")
    jeux = [Jeu("train", ch_train, a.vd).charger(), Jeu("test", ch_test, a.vd).charger()]
    for j in jeux:
        print(f"[{j.role}] {j.chemin.name}[{a.vd}] : {len(j.df)} lignes, {j.duree_s:.0f} s")

    t = explorer(jeux)
    verdicts = lecture(t)
    afficher(verdicts)

    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    noms = {"a_sessions": "A_sessions", "a_cat": "A_categorielles", "a_num": "A_numeriques",
            "a_dens": "A_densite", "b_res": "B_entites_par_fenetre", "b_top": "B_top_entites_30s",
            "c_ctx": "C_contexte"}
    md = ["# Exploration pour le choix de l'unité d'observation\n", "## Lecture synthétique\n", en_markdown(verdicts)]
    for k, nom in noms.items():
        t[k].to_csv(sortie / f"{nom}.csv", index=False, encoding="utf-8-sig")
        md += [f"\n## {nom}\n", en_markdown(t[k])]
    verdicts.to_csv(sortie / "lecture_synthetique.csv", index=False, encoding="utf-8-sig")
    (sortie / "rapport_unite_observation.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Rapports écrits dans {sortie}")


if __name__ == "__main__":
    main()