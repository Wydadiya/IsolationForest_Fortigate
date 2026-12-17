#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eda_interne_externe.py : script INDÉPENDANT (il ne dépend d'aucun autre fichier du projet).

Trois questions, posées sur Traffic1[VDOM_WEB] (train) et Traffic2[VDOM_WEB] (test) :

  1. Répartition INTERNE / EXTERNE : combien de lignes, de sources et d'entités (source x fenêtre)
     viennent d'adresses privées, publiques ou autres ? Qui sont les plus gros émetteurs internes ?
  2. Chez les sources EXTERNES seulement : combien d'entités de type scan (ports distincts élevés)
     et de rafales de refus ? Quelles sont les plus marquantes ? Quels blocs /16 reviennent ?
  3. IPS : les sources externes remarquables (scan, rafale de refus, gros émetteurs externes) et leurs
     blocs /16 apparaissent-ils dans les fichiers IPS ? Avec quelles attaques, gravités, actions ?

Aucun parquet n'est modifié. Les seuils sont des repères de travail, pas des règles.
La classification utilise le module `ipaddress` de Python (privée / publique / autre).

Usage :
    python eda_interne_externe.py --data data --train Logs_Traffic1.parquet --test Logs_Traffic2.parquet \
        --ips Logs_IPS.parquet IPS_Logs.parquet --fenetre 30
"""
from __future__ import annotations

import argparse
import ipaddress
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RACINE = Path(__file__).resolve().parent

COLONNES_TRAFIC = ["eventtime", "vd", "srcip", "dstip", "dstport", "action"]
COLONNES_IPS = ["eventtime", "srcip", "attack", "severity", "action", "vd", "dstip", "dstport"]

# Repères indicatifs (identiques à l'exploration précédente)
SEUIL_PORTS_SCAN = 20
SEUIL_DENY_EVT = 20
SEUIL_DENY_PART = 0.5
TOP_GROS_EMETTEURS_EXTERNES = 10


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


def ts(ns) -> str:
    return "" if pd.isna(ns) else str(pd.to_datetime(int(ns), unit="ns", utc=True))


def classer_ip(valeur) -> str:
    try:
        ip = ipaddress.ip_address(str(valeur).strip())
    except ValueError:
        return "invalide"
    if ip.is_global:
        return "publique"
    if ip.is_private:
        return "privee"
    return "autre"


def bloc16(valeur) -> str:
    """Bloc /16 pour une adresse IPv4 (ex. 105.190.0.0/16), sinon chaîne vide."""
    p = str(valeur).strip().split(".")
    if len(p) == 4 and all(x.isdigit() for x in p):
        return f"{p[0]}.{p[1]}.0.0/16"
    return ""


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
# Un jeu de trafic filtré sur un VDOM
# --------------------------------------------------------------------------- #

class Jeu:
    def __init__(self, role: str, chemin: Path, vd: str):
        self.role, self.chemin, self.vd = role, chemin, vd

    def charger(self) -> "Jeu":
        schema = pq.read_schema(self.chemin).names
        manquantes = [c for c in ("vd", "eventtime", "srcip") if c not in schema]
        if manquantes:
            raise SystemExit(f"[{self.role}] colonnes indispensables absentes : {manquantes}")
        df = pd.read_parquet(self.chemin, columns=[c for c in COLONNES_TRAFIC if c in schema])
        df = df[df["vd"].astype(str).str.strip() == self.vd].reset_index(drop=True)
        t = vers_ns(df["eventtime"])
        df = df[t.notna()].reset_index(drop=True)
        t = t[t.notna()].reset_index(drop=True).astype("int64")
        self.t_min = int(t.min())
        df["_s"] = (t - self.t_min) / 1e9
        self.duree_s = float(df["_s"].max())
        df["_deny"] = (df["action"].astype(str).str.strip() == "deny") if "action" in df else False
        df["srcip"] = df["srcip"].astype(str).str.strip()
        mapping = {ip: classer_ip(ip) for ip in df["srcip"].unique()}
        df["_classe"] = df["srcip"].map(mapping)
        df["_bloc"] = df["srcip"].map(bloc16)
        self.df = df
        return self

    def entites(self, w: int) -> tuple[pd.DataFrame, int]:
        d = self.df.copy()
        d["fen"] = (d["_s"] // w).astype(int)
        complete = (d["fen"] + 1) * w <= self.duree_s + 1e-9
        retirees = int((~complete).sum())
        d = d[complete]
        g = d.groupby(["srcip", "fen"]).agg(
            n=("srcip", "size"),
            ports=("dstport", "nunique") if "dstport" in d.columns else ("srcip", "size"),
            dsts=("dstip", "nunique") if "dstip" in d.columns else ("srcip", "size"),
            deny=("_deny", "sum")).reset_index()
        g["classe"] = g["srcip"].map(dict(zip(d["srcip"], d["_classe"])))
        g["bloc"] = g["srcip"].map(bloc16)
        g["scan"] = g["ports"] >= SEUIL_PORTS_SCAN
        g["rafale_refus"] = (g["n"] >= SEUIL_DENY_EVT) & (g["deny"] / g["n"] >= SEUIL_DENY_PART)
        return g, retirees


# --------------------------------------------------------------------------- #
# Question 1 et 2 : interne / externe
# --------------------------------------------------------------------------- #

def resume_par_classe(jeu: Jeu, g: pd.DataFrame) -> pd.DataFrame:
    n_total = len(jeu.df)
    lignes = []
    for classe in ["privee", "publique", "autre", "invalide"]:
        dl = jeu.df[jeu.df["_classe"] == classe]
        ge = g[g["classe"] == classe]
        if dl.empty and ge.empty:
            continue
        lignes.append({
            "jeu": jeu.role, "classe": classe, "lignes": len(dl),
            "part_lignes_pct": round(100 * len(dl) / n_total, 2),
            "sources": int(dl["srcip"].nunique()), "entites": len(ge),
            "part_lignes_deny_pct": round(100 * float(dl["_deny"].mean()), 2) if len(dl) else np.nan,
            "evt_p50": float(ge["n"].quantile(.5)) if len(ge) else np.nan,
            "evt_p90": float(ge["n"].quantile(.9)) if len(ge) else np.nan,
            "evt_p99": float(ge["n"].quantile(.99)) if len(ge) else np.nan,
            "evt_max": int(ge["n"].max()) if len(ge) else 0,
            "part_entites_ge3_evt": round(float((ge["n"] >= 3).mean()), 3) if len(ge) else np.nan,
            "ports_p99": float(ge["ports"].quantile(.99)) if len(ge) else np.nan,
            "ports_max": int(ge["ports"].max()) if len(ge) else 0,
            "entites_type_scan": int(ge["scan"].sum()),
            "entites_rafale_refus": int(ge["rafale_refus"].sum()),
            "sources_type_scan": int(ge.loc[ge["scan"], "srcip"].nunique()),
            "sources_rafale_refus": int(ge.loc[ge["rafale_refus"], "srcip"].nunique()),
        })
    return pd.DataFrame(lignes)


def gros_emetteurs_internes(jeu: Jeu, k: int = 10) -> pd.DataFrame:
    d = jeu.df[jeu.df["_classe"] == "privee"]
    vc = d["srcip"].value_counts().head(k)
    return pd.DataFrame({"jeu": jeu.role, "srcip": vc.index, "lignes": vc.values,
                         "part_lignes_totales_pct": (100 * vc.values / len(jeu.df)).round(2)})


def tops_externes(jeu: Jeu, g: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    ext = g[g["classe"] == "publique"]
    sorties = []
    for crit in ("ports", "deny", "n"):
        t = ext.sort_values(crit, ascending=False).head(k).copy()
        t.insert(0, "critere", crit)
        t.insert(0, "jeu", jeu.role)
        sorties.append(t[["jeu", "critere", "srcip", "bloc", "fen", "n", "ports", "dsts", "deny"]])
    return pd.concat(sorties, ignore_index=True) if sorties else pd.DataFrame()


def blocs_refus(jeu: Jeu, g: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    ext = g[(g["classe"] == "publique") & g["rafale_refus"] & (g["bloc"] != "")]
    if ext.empty:
        return pd.DataFrame()
    t = ext.groupby("bloc").agg(sources=("srcip", "nunique"), entites=("srcip", "size"),
                                refus_total=("deny", "sum")).reset_index()
    t.insert(0, "jeu", jeu.role)
    return t.sort_values("refus_total", ascending=False).head(k)


def sources_remarquables(jeu: Jeu, g: pd.DataFrame) -> pd.DataFrame:
    """Sources externes à recouper avec l'IPS : scans, rafales de refus, plus gros émetteurs externes."""
    ext = g[g["classe"] == "publique"]
    etiquettes: dict[str, set] = {}
    for ip in ext.loc[ext["scan"], "srcip"].unique():
        etiquettes.setdefault(ip, set()).add("scan")
    for ip in ext.loc[ext["rafale_refus"], "srcip"].unique():
        etiquettes.setdefault(ip, set()).add("rafale_refus")
    gros = jeu.df[jeu.df["_classe"] == "publique"]["srcip"].value_counts().head(TOP_GROS_EMETTEURS_EXTERNES)
    for ip in gros.index:
        etiquettes.setdefault(ip, set()).add("gros_emetteur_externe")
    lignes_par_src = jeu.df["srcip"].value_counts()
    return pd.DataFrame([{"jeu": jeu.role, "srcip": ip, "bloc": bloc16(ip),
                          "etiquettes": "+".join(sorted(e)), "lignes": int(lignes_par_src.get(ip, 0))}
                         for ip, e in etiquettes.items()])


# --------------------------------------------------------------------------- #
# Question 3 : recoupement avec l'IPS
# --------------------------------------------------------------------------- #

def top_valeurs(s: pd.Series, k: int = 3) -> str:
    s = s.dropna().astype(str)
    return "; ".join(f"{v}:{c}" for v, c in s.value_counts().head(k).items())


def recouper_ips(remarquables: pd.DataFrame, jeux_g: dict[str, pd.DataFrame],
                 ips_chemins: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    presence, blocs, global_ = [], [], []
    sources_remarq = set(remarquables["srcip"])
    blocs_remarq = set(remarquables["bloc"]) - {""}
    for chemin in ips_chemins:
        schema = pq.read_schema(chemin).names
        ips = pd.read_parquet(chemin, columns=[c for c in COLONNES_IPS if c in schema])
        ips["srcip"] = ips["srcip"].astype(str).str.strip()
        ips["_t"] = vers_ns(ips["eventtime"]) if "eventtime" in ips.columns else pd.NA
        ips["_bloc"] = ips["srcip"].map(bloc16)
        nom = chemin.stem
        # (a) présence des sources remarquables
        sous = ips[ips["srcip"].isin(sources_remarq)]
        for ip, grp in sous.groupby("srcip"):
            presence.append({"ips": nom, "srcip": ip, "evenements_ips": len(grp),
                             "premiere_alerte_utc": ts(grp["_t"].min()), "derniere_alerte_utc": ts(grp["_t"].max()),
                             "attaques_top": top_valeurs(grp["attack"]) if "attack" in grp else "",
                             "gravites": top_valeurs(grp["severity"]) if "severity" in grp else "",
                             "actions_ips": top_valeurs(grp["action"]) if "action" in grp else "",
                             "vd_ips": top_valeurs(grp["vd"]) if "vd" in grp else ""})
        # (b) blocs /16 : les voisins des sources remarquables sont-ils dans l'IPS ?
        sous_b = ips[ips["_bloc"].isin(blocs_remarq)]
        for b, grp in sous_b.groupby("_bloc"):
            blocs.append({"ips": nom, "bloc": b, "sources_ips_distinctes_dans_le_bloc": grp["srcip"].nunique(),
                          "evenements_ips_dans_le_bloc": len(grp),
                          "attaques_top": top_valeurs(grp["attack"]) if "attack" in grp else ""})
        # (c) vue globale : sources externes de chaque jeu connues de l'IPS
        sources_ips = set(ips["srcip"])
        for role, g in jeux_g.items():
            ext = g[g["classe"] == "publique"]
            srcs = set(ext["srcip"])
            commun = srcs & sources_ips
            global_.append({"ips": nom, "jeu": role, "sources_externes": len(srcs),
                            "dont_connues_de_l_ips": len(commun),
                            "part_pct": round(100 * len(commun) / max(len(srcs), 1), 2),
                            "entites_externes_concernees": int(ext["srcip"].isin(commun).sum())})
    return pd.DataFrame(presence), pd.DataFrame(blocs), pd.DataFrame(global_)


# --------------------------------------------------------------------------- #
# Programme principal
# --------------------------------------------------------------------------- #

def main() -> None:
    p = argparse.ArgumentParser(description="Interne/externe, scans et refus chez les externes, recoupement IPS")
    p.add_argument("--data", nargs="+", default=[str(RACINE / "data")])
    p.add_argument("--train", default="Logs_Traffic1.parquet")
    p.add_argument("--test", default="Logs_Traffic2.parquet")
    p.add_argument("--vd", default="VDOM_WEB")
    p.add_argument("--ips", nargs="*", default=["Logs_IPS.parquet", "IPS_Logs.parquet"])
    p.add_argument("--fenetre", type=int, default=30)
    p.add_argument("--sortie", default=str(RACINE / "reports" / "eda_interne_externe"))
    a = p.parse_args()

    dossiers = [Path(d) for d in a.data]
    ch_train, ch_test = localiser(a.train, dossiers), localiser(a.test, dossiers)
    if ch_train is None or ch_test is None:
        raise SystemExit(f"Fichier introuvable : train={ch_train} test={ch_test}")
    ips_chemins = [c for c in (localiser(n, dossiers) for n in a.ips) if c is not None]
    print(f"[ips] {[c.name for c in ips_chemins] or 'aucun fichier IPS trouvé'}")

    jeux = [Jeu("train", ch_train, a.vd).charger(), Jeu("test", ch_test, a.vd).charger()]
    res, internes, tops, blocs_r, remarq = [], [], [], [], []
    jeux_g: dict[str, pd.DataFrame] = {}
    for j in jeux:
        g, retirees = j.entites(a.fenetre)
        jeux_g[j.role] = g
        print(f"[{j.role}] {len(j.df)} lignes, {len(g)} entités ({a.fenetre} s), "
              f"{retirees} lignes en fenêtre incomplète écartées")
        res.append(resume_par_classe(j, g))
        internes.append(gros_emetteurs_internes(j))
        tops.append(tops_externes(j, g))
        blocs_r.append(blocs_refus(j, g))
        remarq.append(sources_remarquables(j, g))

    t_res = pd.concat(res, ignore_index=True)
    t_int = pd.concat(internes, ignore_index=True)
    t_top = pd.concat(tops, ignore_index=True)
    t_blocs = pd.concat([b for b in blocs_r if not b.empty], ignore_index=True) if any(
        not b.empty for b in blocs_r) else pd.DataFrame()
    t_remarq = pd.concat(remarq, ignore_index=True)

    t_pres = t_bloc_ips = t_glob = pd.DataFrame()
    if ips_chemins and not t_remarq.empty:
        t_pres, t_bloc_ips, t_glob = recouper_ips(t_remarq, jeux_g, ips_chemins)
        if not t_pres.empty:
            t_remarq = t_remarq.merge(
                t_pres.groupby("srcip").agg(ips_fichiers=("ips", lambda s: "+".join(sorted(set(s)))),
                                            evenements_ips=("evenements_ips", "sum")).reset_index(),
                on="srcip", how="left")
            t_remarq["evenements_ips"] = t_remarq["evenements_ips"].fillna(0).astype(int)
        else:
            t_remarq["evenements_ips"] = 0

    # affichage console
    print("\n=== 1. Répartition par classe d'adresse source ===")
    print(t_res[["jeu", "classe", "lignes", "part_lignes_pct", "sources", "entites",
                 "entites_type_scan", "entites_rafale_refus"]].to_string(index=False))
    if not t_remarq.empty:
        print("\n=== 3. Sources externes remarquables (extrait) ===")
        cols = [c for c in ("jeu", "srcip", "etiquettes", "lignes", "evenements_ips") if c in t_remarq.columns]
        print(t_remarq[cols].sort_values("lignes", ascending=False).head(20).to_string(index=False))

    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    tables = {
        "1_repartition_par_classe": t_res, "1b_gros_emetteurs_internes": t_int,
        "2_top_entites_externes": t_top, "2b_blocs_16_en_rafale_de_refus": t_blocs,
        "3_sources_externes_remarquables": t_remarq, "3b_presence_dans_l_ips": t_pres,
        "3c_blocs_16_dans_l_ips": t_bloc_ips, "3d_sources_externes_connues_de_l_ips": t_glob}
    md = [f"# Interne / externe, scans, refus et IPS (fenêtre {a.fenetre} s, {a.vd})\n",
          "Classes : privée = RFC 1918 et assimilées ; publique = adresse routable ; autre = ni l'une ni l'autre.\n"]
    for nom, df in tables.items():
        df.to_csv(sortie / f"{nom}.csv", index=False, encoding="utf-8-sig")
        md += [f"\n## {nom}\n", en_markdown(df)]
    (sortie / "rapport_interne_externe.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nRapports écrits dans {sortie}")


if __name__ == "__main__":
    main()