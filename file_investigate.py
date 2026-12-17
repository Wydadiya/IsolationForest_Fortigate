#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
file_selection.py : aide à la décision sur les fichiers de logs FortiGate.

Répond aux questions qui précèdent tout modèle :
  1. Que contient chaque fichier (pare-feu, VDOM, fenêtre, saturation de l'export) ?
  2. Un fichier est-il inclus dans un autre (exports filtrés par VDOM) ? -> recouvrement par `id`
  3. Les champs « natifs » (crscore, crlevel, craction...) sont-ils indépendants de `action` ?
  4. Les alertes IPS tombent-elles dans les fenêtres Traffic (vérité terrain possible) ?
  5. Quelle est l'unité d'observation (lignes de log vs sessions) ?
  6. Quel rôle proposer pour chaque fichier ?

Aucun parquet n'est modifié. Seules les colonnes utiles sont lues (les fichiers
sont volumineux car tout est stocké en texte).

Usage :
    python file_selection.py --data data/batch1 data/batch2 --sortie reports/file_selection
"""
from __future__ import annotations

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RACINE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Paramètres (seuils indicatifs : choix de travail, à ajuster)
# --------------------------------------------------------------------------- #
PLAFOND_EXPORT = 100_000        # limite d'export constatée
SEUIL_INCLUSION = 0.90          # >= 90 % des lignes retrouvées => fichier inclus
SEUIL_FUITE = 0.01              # écart relatif <= 1 % => quasi identité
TOLERANCE_S = 60                # tolérance temporelle pour la jointure IPS/Traffic
MARGE_IPS_S = 7200              # marge de fenêtre pour chercher des alertes IPS
MIN_POSITIFS = 50               # positifs minimum pour parler d'évaluation chiffrée

COLONNES_UTILES = [
    "id", "eventtime", "date", "time", "tz",
    "devid", "devname", "vd", "sessionid", "logid", "msg", "action",
    "srcip", "dstip", "dstport", "proto", "duration", "durationdelta",
    "crlevel", "craction", "crscore", "attack",
]


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #

def famille_depuis_nom(nom: str) -> str:
    jetons = re.split(r"[^a-z0-9]+", nom.lower())

    def a(prefixes: tuple[str, ...]) -> bool:
        return any(j.startswith(p) for j in jetons for p in prefixes)

    if a(("traffic",)):
        return "traffic"
    if a(("ips",)):
        return "ips"
    if a(("ssl",)):
        return "ssl"
    if a(("vpn",)):
        return "vpn"
    if a(("application", "appctrl", "appcontrol")):
        return "applicationcontrol"
    return "autre"


def non_vide(s: pd.Series) -> pd.Series:
    return s.notna() & s.astype(str).str.strip().ne("")


def vers_ns(serie: pd.Series) -> pd.Series:
    """Convertit eventtime (texte) en entiers nanosecondes, sans passer par float."""
    sortie = pd.Series(pd.array([pd.NA] * len(serie), dtype="Int64"), index=serie.index)
    s = serie[non_vide(serie)]
    num = pd.to_numeric(s, errors="coerce").dropna()
    if num.empty:
        return sortie
    mediane = float(num.median())
    if mediane > 1e17:
        facteur = 1
    elif mediane > 1e14:
        facteur = 10 ** 3
    elif mediane > 1e11:
        facteur = 10 ** 6
    else:
        facteur = 10 ** 9
    valeurs = num.astype("int64").values * facteur
    sortie.loc[num.index] = valeurs
    return sortie


def ts(ns: int) -> pd.Timestamp:
    return pd.to_datetime(int(ns), unit="ns", utc=True)


def en_markdown(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(vide)_\n"
    d = df.copy().astype(str)
    entete = "| " + " | ".join(d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    lignes = ["| " + " | ".join(v.replace("|", "/") for v in r) + " |" for r in d.values]
    return "\n".join([entete, sep, *lignes]) + "\n"


# --------------------------------------------------------------------------- #
# Un fichier de logs
# --------------------------------------------------------------------------- #

class FichierLog:
    def __init__(self, nom: str, chemin: Path):
        self.nom = nom
        self.chemin = chemin
        self.famille = famille_depuis_nom(nom)
        self.df = pd.DataFrame()
        self.colonnes_presentes: list[str] = []
        self.nb_colonnes_total = 0
        self.t_min_ns: int | None = None
        self.t_max_ns: int | None = None

    def charger(self) -> "FichierLog":
        schema = pq.read_schema(self.chemin)
        self.nb_colonnes_total = len(schema.names)
        self.colonnes_presentes = [c for c in COLONNES_UTILES if c in schema.names]
        self.df = pd.read_parquet(self.chemin, columns=self.colonnes_presentes)
        for c in self.df.columns:
            if self.df[c].dtype != object:
                self.df[c] = self.df[c].astype(object).where(self.df[c].notna(), None)
        self.df = self.df.reset_index(drop=True)
        self.df["_t"] = vers_ns(self.df["eventtime"]) if "eventtime" in self.df.columns \
            else pd.Series(pd.array([pd.NA] * len(self.df), dtype="Int64"))
        valides = self.df["_t"].dropna()
        if not valides.empty:
            self.t_min_ns, self.t_max_ns = int(valides.min()), int(valides.max())
        # Clé d'identité de ligne : `id` si présent, sinon (sessionid, eventtime)
        if "id" in self.df.columns:
            self.df["_cle"] = self.df["id"].astype(str).str.strip()
            self.cle_utilisee = "id"
        else:
            self.df["_cle"] = (self.df.get("sessionid", "").astype(str) + "|"
                               + self.df.get("eventtime", "").astype(str))
            self.cle_utilisee = "sessionid+eventtime"
        return self

    # -- 1. résumé -----------------------------------------------------------
    def resume(self) -> dict:
        df, n = self.df, len(self.df)
        r: dict = {
            "fichier": self.nom, "famille": self.famille,
            "lignes": n, "colonnes_total": self.nb_colonnes_total,
            "satur_export": n >= PLAFOND_EXPORT,
            "cle_ligne": self.cle_utilisee,
        }
        if self.t_min_ns is not None:
            duree = (self.t_max_ns - self.t_min_ns) / 1e9
            r.update({
                "debut_utc": str(ts(self.t_min_ns)), "fin_utc": str(ts(self.t_max_ns)),
                "duree_s": round(duree, 1),
                "lignes_par_s": round(n / duree, 1) if duree > 0 else np.nan,
            })
            if {"date", "time"} <= set(df.columns):
                local = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str),
                                       errors="coerce")
                utc = pd.to_datetime(df["_t"].dropna().astype("int64"), unit="ns")
                ecart = (utc - local.loc[utc.index]).dt.total_seconds().dropna() / 3600
                if len(ecart):
                    r["ecart_eventtime_vs_date_time_h"] = round(float(ecart.median()), 2)
        for c in ["devname", "devid", "vd"]:
            if c in df.columns:
                vc = df[c].value_counts()
                r[f"nb_{c}"] = int(len(vc))
                r[f"{c}_valeurs"] = "; ".join(f"{k}:{v}" for k, v in vc.head(12).items())
        for c in ["srcip", "dstip"]:
            if c in df.columns:
                vc = df[c].value_counts()
                r[f"nb_{c}"] = int(len(vc))
                r[f"part_top_{c}_pct"] = round(100 * vc.iloc[0] / n, 2) if len(vc) else np.nan
        return r

    def repartition_vd(self) -> pd.DataFrame:
        if "vd" not in self.df.columns:
            return pd.DataFrame()
        vc = self.df["vd"].value_counts().rename_axis("vd").reset_index(name="lignes")
        vc.insert(0, "fichier", self.nom)
        vc["part_pct"] = (100 * vc["lignes"] / len(self.df)).round(2)
        return vc

    # -- 3. fuite des champs natifs -----------------------------------------
    def controle_fuite(self) -> dict:
        df, n = self.df, len(self.df)
        r: dict = {"fichier": self.nom, "lignes": n}
        deny = int((df["action"].astype(str).str.strip() == "deny").sum()) if "action" in df else 0
        if "logid" in df.columns:
            echecs = int((df["logid"].astype(str).str.strip() == "0000000011").sum())
            source_echec = "logid=0000000011"
        elif "msg" in df.columns:
            echecs = int((df["msg"].astype(str).str.strip() == "Connection Failed").sum())
            source_echec = "msg=Connection Failed"
        else:
            echecs, source_echec = 0, "indisponible"
        attendu = deny + echecs
        r.update({"deny": deny, "echecs_connexion": echecs, "source_echecs": source_echec,
                  "deny_plus_echecs": attendu})
        for c in ["crlevel", "craction", "crscore"]:
            r[f"avec_{c}"] = int(non_vide(df[c]).sum()) if c in df.columns else None
        r["avec_attack"] = int(non_vide(df["attack"]).sum()) if "attack" in df.columns else None
        if r.get("avec_crlevel") is not None:
            ecart = r["avec_crlevel"] - attendu
            r["ecart"] = ecart
            if attendu == 0 and r["avec_crlevel"] == 0:
                r["verdict"] = "pas de champs cr* (ni deny/échecs)"
            elif abs(ecart) <= SEUIL_FUITE * max(attendu, 1):
                r["verdict"] = "champs cr* = reflet de deny + échecs (quasi identité) : pas une détection indépendante"
            else:
                r["verdict"] = "écart notable : à examiner"
        else:
            r["verdict"] = "pas de champs cr* dans ce fichier"
        return r

    # -- 5. unité d'observation ----------------------------------------------
    def unite_observation(self) -> dict:
        df, n = self.df, len(self.df)
        cles = [c for c in ("devid", "vd", "sessionid") if c in df.columns]
        r: dict = {"fichier": self.nom, "lignes": n, "cle_session": "+".join(cles)}
        if "sessionid" in cles:
            tailles = df.groupby(cles, dropna=False).size()
            r["sessions_uniques"] = int(len(tailles))
            r["part_lignes_en_surplus_pct"] = round(100 * (1 - len(tailles) / n), 2)
            r["max_lignes_par_session"] = int(tailles.max())
        if "logid" in df.columns:
            r["repartition_logid"] = "; ".join(
                f"{k}:{v}" for k, v in df["logid"].value_counts().head(5).items())
        if "durationdelta" in df.columns:
            r["part_avec_delta_pct"] = round(100 * non_vide(df["durationdelta"]).mean(), 2)
        return r


# --------------------------------------------------------------------------- #
# Analyses entre fichiers
# --------------------------------------------------------------------------- #

class AnalyseInterFichiers:
    def __init__(self, fichiers: dict[str, FichierLog]):
        self.fichiers = fichiers

    def inclusion_par_id(self) -> pd.DataFrame:
        """Pour chaque couple (y, x) de même famille : parmi les lignes de y tombant dans
        la fenêtre de x, quelle part existe aussi dans x (même `id`) ?"""
        lignes = []
        noms = list(self.fichiers)
        for a, b in combinations(noms, 2):
            fa, fb = self.fichiers[a], self.fichiers[b]
            if fa.famille != fb.famille or fa.t_min_ns is None or fb.t_min_ns is None:
                continue
            for y, x in ((fa, fb), (fb, fa)):
                dans_fenetre = y.df["_t"].between(x.t_min_ns, x.t_max_ns).fillna(False)
                n = int(dans_fenetre.sum())
                if n == 0:
                    verdict, partages, couverture = "fenêtres disjointes", 0, np.nan
                else:
                    ids_x = set(x.df["_cle"])
                    partages = int(y.df.loc[dans_fenetre, "_cle"].isin(ids_x).sum())
                    couverture = partages / n
                    if couverture >= SEUIL_INCLUSION:
                        verdict = f"{y.nom} est inclus dans {x.nom} (sur sa fenêtre)"
                    elif couverture <= 0.01:
                        verdict = "même fenêtre mais lignes différentes"
                    else:
                        verdict = "recouvrement partiel"
                lignes.append({
                    "fichier_y": y.nom, "fichier_x": x.nom,
                    "lignes_y_dans_fenetre_x": n, "lignes_partagees_par_id": partages,
                    "couverture_pct": None if couverture != couverture else round(100 * couverture, 1),
                    "verdict": verdict,
                })
        return pd.DataFrame(lignes)

    def faisabilite_ips(self, tolerance_s: int = TOLERANCE_S, marge_s: int = MARGE_IPS_S) -> pd.DataFrame:
        """Les alertes IPS tombent-elles dans les fenêtres Traffic, et se rattachent-elles aux lignes ?"""
        lignes = []
        trafics = [f for f in self.fichiers.values() if f.famille == "traffic"]
        ips = [f for f in self.fichiers.values() if f.famille == "ips"]
        for t in trafics:
            for i in ips:
                if t.t_min_ns is None or i.t_min_ns is None:
                    continue
                dans = i.df["_t"].between(t.t_min_ns, t.t_max_ns).fillna(False)
                r = {
                    "traffic": t.nom, "ips": i.nom,
                    "lignes_traffic": len(t.df),
                    "ips_dans_fenetre_traffic": int(dans.sum()),
                    "traffic_avec_attack": int(non_vide(t.df["attack"]).sum()) if "attack" in t.df else 0,
                }
                # rattachement par sessionid
                if "sessionid" in t.df.columns and "sessionid" in i.df.columns:
                    sess_ips = set(i.df.loc[dans, "sessionid"].dropna().astype(str))
                    r["rattaches_par_sessionid"] = int(t.df["sessionid"].astype(str).isin(sess_ips).sum())
                # rattachement par (srcip, dstip, dstport, proto) + proximité temporelle
                cles = [c for c in ("srcip", "dstip", "dstport", "proto")
                        if c in t.df.columns and c in i.df.columns]
                if len(cles) == 4:
                    marge = int(marge_s * 1e9)
                    pres = i.df["_t"].between(t.t_min_ns - marge, t.t_max_ns + marge).fillna(False)
                    gauche = i.df.loc[pres, cles + ["_t"]].rename(columns={"_t": "_t_ips"}).copy()
                    droite = t.df[cles + ["_t"]].copy()
                    if "duration" in t.df.columns:
                        droite["_dur"] = pd.to_numeric(t.df["duration"], errors="coerce").fillna(0)
                    else:
                        droite["_dur"] = 0
                    droite["_j"] = droite.index
                    for c in cles:
                        gauche[c] = gauche[c].astype(str).str.strip()
                        droite[c] = droite[c].astype(str).str.strip()
                    m = droite.merge(gauche, on=cles, how="inner")
                    if not m.empty:
                        t_ips = m["_t_ips"].astype("int64")
                        t_log = m["_t"].astype("int64")
                        debut = t_log - (m["_dur"] * 1e9).astype("int64") - int(tolerance_s * 1e9)
                        fin = t_log + int(tolerance_s * 1e9)
                        ok = (t_ips >= debut) & (t_ips <= fin)
                        r["rattaches_par_5uplet_temps"] = int(m.loc[ok, "_j"].nunique())
                    else:
                        r["rattaches_par_5uplet_temps"] = 0
                positifs = max(r.get("rattaches_par_sessionid", 0), r.get("rattaches_par_5uplet_temps", 0),
                               r["traffic_avec_attack"])
                r["positifs_max"] = positifs
                r["part_positifs_pct"] = round(100 * positifs / max(len(t.df), 1), 4)
                r["verdict"] = ("évaluation chiffrée envisageable" if positifs >= MIN_POSITIFS
                                else f"insuffisant (< {MIN_POSITIFS} positifs) : référence descriptive seulement")
                lignes.append(r)
        return pd.DataFrame(lignes)


# --------------------------------------------------------------------------- #
# Décision par fichier
# --------------------------------------------------------------------------- #

def proposer_roles(fichiers: dict[str, FichierLog], inclusion: pd.DataFrame,
                   ips: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for nom, f in fichiers.items():
        r = f.resume()
        ligne = {"fichier": nom, "famille": f.famille,
                 "fenetre": f"{r.get('debut_utc', '?')} -> {r.get('fin_utc', '?')}",
                 "lignes_par_s": r.get("lignes_par_s")}
        if f.famille == "traffic":
            nb_vd = r.get("nb_vd")
            ligne["contexte"] = f"{r.get('devname_valeurs', '?')} | vd={nb_vd}"
            inclus_dans = []
            heberge = []
            if not inclusion.empty:
                sel = inclusion[(inclusion["fichier_y"] == nom)
                                & inclusion["verdict"].str.contains("est inclus", na=False)]
                inclus_dans = list(sel["fichier_x"])
                sel2 = inclusion[(inclusion["fichier_x"] == nom)
                                 & inclusion["verdict"].str.contains("est inclus", na=False)]
                heberge = list(sel2["fichier_y"])
            if nb_vd == 1:
                role = "entraînement par contexte (mono-VDOM)"
                raison = "un seul VDOM : comportement homogène, adapté à un Isolation Forest dédié"
            else:
                role = "test hors-contexte / mélange (multi-VDOM)"
                raison = "plusieurs VDOM mélangés : un modèle global flaggerait les VDOM minoritaires"
            if inclus_dans:
                raison += f" ; ATTENTION : inclus dans {', '.join(inclus_dans)} -> dédoublonner par id avant tout découpage"
            if heberge:
                raison += f" ; contient {', '.join(heberge)} sur sa fenêtre -> ne pas les mélanger entre train et test"
            if r.get("satur_export"):
                raison += " ; export saturé (période imposée par la limite)"
            ligne.update({"role_propose": role, "raison": raison})
        elif f.famille == "ips":
            sub = ips[ips["ips"] == nom] if not ips.empty else pd.DataFrame()
            if not sub.empty and (sub["positifs_max"] >= MIN_POSITIFS).any():
                ligne.update({"role_propose": "référence pour évaluation (positifs suffisants)",
                              "raison": "alertes rattachables aux lignes Traffic"})
            else:
                ligne.update({"role_propose": "référence descriptive (pas de vérité terrain)",
                              "raison": f"moins de {MIN_POSITIFS} alertes rattachables aux fenêtres Traffic"})
        else:
            ligne.update({"role_propose": "hors projet (extension)",
                          "raison": "décision du projet : Traffic en dataset principal"})
        lignes.append(ligne)
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------- #
# Orchestration et export
# --------------------------------------------------------------------------- #

def decouvrir(dossiers: list[Path]) -> dict[str, Path]:
    trouves: dict[str, Path] = {}
    for d in dossiers:
        for p in sorted(d.glob("*.parquet")):
            nom = p.stem
            if nom in trouves:
                nom = f"{d.name}_{p.stem}"
            trouves[nom] = p
    return trouves


def main() -> None:
    parser = argparse.ArgumentParser(description="Aide à la décision sur les fichiers de logs FortiGate")
    parser.add_argument("--data", nargs="+", default=[str(RACINE / "data")],
                        help="un ou plusieurs dossiers contenant des .parquet")
    parser.add_argument("--sortie", default=str(RACINE / "investigate_file" / "file_selection"))
    parser.add_argument("--familles", nargs="+", default=["traffic", "ips"],
                        help="familles à charger (traffic, ips, ssl, vpn, applicationcontrol)")
    args = parser.parse_args()

    chemins = decouvrir([Path(d) for d in args.data])
    if not chemins:
        raise SystemExit("Aucun .parquet trouvé.")
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    fichiers: dict[str, FichierLog] = {}
    autres: dict[str, str] = {}
    for nom, chemin in chemins.items():
        fam = famille_depuis_nom(nom)
        if fam in args.familles:
            print(f"[charge] {nom} ({fam})")
            fichiers[nom] = FichierLog(nom, chemin).charger()
        else:
            autres[nom] = fam

    resumes = pd.DataFrame([f.resume() for f in fichiers.values()])
    vd = pd.concat([f.repartition_vd() for f in fichiers.values()], ignore_index=True) \
        if fichiers else pd.DataFrame()
    inter = AnalyseInterFichiers(fichiers)
    inclusion = inter.inclusion_par_id()
    fuite = pd.DataFrame([f.controle_fuite() for f in fichiers.values() if f.famille == "traffic"])
    ips = inter.faisabilite_ips()
    unite = pd.DataFrame([f.unite_observation() for f in fichiers.values() if f.famille == "traffic"])
    roles = proposer_roles(fichiers, inclusion, ips)
    for nom, fam in autres.items():
        roles.loc[len(roles)] = {"fichier": nom, "famille": fam, "role_propose": "hors projet (extension)",
                                 "raison": "non chargé : Traffic en dataset principal"}

    tables = {
        "01_resume_fichiers": resumes, "02_repartition_vd": vd,
        "03_inclusion_par_id": inclusion, "04_fuite_champs_natifs": fuite,
        "05_faisabilite_ips": ips, "06_unite_observation": unite, "07_roles_proposes": roles,
    }
    md = ["# Aide à la décision : fichiers de logs FortiGate\n",
          "Les rôles proposés sont des recommandations à valider (filtres d'export à confirmer avec l'encadrant).\n"]
    for nom, df in tables.items():
        df.to_csv(sortie / f"{nom}.csv", index=False, encoding="utf-8-sig")
        md += [f"\n## {nom}\n", en_markdown(df)]
    (sortie / "rapport_selection.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Rapports écrits dans {sortie}")


if __name__ == "__main__":
    main()