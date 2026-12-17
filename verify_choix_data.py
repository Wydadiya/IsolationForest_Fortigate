#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verif_suggestion2.py : le plan "entraîner sur Traffic1[VDOM_WEB], tester sur Traffic2[VDOM_WEB]"
est-il faisable ?

Le script répond par une liste de contrôles (OK / ATTENTION / BLOQUANT) :
  1. Volumes suffisants (lignes, sessions, fenêtres temporelles)
  2. Aucune ligne commune entre train et test (même `id`) -> pas de fuite
  3. Sens du temps : le train précède le test
  4. Même équipement (devname / devid)
  5. Décalage de distribution train -> test (valeurs jamais vues, distance de Jensen-Shannon,
     statistique de Kolmogorov-Smirnov sur les variables numériques)
  6. Assez d'entités (srcip, fenêtre) pour un modèle agrégé
  7. Références faibles disponibles (deny, échecs de connexion, sources présentes dans l'IPS)
  8. Assez de sources "normales" pour recevoir des anomalies injectées

Aucun parquet n'est modifié ; seules ~22 colonnes sont lues. Pas de dépendance à scipy.

Usage :
    python verif_suggestion2.py --data data --train Logs_Traffic1.parquet --test Logs_Traffic2.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RACINE = Path(__file__).resolve().parent

COLONNES = ["id", "eventtime", "vd", "devname", "devid", "sessionid", "logid", "action",
            "srcip", "dstip", "dstport", "proto", "service", "srcintf", "dstintf", "policyid",
            "sentbyte", "rcvdbyte", "sentpkt", "rcvdpkt", "duration", "crlevel"]
NUM = ["sentbyte", "rcvdbyte", "sentpkt", "rcvdpkt", "duration"]
CAT = ["service", "proto", "action", "dstintf", "srcintf", "policyid", "dstport"]

# Seuils indicatifs (choix de travail, à ajuster)
MIN_LIGNES = 5_000            # en dessous : BLOQUANT
MIN_ENTITES_OK = 300          # entités (srcip, fenêtre) pour un modèle agrégé
MIN_ENTITES_ATTENTION = 100
INCONNU_OK, INCONNU_ATTENTION = 0.10, 0.25   # part des lignes test avec valeur jamais vue
JS_OK, JS_ATTENTION = 0.10, 0.30             # distance de Jensen-Shannon (0 à 1)
KS_OK, KS_ATTENTION = 0.10, 0.30             # statistique de Kolmogorov-Smirnov (0 à 1)
MIN_SOURCES_INJECTION = 50    # sources test avec >= 5 événements
MIN_SOURCES_IPS = 5           # sources test connues de l'IPS pour un contrôle de plausibilité


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #

def non_vide(s: pd.Series) -> pd.Series:
    return s.notna() & s.astype(str).str.strip().ne("")


def vers_ns(serie: pd.Series) -> pd.Series:
    """eventtime (texte) -> nanosecondes (Int64), sans passer par float."""
    sortie = pd.Series(pd.array([pd.NA] * len(serie), dtype="Int64"), index=serie.index)
    s = serie[non_vide(serie)]
    num = pd.to_numeric(s, errors="coerce").dropna()
    if num.empty:
        return sortie
    med = float(num.median())
    facteur = 1 if med > 1e17 else 10 ** 3 if med > 1e14 else 10 ** 6 if med > 1e11 else 10 ** 9
    sortie.loc[num.index] = num.astype("int64").values * facteur
    return sortie


def ts(ns: int) -> str:
    return str(pd.to_datetime(int(ns), unit="ns", utc=True))


def js_distance(a: pd.Series, b: pd.Series) -> float:
    ca, cb = a.value_counts(), b.value_counts()
    cles = ca.index.union(cb.index)
    p = ca.reindex(cles, fill_value=0).to_numpy(float)
    q = cb.reindex(cles, fill_value=0).to_numpy(float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(x, y):
        k = x > 0
        return float(np.sum(x[k] * np.log2(x[k] / y[k])))

    return float(np.sqrt(0.5 * kl(p, m) + 0.5 * kl(q, m)))


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a), np.sort(b)
    tout = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, tout, side="right") / len(a)
                               - np.searchsorted(b, tout, side="right") / len(b))))


def en_markdown(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(vide)_\n"
    d = df.astype(object).where(df.notna(), "").apply(lambda c: c.map(str))
    ent = "| " + " | ".join(d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    lig = ["| " + " | ".join(v.replace("|", "/") for v in r) + " |" for r in d.values]
    return "\n".join([ent, sep, *lig]) + "\n"


# --------------------------------------------------------------------------- #
# Un jeu (fichier filtré sur un VDOM)
# --------------------------------------------------------------------------- #

class Jeu:
    def __init__(self, role: str, chemin: Path, vd: str):
        self.role, self.chemin, self.vd = role, chemin, vd
        self.df = pd.DataFrame()
        self.lignes_fichier = 0

    def charger(self) -> "Jeu":
        schema = pq.read_schema(self.chemin)
        manquantes = [c for c in ("vd", "eventtime", "id", "srcip") if c not in schema.names]
        if manquantes:
            raise SystemExit(f"[{self.role}] colonnes indispensables absentes : {manquantes}")
        cols = [c for c in COLONNES if c in schema.names]
        df = pd.read_parquet(self.chemin, columns=cols)
        self.lignes_fichier = len(df)
        df = df[df["vd"].astype(str).str.strip() == self.vd].reset_index(drop=True)
        df["_t"] = vers_ns(df["eventtime"])
        for c in NUM:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        self.df = df
        v = df["_t"].dropna()
        self.t_min = int(v.min()) if len(v) else None
        self.t_max = int(v.max()) if len(v) else None
        return self

    def nb_sessions(self) -> int:
        cles = [c for c in ("devid", "vd", "sessionid") if c in self.df.columns]
        return int(self.df.drop_duplicates(subset=cles).shape[0]) if "sessionid" in cles else len(self.df)

    def entites_fenetres(self, w: int) -> tuple[int, float, float]:
        t = self.df["_t"].dropna().astype("int64")
        fen = (t - t.min()) // (w * 10 ** 9)
        g = pd.DataFrame({"src": self.df.loc[t.index, "srcip"].values, "fen": fen.values})
        tailles = g.groupby(["src", "fen"]).size()
        return len(tailles), float(tailles.median()), float((tailles >= 3).mean())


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
# Vérification
# --------------------------------------------------------------------------- #

class Verification:
    def __init__(self, train: Jeu, test: Jeu, ips_chemins: list[Path], fenetres: list[int]):
        self.train, self.test, self.ips_chemins, self.fenetres = train, test, ips_chemins, fenetres
        self.controles: list[dict] = []
        self.t_cat = pd.DataFrame()
        self.t_num = pd.DataFrame()
        self.t_ent = pd.DataFrame()
        self.t_ips = pd.DataFrame()

    def _ajouter(self, controle: str, valeur, seuil: str, statut: str, commentaire: str = "") -> None:
        self.controles.append({"controle": controle, "valeur": valeur, "seuil": seuil,
                               "statut": statut, "commentaire": commentaire})

    def lancer(self) -> "Verification":
        a, b = self.train, self.test
        # 1. volumes ---------------------------------------------------------
        for j in (a, b):
            n = len(j.df)
            duree = (j.t_max - j.t_min) / 1e9 if j.t_min is not None else 0
            statut = "OK" if n >= MIN_LIGNES else "BLOQUANT"
            self._ajouter(f"Lignes {j.role} ({j.vd})", n, f">= {MIN_LIGNES}", statut,
                          f"{ts(j.t_min)} -> {ts(j.t_max)} ({duree:.0f} s) ; {j.nb_sessions()} sessions ; "
                          f"{j.lignes_fichier} lignes dans le fichier avant filtre")
        # 2. fuite par id ----------------------------------------------------
        communs = len(set(a.df["id"]) & set(b.df["id"]))
        self._ajouter("Lignes communes train/test (même id)", communs, "= 0",
                      "OK" if communs == 0 else "BLOQUANT",
                      "aucune fuite directe" if communs == 0 else "des lignes identiques sont des deux côtés")
        # 3. sens du temps ---------------------------------------------------
        if a.t_max is not None and b.t_min is not None:
            ordre = a.t_max < b.t_min
            self._ajouter("Le train précède le test", "oui" if ordre else "non", "oui",
                          "OK" if ordre else "ATTENTION",
                          "sens passé -> futur" if ordre else "le test est antérieur au train : sens inversé, à signaler")
        # 4. équipement ------------------------------------------------------
        for col in ("devname", "devid"):
            if col in a.df.columns and col in b.df.columns:
                ea, eb = set(a.df[col].dropna()), set(b.df[col].dropna())
                ok = ea == eb
                self._ajouter(f"Même {col}", "oui" if ok else "non", "oui", "OK" if ok else "ATTENTION",
                              f"train={sorted(ea)} ; test={sorted(eb)}")
        # 5. décalage de distribution ---------------------------------------
        self._decalage()
        # 6. entités ---------------------------------------------------------
        lignes = []
        for w in self.fenetres:
            na, mda, pa = a.entites_fenetres(w)
            nb, mdb, pb = b.entites_fenetres(w)
            lignes.append({"fenetre_s": w, "entites_train": na, "mediane_evts_train": mda,
                           "part_ge3_train": round(pa, 3), "entites_test": nb,
                           "mediane_evts_test": mdb, "part_ge3_test": round(pb, 3)})
            statut = ("OK" if min(na, nb) >= MIN_ENTITES_OK
                      else "ATTENTION" if min(na, nb) >= MIN_ENTITES_ATTENTION else "ATTENTION")
            self._ajouter(f"Entités (srcip, fenêtre {w} s) train / test", f"{na} / {nb}",
                          f">= {MIN_ENTITES_OK}", statut,
                          "suffisant pour un modèle agrégé" if statut == "OK"
                          else "peu d'entités : privilégier le niveau session ou une fenêtre plus courte")
        self.t_ent = pd.DataFrame(lignes)
        # 7. références faibles ---------------------------------------------
        self._references()
        # 8. injection -------------------------------------------------------
        compte = b.df["srcip"].value_counts()
        cand = int((compte >= 5).sum())
        self._ajouter("Sources test avec >= 5 événements (candidates à l'injection)", cand,
                      f">= {MIN_SOURCES_INJECTION}", "OK" if cand >= MIN_SOURCES_INJECTION else "ATTENTION",
                      "assez de sources réelles pour y greffer des scans/brute force/exfiltration")
        return self

    def _decalage(self) -> None:
        a, b = self.train.df, self.test.df
        lc, ln = [], []
        for c in CAT:
            if c in a.columns and c in b.columns:
                sa, sb = a[c].astype(str), b[c].astype(str)
                vus = set(sa)
                inconnu = float((~sb.isin(vus)).mean())
                js = js_distance(sa, sb)
                lc.append({"variable": c, "modalites_train": sa.nunique(), "modalites_test": sb.nunique(),
                           "part_test_valeur_inconnue": round(inconnu, 4), "jensen_shannon": round(js, 4)})
        self.t_cat = pd.DataFrame(lc)
        for c in NUM:
            if c in a.columns and c in b.columns:
                xa = np.log1p(a[c].dropna().clip(lower=0).to_numpy(float))
                xb = np.log1p(b[c].dropna().clip(lower=0).to_numpy(float))
                if len(xa) and len(xb):
                    ln.append({"variable": f"log1p({c})", "mediane_train": round(float(np.median(xa)), 3),
                               "mediane_test": round(float(np.median(xb)), 3),
                               "ks": round(ks_stat(xa, xb), 4)})
        self.t_num = pd.DataFrame(ln)
        # synthèse en contrôles
        for var in ("dstport", "service"):
            r = self.t_cat[self.t_cat["variable"] == var]
            if not r.empty:
                v = float(r["part_test_valeur_inconnue"].iloc[0])
                self._ajouter(f"Part du test avec {var} jamais vu au train", round(v, 4),
                              f"<= {INCONNU_OK}", "OK" if v <= INCONNU_OK else "ATTENTION",
                              "valeurs rares ou nouvelles : seront naturellement signalées comme anomalies"
                              if v > INCONNU_OK else "")
        if not self.t_cat.empty:
            mjs = float(self.t_cat["jensen_shannon"].max())
            var = self.t_cat.loc[self.t_cat["jensen_shannon"].idxmax(), "variable"]
            self._ajouter("Décalage catégoriel maximal (Jensen-Shannon)", f"{mjs:.3f} ({var})",
                          f"<= {JS_OK}", "OK" if mjs <= JS_OK else "ATTENTION",
                          "0 = identique, 1 = disjoint")
        if not self.t_num.empty:
            mks = float(self.t_num["ks"].max())
            var = self.t_num.loc[self.t_num["ks"].idxmax(), "variable"]
            self._ajouter("Décalage numérique maximal (Kolmogorov-Smirnov)", f"{mks:.3f} ({var})",
                          f"<= {KS_OK}", "OK" if mks <= KS_OK else "ATTENTION",
                          "au-dessus de 0,3 le « normal » du train diffère nettement de celui du test")
        sa, sb = set(a["srcip"]), set(b["srcip"])
        self._ajouter("Part des sources du test déjà vues au train", round(len(sa & sb) / max(len(sb), 1), 3),
                      "information", "OK", "faible = test sur des sources nouvelles (généralisation plus dure)")

    def _references(self) -> None:
        for j in (self.train, self.test):
            df = j.df
            deny = float((df["action"].astype(str).str.strip() == "deny").mean()) if "action" in df else np.nan
            echec = float((df["logid"].astype(str).str.strip() == "0000000011").mean()) if "logid" in df else np.nan
            self._ajouter(f"Part de deny / échecs de connexion ({j.role})",
                          f"{100 * deny:.1f} % / {100 * echec:.1f} %", "information", "OK",
                          "détecteur natif de comparaison (pas une vérité terrain)")
        lignes = []
        for p in self.ips_chemins:
            sch = pq.read_schema(p).names
            cols = [c for c in ("srcip", "eventtime") if c in sch]
            ips = pd.read_parquet(p, columns=cols)
            sources_ips = set(ips["srcip"].dropna().astype(str))
            ips_t = vers_ns(ips["eventtime"]) if "eventtime" in ips else None
            for j in (self.train, self.test):
                srcs = set(j.df["srcip"].astype(str))
                inter = srcs & sources_ips
                dans = int(ips_t.between(j.t_min, j.t_max).fillna(False).sum()) if ips_t is not None else None
                lignes.append({"ips": p.stem, "jeu": j.role, "sources_ips_total": len(sources_ips),
                               "sources_communes": len(inter),
                               "lignes_de_ces_sources": int(j.df["srcip"].astype(str).isin(inter).sum()),
                               "alertes_ips_dans_la_fenetre": dans})
        self.t_ips = pd.DataFrame(lignes)
        if not self.t_ips.empty:
            t = self.t_ips[self.t_ips["jeu"] == self.test.role]
            m = int(t["sources_communes"].max()) if len(t) else 0
            self._ajouter("Sources du test connues de l'IPS (max sur les fichiers IPS)", m,
                          f">= {MIN_SOURCES_IPS}", "OK" if m >= MIN_SOURCES_IPS else "ATTENTION",
                          "contrôle de plausibilité possible (rang de ces sources) mais pas de métrique chiffrée")

    # -- sortie --------------------------------------------------------------
    def verdict(self) -> str:
        statuts = {c["statut"] for c in self.controles}
        if "BLOQUANT" in statuts:
            return "NON FAISABLE EN L'ÉTAT (au moins un contrôle bloquant)"
        if "ATTENTION" in statuts:
            return "FAISABLE AVEC RÉSERVES (voir les contrôles ATTENTION)"
        return "FAISABLE"

    def exporter(self, dossier: Path) -> None:
        dossier.mkdir(parents=True, exist_ok=True)
        c = pd.DataFrame(self.controles)
        c.to_csv(dossier / "controles.csv", index=False, encoding="utf-8-sig")
        self.t_cat.to_csv(dossier / "decalage_categoriel.csv", index=False, encoding="utf-8-sig")
        self.t_num.to_csv(dossier / "decalage_numerique.csv", index=False, encoding="utf-8-sig")
        self.t_ent.to_csv(dossier / "entites_fenetres.csv", index=False, encoding="utf-8-sig")
        self.t_ips.to_csv(dossier / "sources_ips.csv", index=False, encoding="utf-8-sig")
        md = [f"# Vérification : train = {self.train.chemin.name}[{self.train.vd}], "
              f"test = {self.test.chemin.name}[{self.test.vd}]\n",
              f"**Verdict : {self.verdict()}**\n",
              "## Contrôles\n", en_markdown(c),
              "## Décalage catégoriel\n", en_markdown(self.t_cat),
              "## Décalage numérique\n", en_markdown(self.t_num),
              "## Entités (srcip, fenêtre)\n", en_markdown(self.t_ent),
              "## Sources communes avec l'IPS\n", en_markdown(self.t_ips)]
        (dossier / "rapport_verification.md").write_text("\n".join(md), encoding="utf-8")

    def afficher(self) -> None:
        print("\n" + "=" * 100)
        for c in self.controles:
            print(f"[{c['statut']:<9}] {c['controle']} : {c['valeur']}  (seuil {c['seuil']})")
            if c["commentaire"]:
                print(f"            -> {c['commentaire']}")
        print("=" * 100)
        print(f"VERDICT : {self.verdict()}\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Faisabilité : train Traffic1[WEB] / test Traffic2[WEB]")
    p.add_argument("--data", nargs="+", default=[str(RACINE / "data")])
    p.add_argument("--train", default="Logs_Traffic1.parquet")
    p.add_argument("--test", default="Logs_Traffic2.parquet")
    p.add_argument("--vd", default="VDOM_WEB")
    p.add_argument("--ips", nargs="*", default=["Logs_IPS.parquet", "IPS_Logs.parquet"])
    p.add_argument("--fenetres", nargs="+", type=int, default=[10, 30, 60])
    p.add_argument("--sortie", default=str(RACINE / "reports" / "verif_suggestion2"))
    a = p.parse_args()

    dossiers = [Path(d) for d in a.data]
    ch_train, ch_test = localiser(a.train, dossiers), localiser(a.test, dossiers)
    if ch_train is None or ch_test is None:
        raise SystemExit(f"Fichier introuvable : train={ch_train} test={ch_test} (utilise --data / --train / --test)")
    ips = [c for c in (localiser(n, dossiers) for n in a.ips) if c is not None]
    print(f"[train] {ch_train}\n[test]  {ch_test}\n[ips]   {[str(c) for c in ips] or 'aucun'}")

    train = Jeu("train", ch_train, a.vd).charger()
    test = Jeu("test", ch_test, a.vd).charger()
    v = Verification(train, test, ips, a.fenetres).lancer()
    v.afficher()
    v.exporter(Path(a.sortie))
    print(f"Rapports écrits dans {a.sortie}")


if __name__ == "__main__":
    main()