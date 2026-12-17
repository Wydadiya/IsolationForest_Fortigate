#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare les exports Traffic FortiGate avant toute fusion ou modélisation.
Formats: Parquet, CSV, CSV.GZ. Dépendances: pandas, pyarrow.
Usage: python investigate_traffic_exports.py --input-dir "CHEMIN_DU_DOSSIER"
"""
import argparse, itertools, re
from pathlib import Path
import pandas as pd

TRAFFIC_RE = re.compile(r"traffic", re.I)

def norm(x): return str(x).strip().lower().replace(" ", "").replace("-", "_")
def find_col(df, candidates):
    d = {norm(c): c for c in df.columns}
    for c in candidates:
        if norm(c) in d: return d[norm(c)]
    return None

def read_table(p):
    n = p.name.lower()
    if n.endswith(".parquet"): return pd.read_parquet(p)
    if n.endswith(".csv") or n.endswith(".csv.gz"):
        return pd.read_csv(p, sep=None, engine="python", low_memory=False)
    raise ValueError("Format non pris en charge")

def parse_time(df):
    col = find_col(df, ["eventtime", "itime", "timestamp"])
    if col:
        s = df[col]
        if norm(col) == "eventtime":
            num = pd.to_numeric(s, errors="coerce")
            med = num.dropna().abs().median() if num.notna().any() else 0
            if med > 1e17: return pd.to_datetime(num, unit="ns", errors="coerce", utc=True), col
            if med > 1e11: return pd.to_datetime(num, unit="ms", errors="coerce", utc=True), col
            if med > 1e8: return pd.to_datetime(num, unit="s", errors="coerce", utc=True), col
        parsed = pd.to_datetime(s, errors="coerce", utc=True)
        if parsed.notna().sum() >= max(3, int(len(df)*.05)): return parsed, col
    dc, tc = find_col(df,["date"]), find_col(df,["time"])
    if dc and tc and dc != tc:
        return pd.to_datetime(df[dc].astype(str)+" "+df[tc].astype(str), errors="coerce", utc=True), f"{dc}+{tc}"
    return None, None

def nunique(df, candidates):
    c=find_col(df,candidates)
    return int(df[c].dropna().nunique()) if c else None

def top_share(df, candidates):
    c=find_col(df,candidates)
    if not c or df[c].dropna().empty: return None
    return round(float(df[c].value_counts(normalize=True).iloc[0]*100), 3)

def main():
    ap=argparse.ArgumentParser(description="Investigation des fichiers Traffic FortiGate")
    ap.add_argument("--input-dir", default=".", help="Dossier contenant les exports")
    ap.add_argument("--output-dir", default="investigation_traffic", help="Dossier des résultats")
    ap.add_argument("--files", nargs="*", help="Noms de fichiers précis, facultatif")
    args=ap.parse_args(); inp=Path(args.input_dir).expanduser().resolve(); out=Path(args.output_dir).expanduser().resolve(); out.mkdir(parents=True,exist_ok=True)
    if args.files: paths=[(inp/f).resolve() for f in args.files]
    else: paths=[p for p in inp.iterdir() if p.is_file() and TRAFFIC_RE.search(p.stem) and (p.name.lower().endswith((".parquet",".csv",".csv.gz"))) and not p.name.startswith("~$")]
    paths=sorted(set(paths),key=lambda p:p.name.lower())
    if not paths: print(f"Aucun fichier Traffic trouvé dans {inp}. Utilisez --input-dir ou --files."); return 2
    dfs={}; errors=[]
    for p in paths:
        try:
            df=read_table(p); df.columns=[str(c).strip() for c in df.columns]; dfs[p.stem]=df
            print(f"[OK] {p.name}: {len(df):,} lignes × {len(df.columns)} colonnes")
        except Exception as e: errors.append({"fichier":p.name,"erreur":repr(e)}); print(f"[ERREUR] {p.name}: {e}")
    if not dfs: return 2

    summaries=[]; profiles=[]; schemas=[]; times={}; keys={}
    for name,df in dfs.items():
        ts,tcol=parse_time(df)
        if ts is not None: times[name]=ts
        sess=find_col(df,["sessionid","session_id","session"]); evt=find_col(df,["eventtime"])
        src=find_col(df,["srcip","src_ip","sourceip","source_ip"]); dst=find_col(df,["dstip","dst_ip","destinationip","destination_ip"])
        dport=find_col(df,["dstport","dst_port"]); proto=find_col(df,["proto","protocol"]); pol=find_col(df,["policyid","policy_id"])
        summaries.append({
            "fichier":name,"lignes":len(df),"colonnes":len(df.columns),
            "lignes_exactement_dupliquees":int(df.duplicated().sum()),
            "pourcentage_cellules_manquantes":round(float(df.isna().mean().mean()*100),3) if df.size else 0,
            "colonne_temps":tcol,"temps_valides":int(ts.notna().sum()) if ts is not None else None,
            "debut_UTC":str(ts.min()) if ts is not None and ts.notna().any() else None,
            "fin_UTC":str(ts.max()) if ts is not None and ts.notna().any() else None,
            "duree_minutes":round((ts.max()-ts.min()).total_seconds()/60,3) if ts is not None and ts.notna().sum()>1 else None,
            "sessions_uniques":int(df[sess].dropna().nunique()) if sess else None,
            "sessions_vides":int(df[sess].isna().sum()) if sess else None,
            "eventtime_uniques":int(df[evt].dropna().nunique()) if evt else None,
            "srcip_uniques":nunique(df,["srcip","src_ip","sourceip","source_ip"]),
            "dstip_uniques":nunique(df,["dstip","dst_ip","destinationip","destination_ip"]),
            "dstport_uniques":nunique(df,["dstport","dst_port"]),"proto_uniques":nunique(df,["proto","protocol"]),
            "policyid_uniques":nunique(df,["policyid","policy_id"]),
            "part_max_srcip_pct":top_share(df,["srcip","src_ip","sourceip","source_ip"]),
            "part_max_dstip_pct":top_share(df,["dstip","dst_ip","destinationip","destination_ip"]),
            "part_max_dstport_pct":top_share(df,["dstport","dst_port"]),"part_max_proto_pct":top_share(df,["proto","protocol"]),
            "part_max_policyid_pct":top_share(df,["policyid","policy_id"])
        })
        for c in df.columns:
            s=df[c]; nn=s.dropna()
            profiles.append({"fichier":name,"colonne":c,"nom_normalise":norm(c),"type_pandas":str(s.dtype),"non_vides":int(s.notna().sum()),"vides":int(s.isna().sum()),"pourcentage_vide":round(float(s.isna().mean()*100),3),"valeurs_uniques":int(nn.nunique()),"exemple_1":str(nn.iloc[0])[:120] if len(nn) else None,"exemple_2":str(nn.iloc[1])[:120] if len(nn)>1 else None})
        schemas.append({"fichier":name,"colonnes":set(norm(c) for c in df.columns)})
        k={}
        if evt: k["eventtime"]=set(df[evt].dropna().astype(str).unique())
        if sess: k["sessionid"]=set(df[sess].dropna().astype(str).unique())
        flowcols=[find_col(df,["srcip","src_ip"]),find_col(df,["dstip","dst_ip"]),find_col(df,["srcport","src_port"]),find_col(df,["dstport","dst_port"]),find_col(df,["proto","protocol"]),find_col(df,["policyid","policy_id"])]
        if all(flowcols): k["signature_flux"]=set(df[flowcols].astype(str).agg("|".join,axis=1).unique())
        keys[name]=k
    pd.DataFrame(summaries).to_csv(out/"01_resume_fichiers.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(profiles).to_csv(out/"02_profil_colonnes.csv",index=False,encoding="utf-8-sig")

    sr=[]
    for a,b in itertools.combinations(schemas,2):
        ca,cb=a["colonnes"],b["colonnes"]; inter=ca&cb; union=ca|cb
        sr.append({"fichier_A":a["fichier"],"fichier_B":b["fichier"],"colonnes_A":len(ca),"colonnes_B":len(cb),"colonnes_communes":len(inter),"similarite_jaccard_pct":round(100*len(inter)/len(union),2) if union else None,"uniquement_A":", ".join(sorted(ca-cb)),"uniquement_B":", ".join(sorted(cb-ca))})
    pd.DataFrame(sr).to_csv(out/"03_comparaison_schemas.csv",index=False,encoding="utf-8-sig")

    ov=[]
    for a,b in itertools.combinations(dfs,2):
        r={"fichier_A":a,"fichier_B":b}
        for key in ["eventtime","sessionid","signature_flux"]:
            sa,sb=keys[a].get(key),keys[b].get(key)
            if sa is None or sb is None: r[f"{key}_commun"]=None; r[f"{key}_commun_pct_A"]=None; r[f"{key}_commun_pct_B"]=None
            else:
                it=sa&sb; r[f"{key}_commun"]=len(it); r[f"{key}_commun_pct_A"]=round(100*len(it)/len(sa),3) if sa else None; r[f"{key}_commun_pct_B"]=round(100*len(it)/len(sb),3) if sb else None
        if a in times and b in times and times[a].notna().any() and times[b].notna().any():
            ta,tb=times[a].dropna(),times[b].dropna(); sec=max(0,(min(ta.max(),tb.max())-max(ta.min(),tb.min())).total_seconds()); r["chevauchement_temporel_minutes"]=round(sec/60,3); r["plages_temporelles_se_chevauchent"]=sec>0
        else: r["chevauchement_temporel_minutes"]=None; r["plages_temporelles_se_chevauchent"]=None
        ov.append(r)
    pd.DataFrame(ov).to_csv(out/"04_chevauchements_par_paire.csv",index=False,encoding="utf-8-sig")

    dr=[]
    for name,df in dfs.items():
        for candidate in ["action","service","app","appcat","proto","policyid","type","subtype","logid","sentbyte","rcvdbyte","duration","srcport","dstport"]:
            c=find_col(df,[candidate])
            if not c: continue
            counts=df[c].fillna("<NA>").astype(str).value_counts().head(20)
            for rank,(val,count) in enumerate(counts.items(),1): dr.append({"fichier":name,"colonne":c,"valeur":val[:200],"effectif":int(count),"pourcentage":round(100*count/len(df),4) if len(df) else None,"rang_top20":rank})
    pd.DataFrame(dr).to_csv(out/"05_distributions_top20.csv",index=False,encoding="utf-8-sig")
    if errors: pd.DataFrame(errors).to_csv(out/"06_erreurs_lecture.csv",index=False,encoding="utf-8-sig")

    lines=["RAPPORT D'INVESTIGATION — EXPORTS TRAFFIC FORTIGATE","="*58,"",f"Fichiers lus : {len(dfs)}",f"Dossier source : {inp}","","PRUDENCE :","- 100 000 lignes peut indiquer une limite d'export, mais ne le prouve pas.","- Un chevauchement de sessionid/signature indique une relation possible, pas nécessairement des doublons exacts.","- Des périodes qui se chevauchent ne prouvent pas que les filtres sont identiques.","- Une concentration d'IP/ports/policies peut être un filtre ou un comportement réel.","- Ne fusionnez pas automatiquement les fichiers à partir de ce rapport.","","RÉSUMÉ PAR FICHIER"]
    for r in summaries: lines.append(f"- {r['fichier']}: {r['lignes']} lignes, {r['colonnes']} colonnes, {r['debut_UTC']} → {r['fin_UTC']}, durée={r['duree_minutes']} min, sessions={r['sessions_uniques']}, src IP uniques={r['srcip_uniques']}, dst IP uniques={r['dstip_uniques']}, policies={r['policyid_uniques']}, doublons exacts={r['lignes_exactement_dupliquees']}")
    lines += ["","CHEVAUCHEMENTS ENTRE PAIRES"]
    for r in ov: lines.append(f"- {r['fichier_A']} vs {r['fichier_B']}: eventtime commun={r['eventtime_commun']}, sessionid commun={r['sessionid_commun']}, signature flux commune={r['signature_flux_commun']}, chevauchement temporel={r['chevauchement_temporel_minutes']} min")
    if errors: lines += ["","ERREURS DE LECTURE"]+[f"- {e['fichier']}: {e['erreur']}" for e in errors]
    lines += ["","FICHIERS PRODUITS :","01_resume_fichiers.csv : périodes, cardinalités, concentrations.","02_profil_colonnes.csv : types, valeurs manquantes, exemples.","03_comparaison_schemas.csv : colonnes communes/différentes.","04_chevauchements_par_paire.csv : événements, sessions, signatures et temps communs.","05_distributions_top20.csv : distributions des champs principaux.","","Ordre conseillé : ouvrir 01, puis 03 et 04, puis examiner 05."]
    (out/"00_lisez_moi.txt").write_text("\n".join(lines),encoding="utf-8")
    print(f"\nTerminé. Résultats : {out}\nOuvrir d'abord 00_lisez_moi.txt, puis 01_resume_fichiers.csv et 04_chevauchements_par_paire.csv")
    return 0

if __name__=="__main__": raise SystemExit(main())
