#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Exploration empirique de l'unité d'observation :
Ligne brute vs Session unifiée vs Micro-fenêtre par IP
"""

from pathlib import Path
import pandas as pd
import numpy as np

PATH_TRAFFIC1 = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic1.parquet")
PATH_TRAFFIC2 = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic2.parquet")

def main():
    print("=" * 80)
    print("EXPLORATION EMPIRIQUE : QUELLE EST LA BONNE UNITÉ D'OBSERVATION ?")
    print("=" * 80)

    # 1. Chargement VDOM_WEB
    print("\n[1] Chargement des données VDOM_WEB...")
    df1 = pd.read_parquet(PATH_TRAFFIC1)
    df2 = pd.read_parquet(PATH_TRAFFIC2)
    
    t1_web = df1[df1['vd'].astype(str).str.strip() == 'VDOM_WEB'].copy()
    t2_web = df2[df2['vd'].astype(str).str.strip() == 'VDOM_WEB'].copy()
    
    # On travaille sur Traffic2 qui contient à la fois les deny, les scores et les attaques IPS
    df = t2_web.copy()
    df['eventtime_num'] = pd.to_numeric(df['eventtime'], errors='coerce')
    df = df.sort_values('eventtime_num').reset_index(drop=True)
    
    print(f"Jeu analysé : Logs_Traffic2[VDOM_WEB] ({len(df):,} lignes)")

    # --------------------------------------------------------------------------
    # TEST 1 : QUE CONTIENNENT LES SESSIONS MULTI-LIGNES ?
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("TEST 1 : ANATOMIE DES SESSIONS À LOGS MULTIPLES")
    print("=" * 80)
    
    sess_counts = df['sessionid'].value_counts()
    print("Répartition du nombre de logs par sessionid :")
    vc = sess_counts.value_counts().sort_index()
    for n_logs, n_sess in vc.items():
        print(f"  • {n_logs} log(s) par session : {n_sess:,} sessions ({n_sess*n_logs/len(df)*100:.2f}% des lignes)")
    
    # Prendre une session qui a exactement 3 logs pour voir la vie de la session
    multi_sess_id = sess_counts[sess_counts >= 3].index[0]
    sample_multi = df[df['sessionid'] == multi_sess_id][[
        'time', 'logid', 'action', 'duration', 'sentbyte', 'rcvdbyte', 'durationdelta', 'sentdelta'
    ]]
    print(f"\nExemple concret d'une session loguée 3 fois (sessionid = {multi_sess_id}) :")
    print(sample_multi.to_string())
    
    # --------------------------------------------------------------------------
    # TEST 2 : STABILITÉ DU SESSIONID (Y a-t-il des collisions ?)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("TEST 2 : INTÉGRITÉ DU SESSIONID (1 session = 1 flux physique ?)")
    print("=" * 80)
    
    # On groupe par sessionid et on compte le nombre de 5-uplets différents
    tuples_per_session = df.groupby('sessionid').agg({
        'srcip': 'nunique',
        'dstip': 'nunique',
        'srcport': 'nunique',
        'dstport': 'nunique',
        'proto': 'nunique'
    })
    
    collisions = tuples_per_session[tuples_per_session.max(axis=1) > 1]
    print(f"Nombre total de sessions uniques : {len(tuples_per_session):,}")
    print(f"Sessions ayant plusieurs IP/ports différents (collisions) : {len(collisions)}")
    if len(collisions) == 0:
        print("  -> Propriété vérifiée : 1 sessionid représente TOUJOURS un flux réseau unique et constant.")

    # --------------------------------------------------------------------------
    # TEST 3 : COMPORTEMENT PAR IP SOURCE (Densité pour fenêtrage)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("TEST 3 : DENSITÉ PAR ADRESSE IP SOURCE (Faisabilité d'une fenêtre)")
    print("=" * 80)
    
    ip_counts = df['srcip'].value_counts()
    total_ips = len(ip_counts)
    single_shot_ips = (ip_counts == 1).sum()
    two_shot_ips = (ip_counts <= 2).sum()
    
    print(f"Nombre total d'IP sources différentes : {total_ips:,}")
    print(f"  • IP n'ayant émis qu'UNE SEULE session : {single_shot_ips:,} ({single_shot_ips/total_ips*100:.2f}%)")
    print(f"  • IP ayant émis 1 ou 2 sessions        : {two_shot_ips:,} ({two_shot_ips/total_ips*100:.2f}%)")
    print(f"  • Top 5 des IP les plus actives :")
    for ip, count in ip_counts.head(5).items():
        print(f"      - {ip:18} : {count:,} sessions")

    # --------------------------------------------------------------------------
    # TEST 4 : ANATOMIE DES ALERTES NATIVES ET ATTAQUES
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("TEST 4 : STRUCTURE DES ALERTES FORTIGATE & ATTAQUES IPS")
    print("=" * 80)
    
    # 1. Les attaques réelles
    if 'attack' in df.columns and df['attack'].notna().sum() > 0:
        attacks = df[df['attack'].notna() & df['attack'].ne('')]
        print(f"Attaques IPS trouvées dans Traffic2 ({len(attacks)} lignes) :")
        print(attacks[['time', 'sessionid', 'srcip', 'dstip', 'dstport', 'action', 'attack']].to_string())
    
    # 2. Les deny
    denies = df[df['action'].astype(str).str.lower() == 'deny']
    deny_sess_counts = denies['sessionid'].value_counts()
    print(f"\nFlux bloqués (action='deny') : {len(denies):,} lignes")
    print(f"  • Répartis sur {len(deny_sess_counts):,} sessions distinctes.")
    print(f"  • Durée médiane des flux deny : {pd.to_numeric(denies['duration'], errors='coerce').median()} seconde(s)")
    print(f"  • Octets envoyés médians (sentbyte) : {pd.to_numeric(denies['sentbyte'], errors='coerce').median()} octets")

    print("\n" + "=" * 80)
    print("FIN DE L'EXPLORATION")
    print("=" * 80)

if __name__ == "__main__":
    main()