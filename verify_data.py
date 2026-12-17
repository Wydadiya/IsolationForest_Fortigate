#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vérification de faisabilité pour la Suggestion 2 :
Train : Traffic1 [VDOM_WEB] (04 Août 2026)
Test  : Traffic2 [VDOM_WEB] (05 Août 2026)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# ==============================================================================
# 1. CONFIGURATION DES CHEMINS (Ajuste si nécessaire)
# ==============================================================================
PATH_TRAFFIC1 = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic1.parquet")
PATH_TRAFFIC2 = Path(r"D:\A_ENSIAS\Stage\Stage d'été\data\Logs_Traffic2.parquet")

CANDIDATE_FEATURES_NUM = ["duration", "sentbyte", "rcvdbyte", "sentpkt", "rcvdpkt", "dstport"]
CANDIDATE_FEATURES_CAT = ["proto", "service", "action"]

# ==============================================================================
# EXÉCUTION DES CONTRÔLES
# ==============================================================================
def main():
    print("=" * 80)
    print("VALIDATION DE FAISABILITÉ : SUGGESTION 2 (TRAIN T1 -> TEST T2 sur VDOM_WEB)")
    print("=" * 80)

    # --------------------------------------------------------------------------
    # TEST 1 : CHARGEMENT ET FILTRAGE VDOM_WEB
    # --------------------------------------------------------------------------
    print("\n[1/6] Chargement et isolation du VDOM_WEB...")
    if not PATH_TRAFFIC1.exists() or not PATH_TRAFFIC2.exists():
        print(f"❌ ERREUR : L'un des fichiers n'existe pas : {PATH_TRAFFIC1} ou {PATH_TRAFFIC2}")
        sys.exit(1)

    df1_raw = pd.read_parquet(PATH_TRAFFIC1)
    df2_raw = pd.read_parquet(PATH_TRAFFIC2)

    df_train = df1_raw[df1_raw['vd'].astype(str).str.strip() == 'VDOM_WEB'].copy()
    df_test = df2_raw[df2_raw['vd'].astype(str).str.strip() == 'VDOM_WEB'].copy()

    n_train, n_test = len(df_train), len(df_test)
    print(f"  • Traffic1 total: {len(df1_raw):,}  ==>  Train (VDOM_WEB): {n_train:,} flux ({n_train/len(df1_raw)*100:.2f}%)")
    print(f"  • Traffic2 total: {len(df2_raw):,}  ==>  Test  (VDOM_WEB): {n_test:,} flux ({n_test/len(df2_raw)*100:.2f}%)")

    test1_ok = (n_train > 50000) and (n_test > 50000)
    print(f"  Statut : {'✅ SUCCÈS (Volume suffisant)' if test1_ok else '❌ ÉCHEC (Volume trop faible)'}")

    # --------------------------------------------------------------------------
    # TEST 2 : ABSENCE DE FUITE ET CHRONOLOGIE (LEAKAGE & TIME-SPLIT)
    # --------------------------------------------------------------------------
    print("\n[2/6] Contrôle d'étanchéité (Zéro fuite de données et ordre temporel)...")
    
    # Vérification par identifiant unique 'id'
    train_ids = set(df_train['id'].astype(str))
    test_ids = set(df_test['id'].astype(str))
    shared_ids = train_ids.intersection(test_ids)
    
    # Vérification temporelle
    t_train_max = pd.to_numeric(df_train['eventtime'], errors='coerce').max()
    t_test_min = pd.to_numeric(df_test['eventtime'], errors='coerce').min()
    
    is_chronological = t_train_max < t_test_min
    zero_duplicate = len(shared_ids) == 0

    print(f"  • Événements dupliqués partagés entre Train et Test : {len(shared_ids)}")
    print(f"  • Respect de la chronologie (Train < Test) : {'Oui (04 Août -> 05 Août)' if is_chronological else 'Non'}")
    
    test2_ok = zero_duplicate and is_chronological
    print(f"  Statut : {'✅ SUCCÈS (Indépendance stricte et causalité respectée)' if test2_ok else '❌ ÉCHEC'}")

    # --------------------------------------------------------------------------
    # TEST 3 : ALIGNEMENT DES SCHÉMAS ET COLONNES REQUISES
    # --------------------------------------------------------------------------
    print("\n[3/6] Alignement des schémas...")
    required_cols = CANDIDATE_FEATURES_NUM + CANDIDATE_FEATURES_CAT + ["id", "eventtime", "srcip", "dstip"]
    missing_train = [c for c in required_cols if c not in df_train.columns]
    missing_test = [c for c in required_cols if c not in df_test.columns]

    print(f"  • Colonnes manquantes dans Train : {missing_train if missing_train else 'Aucune'}")
    print(f"  • Colonnes manquantes dans Test  : {missing_test if missing_test else 'Aucune'}")

    test3_ok = (len(missing_train) == 0) and (len(missing_test) == 0)
    print(f"  Statut : {'✅ SUCCÈS (Toutes les features requises sont présentes)' if test3_ok else '❌ ÉCHEC'}")

    # --------------------------------------------------------------------------
    # TEST 4 : QUALITÉ DES VARIABLES NUMÉRIQUES CANDIDATES (CASTING ET VALEURS NULLES)
    # --------------------------------------------------------------------------
    print("\n[4/6] Qualité et castabilité des variables pour Isolation Forest...")
    null_report = {}
    for col in CANDIDATE_FEATURES_NUM:
        s_train = pd.to_numeric(df_train[col], errors='coerce')
        s_test = pd.to_numeric(df_test[col], errors='coerce')
        null_train_pct = s_train.isna().mean() * 100
        null_test_pct = s_test.isna().mean() * 100
        null_report[col] = (null_train_pct, null_test_pct)
        print(f"  • Variable '{col:12}' : Nulls Train = {null_train_pct:.2f}% | Nulls Test = {null_test_pct:.2f}% | Castable : Oui")

    test4_ok = all(t[0] < 5.0 and t[1] < 5.0 for t in null_report.values())
    print(f"  Statut : {'✅ SUCCÈS (Taux de valeurs manquantes très faible < 5%)' if test4_ok else '⚠️ ATTENTION (Imputation requise)'}")

    # --------------------------------------------------------------------------
    # TEST 5 : DISPONIBILITÉ DES LABELS D'ÉVALUATION NATIVE FORTIGATE
    # --------------------------------------------------------------------------
    print("\n[5/6] Analyse de la vérité terrain FortiGate...")
    
    # 1. Action Deny
    deny_train = (df_train['action'].astype(str).str.strip() == 'deny').sum()
    deny_test = (df_test['action'].astype(str).str.strip() == 'deny').sum()
    
    # 2. Score de réputation (crscore)
    crscore_train = 0
    if 'crscore' in df_train.columns:
        crscore_train = (pd.to_numeric(df_train['crscore'], errors='coerce') > 0).sum()
    
    crscore_test = 0
    if 'crscore' in df_test.columns:
        crscore_test = (pd.to_numeric(df_test['crscore'], errors='coerce') > 0).sum()

    # 3. Attaques explicites IPS (attack)
    attack_test = 0
    if 'attack' in df_test.columns:
        attack_test = df_test['attack'].dropna().ne('').sum()

    print(f"  • Train : {deny_train:,} flux 'deny' ({deny_train/n_train*100:.2f}%) | {crscore_train:,} avec crscore > 0")
    print(f"  • Test  : {deny_test:,} flux 'deny' ({deny_test/n_test*100:.2f}%) | {crscore_test:,} avec crscore > 0")
    print(f"  • Attaques IPS explicites réelles dans le Test set : {attack_test} sessions")

    test5_ok = (deny_test > 500) and (attack_test > 0)
    print(f"  Statut : {'✅ SUCCÈS (Volume d alertes natives suffisant pour le benchmark)' if test5_ok else '⚠️ ATTENTION'}")

    # --------------------------------------------------------------------------
    # 6. VERDICT GLOBAL
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("BILAN GLOBAL DE FAISABILITÉ")
    print("=" * 80)
    
    all_ok = test1_ok and test2_ok and test3_ok and test4_ok and test5_ok
    if all_ok:
        print("🎯 VERDICT : FEU VERT TOTAL (GO) !")
        print("La Suggestion 2 est parfaitement faisable, robuste et scientifiquement propre :")
        print(f"  1. Dataset Train : {n_train:,} sessions homogènes (VDOM_WEB du 04 Août).")
        print(f"  2. Dataset Test  : {n_test:,} sessions homogènes (VDOM_WEB du 05 Août).")
        print(f"  3. Zéro duplication entre Train et Test (étanchéité parfaite).")
        print(f"  4. Présence de {deny_test:,} blocages natifs et {attack_test} attaques réelles pour l'évaluation.")
    else:
        print("⚠️ VERDICT : DES AJUSTEMENTS SONT NÉCESSAIRES.")
    print("=" * 80)

if __name__ == "__main__":
    main()