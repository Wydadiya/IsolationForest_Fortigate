#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit en lecture seule du pipeline FortiGate / Isolation Forest.
À lancer depuis la racine du projet Onyva.
Ne réentraîne pas le modèle, ne change pas le seuil et ne modifie pas les données.
"""
from pathlib import Path
from datetime import datetime, timezone
import json, re
import numpy as np
import pandas as pd

ROOT = Path('.')
SPLITS = ROOT / 'data_filtered' / 'splits'
OUT = ROOT / 'data_filtered' / 'audit'
MATRIX_FILES = {'train': SPLITS/'X_train.npy', 'validation': SPLITS/'X_val.npy', 'test': SPLITS/'X_test.npy'}
SESSION_FILES = {'train': SPLITS/'train_sessions.parquet', 'validation': SPLITS/'validation_sessions.parquet', 'test': SPLITS/'test_sessions.parquet'}
FEATURE_FILE = SPLITS/'feature_names.csv'
EXPECTED_FEATURES = 37
RESERVED = {'action', 'policyid', 'crscore', 'crlevel', 'utmaction'}
RESERVED_PREFIXES = ('threats',)
SUSPICIOUS = {'attack','incident','isanomaly','anomaly','label','target','y','sessionid','devid','vd','srcip','dstip','srcport','dstport','eventtime','sessionstarttime'}

def norm(x): return re.sub(r'[^a-z0-9]+', '', str(x).strip().lower())

def datetime_series(s):
    if pd.api.types.is_numeric_dtype(s):
        x = s.dropna()
        if len(x):
            med = float(x.abs().median())
            if med > 1e15: return pd.to_datetime(s, unit='ns', utc=True, errors='coerce')
            if med > 1e12: return pd.to_datetime(s, unit='ms', utc=True, errors='coerce')
            if med > 1e9: return pd.to_datetime(s, unit='s', utc=True, errors='coerce')
    return pd.to_datetime(s, utc=True, errors='coerce')

def main():
    required = list(MATRIX_FILES.values()) + list(SESSION_FILES.values()) + [FEATURE_FILE]
    missing = [str(p.resolve()) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError('Fichiers requis introuvables. Lance ce script depuis la racine du projet :\n- ' + '\n- '.join(missing))

    fn_df = pd.read_csv(FEATURE_FILE)
    if fn_df.empty: raise ValueError('feature_names.csv est vide.')
    possible = {'feature','featurename','name','column','columnname','variable','variablename'}
    col = next((c for c in fn_df.columns if norm(c) in possible), fn_df.columns[0])
    names = [str(v).strip() for v in fn_df[col].tolist() if str(v).strip() and str(v).lower() != 'nan']
    name_norm = [norm(n) for n in names]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    reserved = [n for n in names if norm(n) in {norm(x) for x in RESERVED} or any(norm(n).startswith(norm(p)) for p in RESERVED_PREFIXES)]
    suspicious = [n for n in names if norm(n) in SUSPICIOUS]

    report = {'audit_timestamp_utc': datetime.now(timezone.utc).isoformat(), 'project_root': str(ROOT.resolve()),
              'feature_file': str(FEATURE_FILE.resolve()), 'feature_column_used': str(col), 'feature_count': len(names),
              'expected_feature_count': EXPECTED_FEATURES, 'feature_names': names, 'duplicate_feature_names': duplicates,
              'reserved_feature_names_found': reserved, 'suspicious_feature_names_to_review': suspicious,
              'matrices': {}, 'sessions': {}, 'temporal_checks': {}, 'warnings': []}
    print('='*76 + '\nAUDIT FINAL DU PIPELINE — FORTIGATE / ISOLATION FOREST\n' + '='*76)
    print(f'Racine : {ROOT.resolve()}\nFeatures ({len(names)}/{EXPECTED_FEATURES}) :')
    for i,n in enumerate(names,1): print(f'  {i:02d}. {n}')
    print(f'Doublons : {duplicates or "aucun"}\nChamps réservés : {reserved or "aucun"}\nNoms à examiner : {suspicious or "aucun"}')
    if len(names) != EXPECTED_FEATURES: report['warnings'].append(f'Nombre de features inattendu : {len(names)} au lieu de {EXPECTED_FEATURES}.')
    if duplicates: report['warnings'].append('feature_names.csv contient des noms dupliqués.')
    if reserved: report['warnings'].append('FUITE POTENTIELLE : un ou plusieurs champs réservés apparaissent dans les features.')
    if suspicious: report['warnings'].append('Des identifiants, dates ou labels potentiels sont présents dans les features : vérification manuelle nécessaire.')

    Xs = {}
    print('\nMATRICES')
    for split,p in MATRIX_FILES.items():
        X = np.load(p, allow_pickle=False); Xs[split] = X
        info = {'path': str(p.resolve()), 'shape': list(X.shape), 'dtype': str(X.dtype),
                'nan_count': int(np.isnan(X).sum()), 'inf_count': int(np.isinf(X).sum()),
                'all_finite': bool(np.isfinite(X).all()), 'feature_count_matches_manifest': bool(X.ndim == 2 and X.shape[1] == len(names))}
        report['matrices'][split] = info
        print(f'  {split:<10} shape={X.shape}, dtype={X.dtype}, NaN={info["nan_count"]}, Inf={info["inf_count"]}')
        if X.ndim != 2: report['warnings'].append(f'{split}: matrice non 2D.')
        if not info['all_finite']: report['warnings'].append(f'{split}: NaN/Inf présent.')
        if not info['feature_count_matches_manifest']: report['warnings'].append(f'{split}: nombre de colonnes différent de feature_names.csv.')

    dfs = {}
    print('\nSESSIONS ET ALIGNEMENT')
    for split,p in SESSION_FILES.items():
        df = pd.read_parquet(p); dfs[split] = df
        key = next((c for c in ('session_key','session_uid','session_id_key','sessionid') if c in df.columns), None)
        time_col = next((c for c in ('session_start_time','eventtime','timestamp','date_time') if c in df.columns), None)
        info = {'path': str(p.resolve()), 'rows': int(len(df)), 'matrix_rows': int(Xs[split].shape[0]),
                'row_count_matches_matrix': bool(len(df) == Xs[split].shape[0]), 'session_key_column': key,
                'duplicate_key_rows': int(df[key].duplicated().sum()) if key else None,
                'datetime_column': time_col, 'datetime_parse_failures': None, 'datetime_min_utc': None,
                'datetime_max_utc': None, 'datetime_monotonic_increasing': None}
        if time_col:
            dt = datetime_series(df[time_col]); valid = dt.dropna()
            info['datetime_parse_failures'] = int(dt.isna().sum())
            if len(valid):
                info['datetime_min_utc'] = valid.min().isoformat(); info['datetime_max_utc'] = valid.max().isoformat()
                info['datetime_monotonic_increasing'] = bool(dt.is_monotonic_increasing)
        report['sessions'][split] = info
        print(f'  {split:<10} sessions={len(df):,}, matrice={len(Xs[split]):,}, alignés={info["row_count_matches_matrix"]}, doublons clé={info["duplicate_key_rows"]}')
        if not info['row_count_matches_matrix']: report['warnings'].append(f'{split}: nombre de lignes sessions/matrice différent.')
        if info['duplicate_key_rows'] not in (None,0): report['warnings'].append(f'{split}: doublons sur {key}; si c’est sessionid seul, vérifier la portée de la clé.')
        if info['datetime_parse_failures'] not in (None,0): report['warnings'].append(f'{split}: dates non convertibles.')
        if info['datetime_monotonic_increasing'] is False: report['warnings'].append(f'{split}: sessions non triées chronologiquement.')

    tr, va, te = (report['sessions'][k] for k in ('train','validation','test'))
    print('\nFRONTIÈRES TEMPORELLES')
    if all(x['datetime_min_utc'] and x['datetime_max_utc'] for x in (tr,va,te)):
        tr_end, va_start, va_end, te_start = map(pd.Timestamp, (tr['datetime_max_utc'],va['datetime_min_utc'],va['datetime_max_utc'],te['datetime_min_utc']))
        report['temporal_checks'] = {'train_end_utc':tr_end.isoformat(),'validation_start_utc':va_start.isoformat(),
            'validation_end_utc':va_end.isoformat(),'test_start_utc':te_start.isoformat(),
            'train_before_validation':bool(tr_end < va_start),'validation_before_test':bool(va_end < te_start),
            'strict_temporal_order_ok':bool(tr_end < va_start and va_end < te_start)}
        print(f'  Fin train       : {tr_end}\n  Début validation: {va_start}\n  Fin validation  : {va_end}\n  Début test      : {te_start}\n  Ordre strict OK : {report["temporal_checks"]["strict_temporal_order_ok"]}')
        if not report['temporal_checks']['strict_temporal_order_ok']: report['warnings'].append('Les périodes ne respectent pas l’ordre temporel strict.')
    else:
        report['warnings'].append('Contrôle temporel incomplet : date exploitable manquante.')
        print('  Contrôle incomplet : date exploitable manquante.')

    report['status'] = 'PASS_WITH_WARNINGS' if report['warnings'] else 'PASS'
    OUT.mkdir(parents=True, exist_ok=True)
    json_path = OUT/'pipeline_audit_summary.json'; txt_path = OUT/'pipeline_audit_summary.txt'
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['AUDIT FINAL DU PIPELINE — FORTIGATE / ISOLATION FOREST', f'Statut : {report["status"]}',
             f'Features : {len(names)} (attendu {EXPECTED_FEATURES})', f'Champs réservés : {reserved or "aucun"}',
             f'Noms suspects : {suspicious or "aucun"}', '', 'Avertissements :']
    lines += [f'- {w}' for w in report['warnings']] if report['warnings'] else ['- Aucun avertissement automatique.']
    lines += ['', 'Limite : des matrices .npy ne conservent pas les noms de colonnes. Le nombre de colonnes est vérifié, mais l’ordre exact des 37 features doit être confirmé dans le code qui les construit.']
    txt_path.write_text('\n'.join(lines), encoding='utf-8')
    print('\nBILAN :', report['status'])
    for w in report['warnings']: print('  AVERTISSEMENT:',w)
    print('\nRapports générés :'); print(' ',json_path.resolve()); print(' ',txt_path.resolve())
    print('\nCe script est un audit statique ; il ne prouve pas à lui seul l’absence totale de fuite.')

if __name__ == '__main__': main()
