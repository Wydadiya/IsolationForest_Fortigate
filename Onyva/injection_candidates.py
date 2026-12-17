
"""
========================================================================
SELECTION STRICTE DES CANDIDATS POUR LE BENCHMARK D'INJECTION
========================================================================

PROTOCOLE :
- Validation uniquement
- X_test NON chargé
- X_val NON modifié
- validation_sessions = référence des lignes
- une seule ligne de candidats par session de validation
- sélection feature-par-feature
- seuils q50 / q75 / q90
- q75 utilisé ensuite par injection.py
- aucune injection dans ce script

SORTIE PRINCIPALE :
    data_filtered/injection/injection_candidates_strict.csv

FORMAT :
    14 222 lignes exactement
    1 ligne = 1 session de validation

Colonnes :
    row_index
    SCAN_RECONNAISSANCE
    BURST_ACTIVITE
    VOLUME_ANORMAL
    UPLOAD_EXFILTRATION_LIKE
========================================================================
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ======================================================================
# 0. CHEMINS
# ======================================================================

BASE_DIR = Path(r"D:\A_ENSIAS\Stage\Stage d'été\Onyva")

SPLITS_DIR = BASE_DIR / "data_filtered" / "splits"
INJECTION_DIR = BASE_DIR / "data_filtered" / "injection"

X_VAL_PATH = SPLITS_DIR / "X_val.npy"
VALIDATION_PATH = SPLITS_DIR / "validation_sessions.parquet"
FEATURE_NAMES_PATH = SPLITS_DIR / "feature_names.csv"

CANDIDATES_PATH = INJECTION_DIR / "injection_candidates_strict.csv"
SUMMARY_PATH = INJECTION_DIR / "injection_candidate_summary_strict.json"
OVERLAP_PATH = INJECTION_DIR / "injection_candidate_overlap_q75.csv"
QUANTILES_PATH = INJECTION_DIR / "injection_candidate_quantiles_strict.csv"


# ======================================================================
# 1. CONFIGURATION
# ======================================================================

SCENARIOS = {
    "SCAN_RECONNAISSANCE": [
        "src_sessions_10s",
        "src_sessions_30s",
        "src_unique_dstip_10s",
        "src_unique_dstip_30s",
        "src_unique_dstport_10s",
        "src_unique_dstport_30s",
    ],

    "BURST_ACTIVITE": [
        "src_sessions_10s",
        "src_sessions_30s",
        "session_recent_share",
    ],

    "VOLUME_ANORMAL": [
        "duration",
        "sentbyte",
        "rcvdbyte",
        "sentpkt",
        "rcvdpkt",
    ],

    "UPLOAD_EXFILTRATION_LIKE": [
        "sentbyte",
        "rcvdbyte",
        "upload_ratio_10s",
        "upload_ratio_30s",
    ],
}


# ======================================================================
# 2. CREATION DU DOSSIER
# ======================================================================

INJECTION_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 78)
print("SELECTION STRICTE DES CANDIDATS POUR INJECTION")
print("=" * 78)

print(
    """
PROTOCOLE :
- X_train : NON chargé
- X_test  : NON chargé
- X_val   : lecture uniquement
- validation_sessions : lecture uniquement
- aucune injection
- aucune donnée originale modifiée
- une ligne par session
- sélection feature-par-feature
- seuils : q50 / q75 / q90
"""
)


# ======================================================================
# 3. VERIFICATION DES FICHIERS
# ======================================================================

required_files = [
    X_VAL_PATH,
    VALIDATION_PATH,
    FEATURE_NAMES_PATH,
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(f"[ERREUR] Fichier introuvable : {path}")

print("[OK] X_val.npy")
print("[OK] validation_sessions.parquet")
print("[OK] feature_names.csv")


# ======================================================================
# 4. CHARGEMENT
# ======================================================================

print("\n" + "=" * 78)
print("CHARGEMENT DES DONNEES")
print("=" * 78)

X_val = np.load(X_VAL_PATH)

validation = pd.read_parquet(VALIDATION_PATH)

feature_names = pd.read_csv(FEATURE_NAMES_PATH)

if "feature" in feature_names.columns:
    feature_names = feature_names["feature"].tolist()
else:
    feature_names = feature_names.iloc[:, 0].tolist()


print(f"X_val        : {X_val.shape}")
print(f"Validation   : {validation.shape}")
print(f"Features     : {len(feature_names)}")


# ======================================================================
# 5. CONTROLE D'ALIGNEMENT FONDAMENTAL
# ======================================================================

print("\n" + "=" * 78)
print("CONTROLES D'ALIGNEMENT")
print("=" * 78)

if len(X_val) != len(validation):
    raise ValueError(
        f"X_val et validation_sessions ne sont pas alignés : "
        f"X_val={len(X_val)}, validation={len(validation)}"
    )

N = len(validation)

print(f"[OK] Nombre de sessions validation : {N}")


# ======================================================================
# 6. VERIFICATION DES FEATURES
# ======================================================================

required_columns = sorted(
    set(
        column
        for columns in SCENARIOS.values()
        for column in columns
    )
)

missing_columns = [
    column
    for column in required_columns
    if column not in validation.columns
]

if missing_columns:
    raise ValueError(
        "Features nécessaires absentes de validation_sessions :\n"
        + "\n".join(f" - {x}" for x in missing_columns)
    )

print("[OK] Toutes les features nécessaires sont présentes.")


# ======================================================================
# 7. NUMERISATION SECURISEE
# ======================================================================

data = validation.copy()

for column in required_columns:
    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

    if data[column].isna().any():
        print(
            f"[WARNING] {column} contient "
            f"{data[column].isna().sum()} valeurs NaN."
        )

        data[column] = data[column].fillna(0.0)


# ======================================================================
# 8. CALCUL DES QUANTILES
# ======================================================================

print("\n" + "=" * 78)
print("CALCUL DES QUANTILES")
print("=" * 78)

quantile_records = []

all_quantile_features = sorted(
    set(required_columns)
)

quantiles = {}

for column in all_quantile_features:

    q50 = float(data[column].quantile(0.50))
    q75 = float(data[column].quantile(0.75))
    q90 = float(data[column].quantile(0.90))
    q95 = float(data[column].quantile(0.95))

    quantiles[column] = {
        "q50": q50,
        "q75": q75,
        "q90": q90,
        "q95": q95,
    }

    quantile_records.append(
        {
            "feature": column,
            "q50": q50,
            "q75": q75,
            "q90": q90,
            "q95": q95,
        }
    )

quantiles_df = pd.DataFrame(quantile_records)

quantiles_df.to_csv(
    QUANTILES_PATH,
    index=False
)

print(f"[OK] Quantiles sauvegardés : {QUANTILES_PATH}")


# ======================================================================
# 9. FONCTION : REGLE STRICTE
# ======================================================================

def strict_quantile_mask(
    df,
    features,
    quantile_name,
):
    """
    Une session est candidate uniquement si TOUTES les
    features du scénario respectent leur propre seuil.

    Exemple q75 :

        feature_1 <= q75(feature_1)
        ET
        feature_2 <= q75(feature_2)
        ET
        ...

    Important :
    on ne calcule PAS une moyenne de percentiles.
    """

    mask = np.ones(len(df), dtype=bool)

    for feature in features:

        threshold = quantiles[feature][quantile_name]

        mask &= (
            df[feature].to_numpy()
            <= threshold
        )

    return mask


# ======================================================================
# 10. CREATION DES MASQUES
# ======================================================================

candidate_masks = {}

print("\n" + "=" * 78)
print("ANALYSE STRICTE DES CANDIDATS")
print("=" * 78)


# ----------------------------------------------------------------------
# SCAN
# ----------------------------------------------------------------------

print("\n" + "-" * 78)
print("SCAN_RECONNAISSANCE")
print("-" * 78)

scan_masks = {}

for q in ["q50", "q75", "q90"]:

    mask = strict_quantile_mask(
        data,
        SCENARIOS["SCAN_RECONNAISSANCE"],
        q,
    )

    scan_masks[q] = mask

    print(
        f"Toutes les features <= {q} : "
        f"{mask.sum():,} "
        f"({mask.mean() * 100:.2f}%)"
    )

candidate_masks["SCAN_RECONNAISSANCE"] = scan_masks


# ----------------------------------------------------------------------
# BURST
# ----------------------------------------------------------------------

print("\n" + "-" * 78)
print("BURST_ACTIVITE")
print("-" * 78)

base_burst = (
    (data["src_sessions_30s"] > 0)
    &
    (data["src_sessions_10s"] > 0)
    &
    (data["session_recent_share"] < 0.95)
)

print(
    f"Historique 30s disponible : "
    f"{(data['src_sessions_30s'] > 0).sum():,} "
    f"({(data['src_sessions_30s'] > 0).mean() * 100:.2f}%)"
)

print(
    f"Activité 10s disponible : "
    f"{(data['src_sessions_10s'] > 0).sum():,} "
    f"({(data['src_sessions_10s'] > 0).mean() * 100:.2f}%)"
)

print(
    f"recent_share < 0.95 : "
    f"{(data['session_recent_share'] < 0.95).sum():,} "
    f"({(data['session_recent_share'] < 0.95).mean() * 100:.2f}%)"
)

print(
    f"Candidats de base : "
    f"{base_burst.sum():,} "
    f"({base_burst.mean() * 100:.2f}%)"
)

burst_masks = {}

for q in ["q50", "q75", "q90"]:

    strict = strict_quantile_mask(
        data,
        SCENARIOS["BURST_ACTIVITE"],
        q,
    )

    mask = base_burst & strict

    burst_masks[q] = mask

    print(
        f"Base + toutes les features <= {q} : "
        f"{mask.sum():,} "
        f"({mask.mean() * 100:.2f}%)"
    )

candidate_masks["BURST_ACTIVITE"] = burst_masks


# ----------------------------------------------------------------------
# VOLUME
# ----------------------------------------------------------------------

print("\n" + "-" * 78)
print("VOLUME_ANORMAL")
print("-" * 78)

base_volume = (
    (data["duration"] > 0)
    &
    (data["sentbyte"] > 0)
    &
    (data["rcvdbyte"] > 0)
    &
    (data["sentpkt"] > 0)
    &
    (data["rcvdpkt"] > 0)
)

print(
    f"Toutes les mesures > 0 : "
    f"{base_volume.sum():,} "
    f"({base_volume.mean() * 100:.2f}%)"
)

volume_masks = {}

for q in ["q50", "q75", "q90"]:

    strict = strict_quantile_mask(
        data,
        SCENARIOS["VOLUME_ANORMAL"],
        q,
    )

    mask = base_volume & strict

    volume_masks[q] = mask

    print(
        f"Base + toutes les features <= {q} : "
        f"{mask.sum():,} "
        f"({mask.mean() * 100:.2f}%)"
    )

candidate_masks["VOLUME_ANORMAL"] = volume_masks


# ----------------------------------------------------------------------
# UPLOAD / EXFILTRATION
# ----------------------------------------------------------------------

print("\n" + "-" * 78)
print("UPLOAD_EXFILTRATION_LIKE")
print("-" * 78)

base_upload = (
    (data["sentbyte"] > 0)
    &
    (data["rcvdbyte"] > 0)
    &
    (data["upload_ratio_10s"] < 0.90)
    &
    (data["upload_ratio_30s"] < 0.90)
)

print(
    f"Trafic dans les deux directions : "
    f"{(
        (data['sentbyte'] > 0)
        &
        (data['rcvdbyte'] > 0)
    ).sum():,} "
    f"({(
        (
            (data['sentbyte'] > 0)
            &
            (data['rcvdbyte'] > 0)
        ).mean() * 100
    ):.2f}%)"
)

print(
    f"Ratio initial < 0.90 : "
    f"{(
        (data['upload_ratio_10s'] < 0.90)
        &
        (data['upload_ratio_30s'] < 0.90)
    ).sum():,}"
)

print(
    f"Candidats de base : "
    f"{base_upload.sum():,} "
    f"({base_upload.mean() * 100:.2f}%)"
)

upload_masks = {}

for q in ["q50", "q75", "q90"]:

    strict = strict_quantile_mask(
        data,
        SCENARIOS["UPLOAD_EXFILTRATION_LIKE"],
        q,
    )

    mask = base_upload & strict

    upload_masks[q] = mask

    print(
        f"Base + toutes les features <= {q} : "
        f"{mask.sum():,} "
        f"({mask.mean() * 100:.2f}%)"
    )

candidate_masks["UPLOAD_EXFILTRATION_LIKE"] = upload_masks


# ======================================================================
# 11. FICHIER PRINCIPAL : UNE LIGNE PAR SESSION
# ======================================================================

print("\n" + "=" * 78)
print("CREATION DU FICHIER PRINCIPAL")
print("=" * 78)

candidates = pd.DataFrame(
    {
        "row_index": np.arange(N, dtype=np.int64),

        "SCAN_RECONNAISSANCE": candidate_masks[
            "SCAN_RECONNAISSANCE"
        ]["q75"],

        "BURST_ACTIVITE": candidate_masks[
            "BURST_ACTIVITE"
        ]["q75"],

        "VOLUME_ANORMAL": candidate_masks[
            "VOLUME_ANORMAL"
        ]["q75"],

        "UPLOAD_EXFILTRATION_LIKE": candidate_masks[
            "UPLOAD_EXFILTRATION_LIKE"
        ]["q75"],
    }
)


# ======================================================================
# 12. CONTROLES FINAUX
# ======================================================================

if len(candidates) != N:
    raise RuntimeError(
        f"ERREUR INTERNE : candidates={len(candidates)}, "
        f"validation={N}"
    )

if candidates["row_index"].duplicated().any():
    raise RuntimeError(
        "ERREUR : row_index contient des doublons."
    )

expected_indices = np.arange(N)

if not np.array_equal(
    candidates["row_index"].to_numpy(),
    expected_indices,
):
    raise RuntimeError(
        "ERREUR : row_index n'est pas exactement "
        "0..N-1."
    )


# ======================================================================
# 13. SAUVEGARDE
# ======================================================================

candidates.to_csv(
    CANDIDATES_PATH,
    index=False
)

print(f"[OK] Candidats sauvegardés :")
print(f"     {CANDIDATES_PATH}")

print(f"\nNombre de lignes : {len(candidates):,}")

print("\nNombre de candidats q75 :")

for scenario in SCENARIOS:

    count = int(
        candidates[scenario].sum()
    )

    percentage = (
        count / N * 100
    )

    print(
        f"  {scenario:<30} "
        f"{count:>6,} "
        f"({percentage:>6.2f}%)"
    )


# ======================================================================
# 14. MATRICE DE CHEVAUCHEMENT q75
# ======================================================================

scenario_names = list(SCENARIOS.keys())

overlap = pd.DataFrame(
    index=scenario_names,
    columns=scenario_names,
    dtype=int,
)

for s1 in scenario_names:
    for s2 in scenario_names:

        overlap.loc[s1, s2] = int(
            (
                candidates[s1]
                &
                candidates[s2]
            ).sum()
        )

overlap.to_csv(
    OVERLAP_PATH
)

print("\n" + "=" * 78)
print("CHEVAUCHEMENT DES CANDIDATS STRICTS q75")
print("=" * 78)

print(overlap)

# Nombre de scénarios par session
scenario_count = (
    candidates[scenario_names]
    .sum(axis=1)
)

distribution = (
    scenario_count
    .value_counts()
    .sort_index()
)

print(
    "\nNombre de scénarios auxquels chaque session "
    "est éligible :"
)

for number, count in distribution.items():

    print(
        f"  {int(number)} scénario(s) : "
        f"{int(count):,} sessions "
        f"({count / N * 100:.2f}%)"
    )


# ======================================================================
# 15. CAPACITE q50 / q75 / q90
# ======================================================================

print("\n" + "=" * 78)
print("CAPACITE POUR LES 3 NIVEAUX")
print("=" * 78)

for scenario in scenario_names:

    print(f"\n[{scenario}]")

    for q in ["q50", "q75", "q90"]:

        count = int(
            candidate_masks[scenario][q].sum()
        )

        print(
            f"  candidats <= {q} : "
            f"{count:,}"
        )


# ======================================================================
# 16. JSON RECAPITULATIF
# ======================================================================

summary = {
    "n_validation": int(N),

    "protocol": {
        "x_train_loaded": False,
        "x_test_loaded": False,
        "x_val_modified": False,
        "injection_performed": False,
        "candidate_rule": "strict feature-wise quantile",
        "primary_threshold": "q75",
        "one_row_per_validation_session": True,
    },

    "files": {
        "x_val": str(X_VAL_PATH),
        "validation_sessions": str(VALIDATION_PATH),
        "feature_names": str(FEATURE_NAMES_PATH),
        "candidates": str(CANDIDATES_PATH),
        "quantiles": str(QUANTILES_PATH),
        "overlap": str(OVERLAP_PATH),
    },

    "candidate_counts": {},

    "scenario_count_distribution": {
        str(int(k)): int(v)
        for k, v in distribution.items()
    },
}

for scenario in scenario_names:

    summary["candidate_counts"][scenario] = {
        "q50": int(
            candidate_masks[scenario]["q50"].sum()
        ),
        "q75": int(
            candidate_masks[scenario]["q75"].sum()
        ),
        "q90": int(
            candidate_masks[scenario]["q90"].sum()
        ),
    }

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ======================================================================
# 17. VERIFICATION FINALE DU FICHIER
# ======================================================================

check = pd.read_csv(CANDIDATES_PATH)

print("\n" + "=" * 78)
print("VERIFICATION FINALE")
print("=" * 78)

print(
    f"validation_sessions : {N:,} lignes"
)

print(
    f"injection_candidates : {len(check):,} lignes"
)

if len(check) != N:
    raise RuntimeError(
        "ECHEC FINAL : le fichier candidats "
        "n'a pas exactement une ligne par session."
    )

print(
    "[OK] Une ligne de candidats par session."
)

print(
    "[OK] row_index aligné avec validation_sessions."
)

print(
    "[OK] X_val non modifié."
)

print(
    "[OK] X_test non chargé."
)

print(
    "[OK] Aucune injection effectuée."
)

print("\n" + "=" * 78)
print("ANALYSE TERMINEE AVEC SUCCES")
print("=" * 78)
