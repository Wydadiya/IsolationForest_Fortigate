"""
Injection synthétique d'anomalies comportementales sur la VALIDATION.

Scénarios :
    1. SCAN_RECONNAISSANCE
    2. BURST_ACTIVITE
    3. VOLUME_ANORMAL
    4. UPLOAD_EXFILTRATION_LIKE

Protocole :
    - sélection de candidats stricts q75 pré-calculés
    - 3 niveaux LOW / MEDIUM / HIGH
    - mêmes sessions de base pour les 3 sévérités d'un scénario
    - X_TEST n'est jamais chargé
    - X_VAL original n'est jamais modifié
    - mappings et préprocesseur construits à partir du TRAIN uniquement
    - matrices et labels sauvegardés séparément

IMPORTANT :
    Ce benchmark injecte des anomalies dans les variables de sessions/features.
    Il ne simule pas des paquets réseau réels et ne garantit pas la cohérence
    complète d'un événement réseau avec toutes ses fenêtres temporelles.
"""

from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import pandas as pd


# ============================================================================
# CHEMINS DU PROJET
# ============================================================================

BASE_DIR = Path(r"D:\A_ENSIAS\Stage\Stage d'été\Onyva")
sys.path.insert(0, str(BASE_DIR))

from features import (
    SESSION_LOG_NUMERIC,
    CONTEXT_LOG_NUMERIC,
    CONTEXT_RATIO,
    build_frequency_maps,
    apply_feature_engineering,
    build_preprocessor,
)

DATA_DIR = BASE_DIR / "data_filtered"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
INJECTION_DIR = DATA_DIR / "injection"

TRAIN_FEATURES_FILE = PROCESSED_DIR / "train_sessions_features.parquet"
VAL_FEATURES_FILE = SPLITS_DIR / "validation_sessions.parquet"
X_VAL_FILE = SPLITS_DIR / "X_val.npy"
FEATURE_NAMES_FILE = SPLITS_DIR / "feature_names.csv"
CANDIDATES_FILE = INJECTION_DIR / "injection_candidates_strict.csv"

# Nombre de sessions injectées par scénario et par sévérité.
N_PER_SEVERITY = 1500
RANDOM_STATE = 42
SEVERITIES = ["LOW", "MEDIUM", "HIGH"]

SCENARIOS = [
    "SCAN_RECONNAISSANCE",
    "BURST_ACTIVITE",
    "VOLUME_ANORMAL",
    "UPLOAD_EXFILTRATION_LIKE",
]

SEVERITY_FACTORS = {
    "LOW": {
        "SCAN": {
            "sessions_10s": 2.0,
            "sessions_30s": 1.5,
            "unique_dstip_10s": 2.0,
            "unique_dstip_30s": 1.75,
            "unique_dstport_10s": 2.0,
            "unique_dstport_30s": 1.75,
        },
        "BURST": {"sessions_10s": 3.0, "sessions_30s": 1.25},
        "VOLUME": {
            "duration": 2.0,
            "sentbyte": 3.0,
            "rcvdbyte": 3.0,
            "sentpkt": 2.5,
            "rcvdpkt": 2.5,
        },
        "UPLOAD": {"sentbyte": 4.0, "sentpkt": 3.0, "upload_ratio": 0.20},
    },
    "MEDIUM": {
        "SCAN": {
            "sessions_10s": 5.0,
            "sessions_30s": 3.0,
            "unique_dstip_10s": 5.0,
            "unique_dstip_30s": 4.0,
            "unique_dstport_10s": 5.0,
            "unique_dstport_30s": 4.0,
        },
        "BURST": {"sessions_10s": 8.0, "sessions_30s": 1.5},
        "VOLUME": {
            "duration": 5.0,
            "sentbyte": 10.0,
            "rcvdbyte": 8.0,
            "sentpkt": 7.0,
            "rcvdpkt": 6.0,
        },
        "UPLOAD": {"sentbyte": 12.0, "sentpkt": 8.0, "upload_ratio": 0.55},
    },
    "HIGH": {
        "SCAN": {
            "sessions_10s": 12.0,
            "sessions_30s": 7.0,
            "unique_dstip_10s": 12.0,
            "unique_dstip_30s": 9.0,
            "unique_dstport_10s": 12.0,
            "unique_dstport_30s": 9.0,
        },
        "BURST": {"sessions_10s": 20.0, "sessions_30s": 2.0},
        "VOLUME": {
            "duration": 15.0,
            "sentbyte": 30.0,
            "rcvdbyte": 25.0,
            "sentpkt": 20.0,
            "rcvdpkt": 18.0,
        },
        "UPLOAD": {"sentbyte": 35.0, "sentpkt": 25.0, "upload_ratio": 0.85},
    },
}


# ============================================================================
# OUTILS
# ============================================================================

def require_files(paths):
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Fichier manquant : {path}")
        print(f"[OK] {path}")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def numeric_series(series, column):
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().any():
        raise ValueError(f"NaN/valeur non numérique dans {column}")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"Valeur non finie dans {column}")
    return values


def safe_multiplier(series, factor, column):
    values = numeric_series(series, column)
    result = values * factor
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError(f"Valeur non finie après multiplication dans {column}")
    return result


def inverse_log_columns(df):
    """
    validation_sessions.parquet doit contenir les variables log1p
    pour SESSION_LOG_NUMERIC + CONTEXT_LOG_NUMERIC.
    Les ratios ne sont pas transformés par log1p.
    """
    out = df.copy()
    for col in SESSION_LOG_NUMERIC + CONTEXT_LOG_NUMERIC:
        values = numeric_series(out[col], col)
        if (values < 0).any():
            raise ValueError(
                f"{col} contient des valeurs négatives : "
                "vérifier que cette colonne est bien en log1p."
            )
        out[col] = np.expm1(values)
    return out


def validate_semantic_features(df):
    required = (
        SESSION_LOG_NUMERIC
        + CONTEXT_LOG_NUMERIC
        + CONTEXT_RATIO
        + ["service", "dstport", "proto", "srcintf", "dstintf", "trandisp"]
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes nécessaires absentes : {missing}")

    for col in SESSION_LOG_NUMERIC + CONTEXT_LOG_NUMERIC:
        values = numeric_series(df[col], col)
        if (values < 0).any():
            raise ValueError(f"Valeurs négatives dans {col}")

    for col in CONTEXT_RATIO:
        values = numeric_series(df[col], col)
        if not values.between(0, 1, inclusive="both").all():
            raise ValueError(f"{col} doit rester dans [0,1]")

    # Cohérence des fenêtres pour des compteurs cumulés.
    pairs = [
        ("src_sessions_10s", "src_sessions_30s"),
        ("src_unique_dstip_10s", "src_unique_dstip_30s"),
        ("src_unique_dstport_10s", "src_unique_dstport_30s"),
    ]
    for short_col, long_col in pairs:
        if (df[short_col] > df[long_col] + 1e-9).any():
            raise ValueError(
                f"Incohérence temporelle : {short_col} > {long_col}"
            )


def recompute_session_recent_share(df, indices):
    """
    D'après la définition utilisée dans le script initial :
    session_recent_share = src_sessions_10s / src_sessions_30s.
    Si la définition officielle de cette feature diffère, adapter ici.
    """
    ten = df.loc[indices, "src_sessions_10s"].astype(float)
    thirty = df.loc[indices, "src_sessions_30s"].astype(float)
    ratio = np.divide(
        ten.to_numpy(),
        thirty.to_numpy(),
        out=np.zeros(len(indices), dtype=float),
        where=thirty.to_numpy() > 0,
    )
    df.loc[indices, "session_recent_share"] = np.clip(ratio, 0.0, 1.0)


# ============================================================================
# SCÉNARIOS
# ============================================================================

def inject_scan(df, indices, severity):
    out = df.copy()
    p = SEVERITY_FACTORS[severity]["SCAN"]
    mapping = {
        "src_sessions_10s": "sessions_10s",
        "src_sessions_30s": "sessions_30s",
        "src_unique_dstip_10s": "unique_dstip_10s",
        "src_unique_dstip_30s": "unique_dstip_30s",
        "src_unique_dstport_10s": "unique_dstport_10s",
        "src_unique_dstport_30s": "unique_dstport_30s",
    }
    for col, key in mapping.items():
        out.loc[indices, col] = safe_multiplier(
            out.loc[indices, col], p[key], col
        )

    # Garantir que les compteurs 30 s restent >= aux compteurs 10 s.
    for short_col, long_col in [
        ("src_sessions_10s", "src_sessions_30s"),
        ("src_unique_dstip_10s", "src_unique_dstip_30s"),
        ("src_unique_dstport_10s", "src_unique_dstport_30s"),
    ]:
        out.loc[indices, long_col] = np.maximum(
            out.loc[indices, long_col].to_numpy(dtype=float),
            out.loc[indices, short_col].to_numpy(dtype=float),
        )

    recompute_session_recent_share(out, indices)
    return out


def inject_burst(df, indices, severity):
    out = df.copy()
    p = SEVERITY_FACTORS[severity]["BURST"]

    out.loc[indices, "src_sessions_10s"] = safe_multiplier(
        out.loc[indices, "src_sessions_10s"], p["sessions_10s"],
        "src_sessions_10s"
    )
    out.loc[indices, "src_sessions_30s"] = safe_multiplier(
        out.loc[indices, "src_sessions_30s"], p["sessions_30s"],
        "src_sessions_30s"
    )

    out.loc[indices, "src_sessions_30s"] = np.maximum(
        out.loc[indices, "src_sessions_30s"].to_numpy(dtype=float),
        out.loc[indices, "src_sessions_10s"].to_numpy(dtype=float),
    )
    recompute_session_recent_share(out, indices)
    return out


def inject_volume(df, indices, severity):
    out = df.copy()
    p = SEVERITY_FACTORS[severity]["VOLUME"]
    for col in ["duration", "sentbyte", "rcvdbyte", "sentpkt", "rcvdpkt"]:
        out.loc[indices, col] = safe_multiplier(
            out.loc[indices, col], p[col], col
        )
    return out


def inject_upload(df, indices, severity):
    """
    Exfiltration-like : hausse de sentbyte/sentpkt et augmentation des
    ratios upload jusqu'à au moins la cible du niveau.

    Les ratios sont modifiés directement car features.py les valide mais
    ne les recalcule pas. Vérifier leur définition métier avant interprétation.
    """
    out = df.copy()
    p = SEVERITY_FACTORS[severity]["UPLOAD"]

    out.loc[indices, "sentbyte"] = safe_multiplier(
        out.loc[indices, "sentbyte"], p["sentbyte"], "sentbyte"
    )
    out.loc[indices, "sentpkt"] = safe_multiplier(
        out.loc[indices, "sentpkt"], p["sentpkt"], "sentpkt"
    )

    target = p["upload_ratio"]
    for col in ["upload_ratio_10s", "upload_ratio_30s"]:
        current = numeric_series(out.loc[indices, col], col).to_numpy(dtype=float)
        out.loc[indices, col] = np.maximum(current, target)

    return out


def apply_scenario(df, indices, scenario, severity):
    funcs = {
        "SCAN_RECONNAISSANCE": inject_scan,
        "BURST_ACTIVITE": inject_burst,
        "VOLUME_ANORMAL": inject_volume,
        "UPLOAD_EXFILTRATION_LIKE": inject_upload,
    }
    if scenario not in funcs:
        raise ValueError(f"Scénario inconnu : {scenario}")
    return funcs[scenario](df, indices, severity)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 78)
    print("BENCHMARK D'INJECTION SYNTHÉTIQUE — VALIDATION UNIQUEMENT")
    print("=" * 78)

    require_files([
        TRAIN_FEATURES_FILE,
        VAL_FEATURES_FILE,
        X_VAL_FILE,
        FEATURE_NAMES_FILE,
        CANDIDATES_FILE,
    ])

    # Sauvegarder l'empreinte et l'original X_val ; X_test n'est jamais ouvert.
    x_val_hash_before = file_sha256(X_VAL_FILE)
    X_val_original = np.load(X_VAL_FILE, allow_pickle=False)

    train_features = pd.read_parquet(TRAIN_FEATURES_FILE).reset_index(drop=True)
    validation_features_engineered = pd.read_parquet(
        VAL_FEATURES_FILE
    ).reset_index(drop=True)
    feature_names_df = pd.read_csv(FEATURE_NAMES_FILE)
    candidates = pd.read_csv(CANDIDATES_FILE).reset_index(drop=True)

    if len(validation_features_engineered) != len(X_val_original):
        raise ValueError(
            "Nombre de lignes différent entre validation_sessions.parquet "
            "et X_val.npy."
        )
    if len(candidates) != len(validation_features_engineered):
        raise ValueError(
            "Le fichier candidats n'est pas aligné avec la validation."
        )
    if X_val_original.ndim != 2:
        raise ValueError("X_val.npy doit être une matrice 2D.")

    expected_feature_names = feature_names_df.iloc[:, 0].astype(str).tolist()
    if X_val_original.shape[1] != len(expected_feature_names):
        raise ValueError(
            "Nombre de colonnes de X_val.npy différent de feature_names.csv."
        )

    missing_scenarios = [s for s in SCENARIOS if s not in candidates.columns]
    if missing_scenarios:
        raise ValueError(f"Colonnes de scénarios absentes : {missing_scenarios}")

    print(f"TRAIN features : {train_features.shape}")
    print(f"Validation features : {validation_features_engineered.shape}")
    print(f"X_val original : {X_val_original.shape}")
    print(f"Features finales : {len(expected_feature_names)}")
    print(f"SHA256 X_val avant : {x_val_hash_before}")

    # Les features de validation sont en log1p sur les colonnes ciblées.
    validation_semantic = inverse_log_columns(validation_features_engineered)
    validate_semantic_features(validation_semantic)

    # Mappings dérivés du TRAIN uniquement.
    service_freq, dstport_freq, unknown_service_freq = build_frequency_maps(
        train_features
    )

    # Fit du préprocesseur sur TRAIN uniquement.
    preprocessor = build_preprocessor()
    X_train_rebuilt = preprocessor.fit_transform(train_features)
    fitted_names = preprocessor.get_feature_names_out().astype(str).tolist()

    if fitted_names != expected_feature_names:
        raise ValueError(
            "L'ordre/noms des features du préprocesseur diffère de "
            "feature_names.csv."
        )
    if X_train_rebuilt.shape[1] != X_val_original.shape[1]:
        raise ValueError("Le nombre de features du préprocesseur est incohérent.")

    # Contrôle de reproduction : la transformation de la validation doit
    # reproduire X_val.npy avant toute injection.
    X_val_rebuilt = preprocessor.transform(validation_features_engineered)
    if X_val_rebuilt.shape != X_val_original.shape:
        raise ValueError(
            f"Shapes validation différentes : {X_val_rebuilt.shape} "
            f"vs {X_val_original.shape}"
        )
    if not np.allclose(
        X_val_rebuilt, X_val_original, rtol=1e-6, atol=1e-8
    ):
        max_diff = float(np.max(np.abs(X_val_rebuilt - X_val_original)))
        raise ValueError(
            "La transformation reconstruite ne reproduit pas X_val.npy. "
            f"Écart absolu maximal={max_diff}. Vérifier le préprocesseur, "
            "l'ordre des lignes et les versions des fichiers."
        )
    print("[OK] X_val reproduit par le préprocesseur TRAIN.")

    INJECTION_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)
    summary = {
        "protocol": {
            "selection": "strict_q75 pré-calculé",
            "n_per_severity": N_PER_SEVERITY,
            "random_state": RANDOM_STATE,
            "test_loaded": False,
            "x_val_modified": False,
            "same_sessions_across_severities": True,
            "preprocessor_fit": "TRAIN uniquement",
            "frequency_maps": "TRAIN uniquement",
            "score_threshold": "à appliquer ensuite avec le modèle figé",
        },
        "scenarios": {},
    }

    for scenario in SCENARIOS:
        print("\n" + "=" * 78)
        print(f"SCÉNARIO : {scenario}")
        print("=" * 78)

        candidate_mask = candidates[scenario].fillna(False).astype(bool).to_numpy()
        candidate_indices = np.flatnonzero(candidate_mask)
        n_candidates = len(candidate_indices)
        print(f"Candidats : {n_candidates:,}")

        if n_candidates < N_PER_SEVERITY:
            raise ValueError(
                f"{scenario}: {n_candidates} candidats, "
                f"{N_PER_SEVERITY} requis."
            )

        # Mêmes sessions pour LOW/MEDIUM/HIGH, afin de comparer la sévérité.
        selected_indices = candidate_indices.copy()
        rng.shuffle(selected_indices)
        selected_indices = selected_indices[:N_PER_SEVERITY]

        summary["scenarios"][scenario] = {
            "n_candidates_q75": int(n_candidates),
            "n_selected_per_severity": int(len(selected_indices)),
            "severities": {},
        }

        for severity in SEVERITIES:
            print(f"\n{severity} : {len(selected_indices):,} sessions")

            injected_raw = validation_semantic.copy()
            injected_raw = apply_scenario(
                injected_raw, selected_indices, scenario, severity
            )
            validate_semantic_features(injected_raw)

            # apply_feature_engineering attend les variables sources en échelle
            # sémantique et réapplique log1p aux variables prévues.
            injected_features = apply_feature_engineering(
                injected_raw,
                service_freq,
                dstport_freq,
                unknown_service_freq,
            )

            X_injected = preprocessor.transform(injected_features)
            X_injected = np.asarray(X_injected)

            if not np.isfinite(X_injected).all():
                raise ValueError(
                    f"NaN/Inf dans X injecté : {scenario}/{severity}"
                )
            if X_injected.shape != X_val_original.shape:
                raise ValueError(
                    f"Shape injectée incorrecte : {X_injected.shape}"
                )

            labels = np.zeros(len(validation_semantic), dtype=np.int8)
            labels[selected_indices] = 1

            # Vérifier qu'au moins une feature modèle change pour les lignes injectées.
            row_diff = np.any(
                np.abs(X_injected - X_val_original) > 1e-10,
                axis=1,
            )
            changed_injected = int(np.sum(row_diff[selected_indices]))
            unchanged_injected = int(len(selected_indices) - changed_injected)

            stem = f"{scenario.lower()}_{severity.lower()}"
            matrix_filename = f"X_val_{stem}.npy"
            labels_filename = f"y_val_{stem}.npy"
            metadata_filename = f"metadata_{stem}.parquet"

            np.save(INJECTION_DIR / matrix_filename, X_injected)
            np.save(INJECTION_DIR / labels_filename, labels)

            metadata = pd.DataFrame({
                "row_index": np.arange(len(validation_semantic)),
                "scenario": scenario,
                "severity": severity,
                "injected": labels,
                "candidate_q75": candidate_mask.astype(np.int8),
                "selected_for_injection": np.isin(
                    np.arange(len(validation_semantic)), selected_indices
                ).astype(np.int8),
                "feature_changed_vs_original": row_diff.astype(np.int8),
            })
            metadata.to_parquet(INJECTION_DIR / metadata_filename, index=False)

            summary["scenarios"][scenario]["severities"][severity] = {
                "n_candidates_q75": int(n_candidates),
                "n_injected": int(labels.sum()),
                "n_injected_rows_with_changed_model_features": changed_injected,
                "n_injected_rows_without_changed_model_features": unchanged_injected,
                "matrix_shape": list(X_injected.shape),
                "matrix_file": matrix_filename,
                "label_file": labels_filename,
                "metadata_file": metadata_filename,
            }

            print(f"  Injectées : {int(labels.sum()):,}")
            print(f"  Lignes injectées avec changement de features : {changed_injected:,}")
            print(f"  Lignes injectées sans changement de features : {unchanged_injected:,}")
            print(f"  Matrice : {X_injected.shape}")

    summary_path = INJECTION_DIR / "injection_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    # Vérifier que le fichier source X_val n'a pas été modifié.
    x_val_hash_after = file_sha256(X_VAL_FILE)
    X_val_check = np.load(X_VAL_FILE, allow_pickle=False)
    if x_val_hash_before != x_val_hash_after:
        raise RuntimeError("X_val.npy a changé pendant l'exécution.")
    if not np.array_equal(X_val_check, X_val_original):
        raise RuntimeError("X_val.npy ne correspond plus à son contenu initial.")

    print("\n" + "=" * 78)
    print("INJECTION TERMINÉE")
    print("=" * 78)
    print("[OK] X_TEST n'a jamais été chargé.")
    print("[OK] X_val.npy inchangé.")
    print("[OK] Préprocesseur ajusté uniquement sur TRAIN.")
    print("[OK] Mappings de fréquence issus uniquement du TRAIN.")
    print(f"Résumé : {summary_path}")
    print(
        "\nÀ interpréter : les labels 1 désignent des lignes modifiées "
        "synthétiquement, pas des attaques réelles confirmées."
    )


if __name__ == "__main__":
    main()
