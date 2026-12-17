
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import IsolationForest

# ============================================================
# 1. CONFIGURATION — IDENTIQUE AU TEST TRAFFIC2
# ============================================================

BASE_DIR = Path(r"D:\A_ENSIAS\Stage\Stage d'été\Onyva")
DATA_DIR = BASE_DIR / "data_filtered"
SPLITS_DIR = DATA_DIR / "splits"
INJECTION_DIR = DATA_DIR / "injection"

OUTPUT_DIR = DATA_DIR / "injection_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

X_TRAIN_PATH = SPLITS_DIR / "X_train.npy"
X_VAL_PATH = SPLITS_DIR / "X_val.npy"

THRESHOLD = 0.133472

SCENARIOS = [
    "SCAN_RECONNAISSANCE",
    "BURST_ACTIVITE",
    "VOLUME_ANORMAL",
    "UPLOAD_EXFILTRATION_LIKE",
]

SEVERITIES = ["LOW", "MEDIUM", "HIGH"]

# ============================================================
# 2. CHARGEMENT ET CONTRÔLES
# ============================================================

def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


section("1 — CHARGEMENT DES MATRICES")

X_train = np.load(X_TRAIN_PATH)
X_val = np.load(X_VAL_PATH)

print("Version scikit-learn :", sklearn.__version__)
print("X_train :", X_train.shape)
print("X_val   :", X_val.shape)
print("Seuil   :", THRESHOLD)

if X_train.ndim != 2 or X_val.ndim != 2:
    raise ValueError("Les matrices doivent être bidimensionnelles.")

if X_train.shape[1] != X_val.shape[1]:
    raise ValueError("X_train et X_val n'ont pas les mêmes features.")

if not np.isfinite(X_train).all():
    raise ValueError("X_train contient NaN ou Inf.")

if not np.isfinite(X_val).all():
    raise ValueError("X_val contient NaN ou Inf.")

# ============================================================
# 3. MODÈLE FINAL — MÊME CONFIGURATION QUE TRAFFIC2
# ============================================================

section("2 — ENTRAÎNEMENT DU MODÈLE FIGÉ")

model = IsolationForest(
    n_estimators=200,
    max_samples=1024,
    max_features=1.0,
    contamination="auto",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train)

print("Modèle entraîné uniquement sur X_train.")
print("Aucun entraînement sur les injections.")
print("Aucun recalibrage du seuil.")

# ============================================================
# 4. ÉVALUATION DES 12 EXPÉRIENCES
# ============================================================

section("3 — ÉVALUATION DES 12 INJECTIONS")

summary_rows = []
detail_rows = []

for scenario in SCENARIOS:
    for severity in SEVERITIES:

        experiment = f"{scenario}_{severity}"

        x_path = INJECTION_DIR / f"X_val_{experiment}.npy"
        y_path = INJECTION_DIR / f"y_val_{experiment}.npy"

        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Fichiers manquants pour {experiment} :\n"
                f"{x_path}\n{y_path}"
            )

        X_injected = np.load(x_path)
        y = np.load(y_path).reshape(-1)

        if X_injected.shape != X_val.shape:
            raise ValueError(
                f"{experiment} : dimensions inattendues "
                f"{X_injected.shape}, attendu {X_val.shape}"
            )

        if len(y) != len(X_val):
            raise ValueError(
                f"{experiment} : nombre de labels incorrect."
            )

        if not np.isin(y, [0, 1]).all():
            raise ValueError(
                f"{experiment} : les labels doivent être 0 ou 1."
            )

        if not np.isfinite(X_injected).all():
            raise ValueError(
                f"{experiment} contient NaN ou Inf."
            )

        # 1 = session désignée comme injectée
        # 0 = session non injectée
        injected_mask = (y == 1)
        clean_mask = (y == 0)

        # Vérifier les changements réellement visibles
        # dans les 37 features données au modèle.
        changed_mask = ~np.isclose(
            X_injected,
            X_val,
            rtol=1e-7,
            atol=1e-9,
        ).all(axis=1)

        injected_changed = injected_mask & changed_mask
        injected_unchanged = injected_mask & ~changed_mask

        # Score d'anomalie : plus grand = plus atypique
        scores = -model.decision_function(X_injected)

        if not np.isfinite(scores).all():
            raise ValueError(
                f"Scores non finis pour {experiment}."
            )

        detected = scores >= THRESHOLD

        n_total = len(y)
        n_injected = int(injected_mask.sum())
        n_clean = int(clean_mask.sum())
        n_changed = int(changed_mask.sum())
        n_injected_changed = int(injected_changed.sum())
        n_injected_unchanged = int(injected_unchanged.sum())

        detected_injected = int(
            (detected & injected_mask).sum()
        )

        detected_clean = int(
            (detected & clean_mask).sum()
        )

        detected_changed = int(
            (detected & injected_changed).sum()
        )

        detected_unchanged = int(
            (detected & injected_unchanged).sum()
        )

        # Taux de détection de toutes les sessions labellisées injectées
        detection_rate = (
            detected_injected / n_injected
            if n_injected else np.nan
        )

        # Taux de détection des sessions dont les features ont changé
        changed_detection_rate = (
            detected_changed / n_injected_changed
            if n_injected_changed else np.nan
        )

        # Part des sessions non injectées qui dépassent le seuil
        non_injected_alert_rate = (
            detected_clean / n_clean
            if n_clean else np.nan
        )

        summary_rows.append({
            "scenario": scenario,
            "severity": severity,
            "n_total": n_total,
            "n_injected_labelled": n_injected,
            "n_non_injected": n_clean,
            "n_rows_changed_in_feature_space": n_changed,
            "n_injected_changed": n_injected_changed,
            "n_injected_unchanged": n_injected_unchanged,
            "n_detected_injected": detected_injected,
            "n_detected_injected_changed": detected_changed,
            "n_detected_injected_unchanged": detected_unchanged,
            "n_detected_non_injected": detected_clean,
            "detection_rate_injected_pct": (
                detection_rate * 100
                if np.isfinite(detection_rate) else np.nan
            ),
            "detection_rate_changed_pct": (
                changed_detection_rate * 100
                if np.isfinite(changed_detection_rate) else np.nan
            ),
            "alert_rate_non_injected_pct": (
                non_injected_alert_rate * 100
                if np.isfinite(non_injected_alert_rate) else np.nan
            ),
            "mean_score_injected": (
                float(scores[injected_mask].mean())
                if n_injected else None
            ),
            "median_score_injected": (
                float(np.median(scores[injected_mask]))
                if n_injected else None
            ),
            "threshold": THRESHOLD,
        })

        # Sauvegarder les scores de chaque session pour audit.
        details = pd.DataFrame({
            "row_index": np.arange(n_total),
            "scenario": scenario,
            "severity": severity,
            "synthetic_injected_label": y.astype(int),
            "features_changed": changed_mask.astype(int),
            "anomaly_score": scores,
            "threshold": THRESHOLD,
            "detected": detected.astype(int),
        })

        details.to_csv(
            OUTPUT_DIR / f"scores_{experiment}.csv",
            index=False,
        )

        detail_rows.append({
            "experiment": experiment,
            "scores_file": f"scores_{experiment}.csv",
        })

        print(
            f"{experiment:28s} | "
            f"injectées détectées = "
            f"{detection_rate:.2%} | "
            f"injectées modifiées détectées = "
            f"{changed_detection_rate:.2%} | "
            f"alertes non injectées = "
            f"{non_injected_alert_rate:.2%} | "
            f"features modifiées = {n_injected_changed}"
        )

# ============================================================
# 5. TABLEAU COMPARATIF ET SAUVEGARDE
# ============================================================

section("4 — RÉSULTATS COMPARATIFS")

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "injection_evaluation_summary.csv",
    index=False,
)

print(
    summary_df[
        [
            "scenario",
            "severity",
            "n_injected_labelled",
            "n_injected_changed",
            "detection_rate_injected_pct",
            "detection_rate_changed_pct",
            "alert_rate_non_injected_pct",
        ]
    ].to_string(index=False)
)

# Tableau de progression LOW / MEDIUM / HIGH
progression = summary_df.pivot(
    index="scenario",
    columns="severity",
    values="detection_rate_injected_pct",
).reindex(columns=SEVERITIES)

progression.to_csv(
    OUTPUT_DIR / "injection_severity_progression.csv"
)

# Résumé JSON reproductible
json_summary = {
    "dataset": "Validation with synthetic injections",
    "threshold": THRESHOLD,
    "score_convention": "-model.decision_function(X)",
    "model": {
        "algorithm": "IsolationForest",
        "n_estimators": 200,
        "max_samples": 1024,
        "max_features": 1.0,
        "contamination": "auto",
        "random_state": 42,
    },
    "sklearn_version": sklearn.__version__,
    "n_experiments": len(summary_df),
    "experiments": summary_rows,
    "interpretation": {
        "synthetic_injection_is_real_attack": False,
        "non_injected_alert_rate_is_certified_fpr": False,
        "threshold_recalibrated": False,
        "note": (
            "Les labels indiquent les sessions modifiées "
            "artificiellement. Les taux mesurent la réponse "
            "du modèle aux transformations synthétiques choisies, "
            "pas la détection d'attaques réelles."
        ),
    },
}

with open(
    OUTPUT_DIR / "injection_evaluation_summary.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        json_summary,
        f,
        indent=4,
        ensure_ascii=False,
    )

print("\nProgression LOW / MEDIUM / HIGH :")
print(progression.to_string())

print("\nÉVALUATION TERMINÉE.")
print("Résultats :", OUTPUT_DIR)
print(" - injection_evaluation_summary.csv")
print(" - injection_severity_progression.csv")
print(" - injection_evaluation_summary.json")
print(" - scores_<SCENARIO>_<SEVERITY>.csv")
