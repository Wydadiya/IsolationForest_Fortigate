# ============================================================
# FINAL TEST — TRAFFIC2
# ============================================================
# Objectif :
#   Évaluer le modèle final Isolation Forest sur Traffic2,
#   qui reste totalement indépendant de la calibration.
#
# Modèle final figé :
#   n_estimators = 200
#   max_samples  = 1024
#   max_features = 1.0
#   contamination = "auto"
#   random_state = 42
#
# Seuil final figé :
#   threshold = 0.133472
#   = quantile 99% des scores de la Validation propre
#   = objectif FPR théorique de 1% sur la Validation
#
# IMPORTANT :
#   - X_test / Traffic2 n'est PAS utilisé pour recalibrer le seuil.
#   - Aucun choix de modèle n'est effectué ici.
#   - Les anomalies détectées ne sont PAS appelées "attaques".
#   - Les champs FortiGate sont utilisés uniquement pour analyse
#     descriptive après détection.
# ============================================================

from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


# ============================================================
# 0. CONFIGURATION
# ============================================================

BASE_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
)


# ============================================================
# FICHIERS D'ENTRÉE — CHEMINS CORRIGÉS
# ============================================================

BASE_DIR = Path(
    r"D:\A_ENSIAS\Stage\Stage d'été\Onyva"
)

DATA_DIR = BASE_DIR / "data_filtered"

# Matrices finales utilisées pour l'entraînement et le test
X_TRAIN_PATH = DATA_DIR / "splits" / "X_train.npy"
X_TEST_PATH = DATA_DIR / "splits" / "X_test.npy"

# Features de Traffic2, après préparation
TEST_FEATURES_PATH = (
    DATA_DIR / "processed" / "test_sessions_features.parquet"
)

# Noms des 37 features finales
FEATURE_NAMES_PATH = (
    DATA_DIR / "splits" / "feature_names.csv"
)

# Dossier des résultats finaux
OUTPUT_DIR = DATA_DIR / "final_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Sorties
# -----------------------------

OUTPUT_DIR = (
    BASE_DIR
    / "data_filtered"
    / "final_test"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# -----------------------------
# Modèle final figé
# -----------------------------

N_ESTIMATORS = 200
MAX_SAMPLES = 1024
MAX_FEATURES = 1.0
CONTAMINATION = "auto"
RANDOM_STATE = 42

# -----------------------------
# Seuil final figé
# -----------------------------
# Q99 de la Validation propre

FINAL_THRESHOLD = 0.133472


# ============================================================
# 1. FONCTIONS UTILITAIRES
# ============================================================

def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def safe_numeric(series):
    """
    Conversion robuste en numérique.
    Les valeurs non convertibles deviennent NaN.
    """
    return pd.to_numeric(
        series,
        errors="coerce"
    )


def describe_numeric(values, name):
    """
    Affiche quelques statistiques descriptives.
    """
    values = np.asarray(values, dtype=float)

    print(f"\n{name}")
    print(f"  min   = {np.min(values):.6f}")
    print(f"  q50   = {np.quantile(values, 0.50):.6f}")
    print(f"  q90   = {np.quantile(values, 0.90):.6f}")
    print(f"  q95   = {np.quantile(values, 0.95):.6f}")
    print(f"  q99   = {np.quantile(values, 0.99):.6f}")
    print(f"  max   = {np.max(values):.6f}")
    print(f"  mean  = {np.mean(values):.6f}")
    print(f"  std   = {np.std(values):.6f}")


# ============================================================
# 2. CHARGEMENT DES DONNÉES
# ============================================================

print_section("SECTION 1 — CHARGEMENT ET COHÉRENCE DES DONNÉES")

X_train = np.load(
    X_TRAIN_PATH
)

X_test = np.load(
    X_TEST_PATH
)

test_features = pd.read_parquet(
    TEST_FEATURES_PATH
)

feature_names = pd.read_csv(
    FEATURE_NAMES_PATH
)

# ------------------------------------------------------------
# Feature names
# ------------------------------------------------------------

if "feature" in feature_names.columns:
    feature_names = feature_names["feature"].tolist()

elif len(feature_names.columns) == 1:
    feature_names = feature_names.iloc[:, 0].tolist()

else:
    raise ValueError(
        "Impossible d'identifier la colonne contenant les noms de features."
    )

print(f"X_train : {X_train.shape}")
print(f"X_test  : {X_test.shape}")
print(
    f"Traffic2 features : {test_features.shape}"
)
print(
    f"Nombre de feature names : {len(feature_names)}"
)

# ------------------------------------------------------------
# Vérifications
# ------------------------------------------------------------

if X_train.shape[1] != len(feature_names):
    raise ValueError(
        "Nombre de features incohérent entre X_train et feature_names."
    )

if X_test.shape[1] != len(feature_names):
    raise ValueError(
        "Nombre de features incohérent entre X_test et feature_names."
    )

if len(X_test) != len(test_features):
    raise ValueError(
        "X_test et test_features n'ont pas le même nombre de lignes."
    )

if not np.isfinite(X_train).all():
    raise ValueError(
        "X_train contient NaN ou Inf."
    )

if not np.isfinite(X_test).all():
    raise ValueError(
        "X_test contient NaN ou Inf."
    )

print("\n✓ Dimensions cohérentes.")
print("✓ Aucun NaN/Inf dans X_train.")
print("✓ Aucun NaN/Inf dans X_test.")


# ============================================================
# 3. VÉRIFICATION TRAFFIC2
# ============================================================

print_section("SECTION 2 — VÉRIFICATION DE TRAFFIC2")

print(
    f"Nombre de sessions Traffic2 : {len(test_features):,}"
)

if "vd" in test_features.columns:
    print("\nVDOM :")
    print(
        test_features["vd"]
        .value_counts(dropna=False)
    )

elif "vdom" in test_features.columns:
    print("\nVDOM :")
    print(
        test_features["vdom"]
        .value_counts(dropna=False)
    )

else:
    print(
        "\nColonne VDOM non trouvée dans test_features."
    )

# ------------------------------------------------------------
# Vérification VDOM WEB
# ------------------------------------------------------------

vdom_column = None

for candidate in [
    "vd",
    "vdom",
    "vdomain",
]:
    if candidate in test_features.columns:
        vdom_column = candidate
        break

if vdom_column is not None:

    unique_vdom = (
        test_features[vdom_column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    print(
        f"\nVDOM détectés : {unique_vdom}"
    )

    if unique_vdom == ["VDOM_WEB"] or set(unique_vdom) == {"VDOM_WEB"}:
        print(
            "✓ Traffic2 correspond bien au VDOM_WEB."
        )
    else:
        print(
            "⚠ Attention : Traffic2 contient plusieurs VDOM."
        )


# ============================================================
# 4. ENTRAÎNEMENT DU MODÈLE FINAL
# ============================================================

print_section("SECTION 3 — MODÈLE FINAL")

print("Configuration finale :")
print(f"  n_estimators  = {N_ESTIMATORS}")
print(f"  max_samples   = {MAX_SAMPLES}")
print(f"  max_features  = {MAX_FEATURES}")
print(f"  contamination  = {CONTAMINATION}")
print(f"  random_state  = {RANDOM_STATE}")

print("\nEntraînement uniquement sur X_train...")

model = IsolationForest(
    n_estimators=N_ESTIMATORS,
    max_samples=MAX_SAMPLES,
    max_features=MAX_FEATURES,
    contamination=CONTAMINATION,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

model.fit(X_train)

print("✓ Modèle entraîné.")
print("✓ Traffic2 n'a pas été utilisé pour l'entraînement.")


# ============================================================
# 5. CALCUL DES SCORES
# ============================================================

print_section("SECTION 4 — CALCUL DES SCORES ANOMALIE")

# decision_function :
#   score élevé = plutôt normal
#   score faible = plutôt anomalie
#
# On inverse donc le signe pour obtenir :
#   score élevé = plus anomalie

scores_test = -model.decision_function(
    X_test
)

if not np.isfinite(scores_test).all():
    raise ValueError(
        "Les scores Traffic2 contiennent NaN ou Inf."
    )

print(
    f"Nombre de scores calculés : {len(scores_test):,}"
)

print("✓ Scores calculés.")


# ============================================================
# 6. DISTRIBUTION DES SCORES TRAFFIC2
# ============================================================

print_section("SECTION 5 — DISTRIBUTION DES SCORES TRAFFIC2")

describe_numeric(
    scores_test,
    "Scores Traffic2"
)


# ============================================================
# 7. APPLICATION DU SEUIL FINAL FIGÉ
# ============================================================

print_section("SECTION 6 — APPLICATION DU SEUIL FINAL")

print(
    f"Seuil final figé : {FINAL_THRESHOLD:.6f}"
)

print(
    "Origine : Q99 de la Validation propre"
)

print(
    "Objectif de calibration : FPR ≈ 1% sur Validation"
)

# ------------------------------------------------------------
# Détection
# ------------------------------------------------------------

is_anomaly = (
    scores_test >= FINAL_THRESHOLD
)

is_normal = ~is_anomaly

n_total = len(scores_test)
n_anomaly = int(is_anomaly.sum())
n_normal = int(is_normal.sum())

anomaly_rate = (
    n_anomaly / n_total
)

normal_rate = (
    n_normal / n_total
)

print("\nRésultat Traffic2 :")

print(
    f"  Sessions normales   : {n_normal:,}"
)

print(
    f"  Sessions détectées  : {n_anomaly:,}"
)

print(
    f"  Taux détecté        : {anomaly_rate:.6%}"
)

print(
    f"  Taux normal         : {normal_rate:.6%}"
)

print(
    "\n⚠ Interprétation :"
)

print(
    "Le taux détecté ne représente pas un taux d'attaque "
    "et ne permet pas de calculer un taux de faux positifs "
    "sur Traffic2 en l'absence de vérité terrain complète."
)


# ============================================================
# 8. DISTRIBUTION PAR INTERVALLES DE SCORE
# ============================================================

print_section("SECTION 7 — DISTRIBUTION PAR INTERVALLES DE SCORE")

# ------------------------------------------------------------
# Construction des bins
# ------------------------------------------------------------

score_min = float(
    np.min(scores_test)
)

score_max = float(
    np.max(scores_test)
)

# Bins centrés autour de seuils interprétables
bins = np.array([
    -np.inf,
    -0.10,
    -0.05,
    0.00,
    0.05,
    0.10,
    0.133472,
    0.15,
    0.20,
    np.inf,
])

labels = [
    "< -0.10",
    "-0.10 à -0.05",
    "-0.05 à 0.00",
    "0.00 à 0.05",
    "0.05 à 0.10",
    "0.10 à 0.133472",
    "0.133472 à 0.15",
    "0.15 à 0.20",
    ">= 0.20",
]

score_bins = pd.cut(
    scores_test,
    bins=bins,
    labels=labels,
    right=False,
)

# ------------------------------------------------------------
# CORRECTION IMPORTANTE
# ------------------------------------------------------------
# pd.cut() retourne une Categorical.
# Certaines versions de pandas ne supportent pas :
#
# score_bins.value_counts(sort=False)
#
# On transforme donc explicitement en Series.

bin_counts = (
    pd.Series(score_bins)
    .value_counts(
        sort=False
    )
)

bin_percentages = (
    bin_counts / n_total * 100
)

score_distribution = pd.DataFrame({
    "score_range": labels,
    "count": bin_counts.values,
    "percentage": bin_percentages.values,
})

print(
    score_distribution.to_string(
        index=False
    )
)

score_distribution.to_csv(
    OUTPUT_DIR
    / "traffic2_score_distribution.csv",
    index=False
)


# ============================================================
# 9. TABLE PRINCIPALE DES RÉSULTATS
# ============================================================

print_section("SECTION 8 — TABLE DES SCORES TRAFFIC2")

results = test_features.copy()

results["anomaly_score"] = scores_test

results["anomaly"] = (
    is_anomaly.astype(int)
)

results["anomaly_label"] = np.where(
    is_anomaly,
    "anomaly_detected",
    "normal"
)

# Rang : score le plus élevé = anomalie la plus atypique
results["anomaly_rank"] = (
    results["anomaly_score"]
    .rank(
        method="first",
        ascending=False
    )
    .astype(int)
)

results = results.sort_values(
    "anomaly_rank"
)

print(
    f"✓ Table enrichie : {results.shape}"
)


# ============================================================
# SECTION 9 BIS — EVALUATION DES EVENEMENTS IPS DANS TRAFFIC2
# ============================================================
# Objectif :
#   Vérifier si les sessions marquées IPS dans Traffic2
#   sont signalées par Isolation Forest.
#
# Important :
#   - Aucun réentraînement.
#   - Aucun changement du seuil.
#   - Les champs IPS servent uniquement à l'évaluation.
#   - Une signature IPS ne prouve pas une attaque réussie.
# ============================================================

print_section("SECTION 9 BIS — EVALUATION IPS")

IPS_OUTPUT_DIR = OUTPUT_DIR / "ips_evaluation"
IPS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Colonnes possibles selon le format de l'export
attack_col = "attack" if "attack" in results.columns else None
threats_col = "threats" if "threats" in results.columns else None
incident_col = "incident" if "incident" in results.columns else None

def nonempty_text(series):
    """True si le champ contient une information exploitable."""
    s = series.fillna("").astype(str).str.strip()

    return (
        s.ne("")
        & ~s.str.lower().isin(
            ["nan", "none", "null", "<na>", "{}", "[]"]
        )
    )

# 1. Signature ou nom de menace présent
signature_mask = pd.Series(False, index=results.index)

for col in [attack_col, threats_col]:
    if col is not None:
        signature_mask |= nonempty_text(results[col])

# 2. Champ incident mentionnant explicitement IPS
incident_ips_mask = pd.Series(False, index=results.index)

if incident_col is not None:
    incident_ips_mask = (
        results[incident_col]
        .fillna("")
        .astype(str)
        .str.contains(r"\bips\b", case=False, regex=True)
    )

# 3. Deux catégories distinctes :
#    A. incident mentionnant IPS
#    B. signature/menace présente
#    Leur union sert à construire une liste de candidats,
#    pas une vérité terrain parfaite.

ips_candidate_mask = incident_ips_mask | signature_mask

print(f"Sessions Traffic2 : {len(results):,}")
print(f"Seuil IF figé : {FINAL_THRESHOLD:.6f}")
print(f"Sessions avec incident IPS : {incident_ips_mask.sum():,}")
print(f"Sessions avec signature/menace : {signature_mask.sum():,}")
print(f"Sessions candidates IPS (union) : {ips_candidate_mask.sum():,}")

# 4. Vérifier si ces sessions dépassent le seuil
ips_candidates = results.loc[ips_candidate_mask].copy()

if len(ips_candidates) > 0:

    ips_candidates["incident_mentions_ips"] = (
        incident_ips_mask.loc[ips_candidates.index].astype(int)
    )

    ips_candidates["signature_present"] = (
        signature_mask.loc[ips_candidates.index].astype(int)
    )

    ips_candidates["if_detected"] = (
        ips_candidates["anomaly_score"] >= FINAL_THRESHOLD
    )

    ips_candidates["if_result"] = np.where(
        ips_candidates["if_detected"],
        "signalee_par_IF",
        "non_signalee_par_IF"
    )

    n_candidates = len(ips_candidates)
    n_detected = int(ips_candidates["if_detected"].sum())
    n_not_detected = n_candidates - n_detected

    print("\nRésultat sur les sessions candidates IPS :")
    print(f"  Total candidates       : {n_candidates:,}")
    print(f"  Signalées par IF       : {n_detected:,}")
    print(f"  Non signalées par IF   : {n_not_detected:,}")
    print(f"  Part signalée          : {n_detected / n_candidates:.2%}")

    # Résultat séparé pour les lignes dont incident mentionne IPS
    strict_ips = ips_candidates[
        ips_candidates["incident_mentions_ips"] == 1
    ]

    if len(strict_ips) > 0:
        print("\nSessions avec incident mentionnant explicitement IPS :")
        print(f"  Total                 : {len(strict_ips):,}")
        print(f"  Signalées par IF      : {int(strict_ips['if_detected'].sum()):,}")
        print(f"  Non signalées par IF  : {int((~strict_ips['if_detected']).sum()):,}")
        print(
            f"  Part signalée         : "
            f"{strict_ips['if_detected'].mean():.2%}"
        )

    # Colonnes utiles pour l'analyse manuelle
    useful_cols = [
        "eventtime", "sessionid", "srcip", "dstip",
        "srcport", "dstport", "service", "proto",
        "anomaly_score", "anomaly", "anomaly_label",
        "incident", "attack", "threats",
        "utmaction", "action", "policyid"
    ]

    useful_cols = [
        c for c in useful_cols if c in ips_candidates.columns
    ]

    ips_candidates[useful_cols + [
        "incident_mentions_ips",
        "signature_present",
        "if_detected",
        "if_result"
    ]].to_csv(
        IPS_OUTPUT_DIR / "traffic2_ips_candidates.csv",
        index=False
    )

    # Cas à examiner en priorité :
    # signature/IPS présente mais score sous le seuil
    not_detected = ips_candidates[
        ~ips_candidates["if_detected"]
    ]

    not_detected[useful_cols].to_csv(
        IPS_OUTPUT_DIR / "traffic2_ips_not_detected.csv",
        index=False
    )

    # Résumé reproductible
    ips_summary = {
        "dataset": "Traffic2",
        "threshold": FINAL_THRESHOLD,
        "n_sessions_total": int(len(results)),
        "n_incident_ips": int(incident_ips_mask.sum()),
        "n_signature_present": int(signature_mask.sum()),
        "n_ips_candidates_union": int(n_candidates),
        "n_candidates_signaled_by_if": int(n_detected),
        "n_candidates_not_signaled_by_if": int(n_not_detected),
        "candidate_detection_share": float(n_detected / n_candidates),
        "note": (
            "Part signalée parmi les sessions candidates IPS, "
            "pas un rappel d'attaque certifié. Les champs de "
            "signature/incident sont des indicateurs de référence."
        )
    }

    with open(
        IPS_OUTPUT_DIR / "traffic2_ips_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(ips_summary, f, indent=4, ensure_ascii=False)

    print("\nFichiers générés :")
    print(IPS_OUTPUT_DIR / "traffic2_ips_candidates.csv")
    print(IPS_OUTPUT_DIR / "traffic2_ips_not_detected.csv")
    print(IPS_OUTPUT_DIR / "traffic2_ips_summary.json")

else:
    print(
        "\nAucune session candidate trouvée. "
        "Vérifie si les colonnes attack, threats et incident "
        "sont présentes dans test_sessions_features.parquet."
    )

# ============================================================
# 10. TOP 50 ANOMALIES
# ============================================================

print_section("SECTION 9 — TOP 50 ANOMALIES")

top50 = (
    results
    .sort_values(
        "anomaly_score",
        ascending=False
    )
    .head(50)
    .copy()
)

display_columns = [
    "anomaly_rank",
    "anomaly_score",
]

# Colonnes utiles si présentes
candidate_columns = [
    "sessionid",
    "srcip",
    "dstip",
    "srcport",
    "dstport",
    "service",
    "proto",
    "action",
    "policyid",
    "trandisp",
    "duration",
    "sentbyte",
    "rcvdbyte",
    "sentpkt",
    "rcvdpkt",
    "eventtime",
    "vd",
    "vdom",
]

for col in candidate_columns:
    if col in top50.columns:
        display_columns.append(col)

display_columns = list(
    dict.fromkeys(display_columns)
)

print(
    top50[display_columns]
    .to_string(index=False)
)

top50.to_csv(
    OUTPUT_DIR
    / "traffic2_top50_anomalies.csv",
    index=False
)


# ============================================================
# 11. COMPARAISON DESCRIPTIVE FORTIGATE
# ============================================================

print_section(
    "SECTION 10 — COMPARAISON DESCRIPTIVE FORTIGATE"
)

# IMPORTANT :
# Ces champs ne servent PAS au modèle.
# Ils sont utilisés uniquement après détection,
# pour caractériser les sessions détectées.

descriptive_columns = [
    "action",
    "trandisp",
    "service",
    "proto",
    "srcintf",
    "dstintf",
    "policyid",
    "crscore",
    "crlevel",
    "crseverity",
    "threats",
    "utmaction",
]

available_descriptive = [
    col
    for col in descriptive_columns
    if col in results.columns
]

if not available_descriptive:

    print(
        "Aucune colonne FortiGate descriptive disponible."
    )

else:

    for col in available_descriptive:

        print(
            f"\n--- {col} ---"
        )

        # Distribution globale
        global_dist = (
            results[col]
            .fillna("<NA>")
            .astype(str)
            .value_counts(
                dropna=False
            )
        )

        # Distribution parmi les anomalies
        anomaly_dist = (
            results.loc[
                results["anomaly"] == 1,
                col
            ]
            .fillna("<NA>")
            .astype(str)
            .value_counts(
                dropna=False
            )
        )

        comparison = pd.DataFrame({
            "all_sessions": global_dist,
            "detected_anomalies": anomaly_dist,
        }).fillna(0)

        comparison["anomaly_share"] = (
            comparison["detected_anomalies"]
            / comparison["all_sessions"]
        )

        comparison = comparison.sort_values(
            "detected_anomalies",
            ascending=False
        )

        print(
            comparison.head(15)
            .to_string()
        )

        safe_name = (
            col
            .replace("/", "_")
            .replace("\\", "_")
            .replace(" ", "_")
        )

        comparison.to_csv(
            OUTPUT_DIR
            / f"traffic2_comparison_{safe_name}.csv"
        )


# ============================================================
# 12. TAUX D'ANOMALIE PAR SERVICE
# ============================================================

print_section(
    "SECTION 11 — TAUX D'ANOMALIE PAR SERVICE"
)

if "service" in results.columns:

    service_analysis = (
        results
        .groupby(
            results["service"]
            .fillna("<NA>")
            .astype(str)
        )
        .agg(
            sessions=(
                "anomaly",
                "size"
            ),
            anomalies=(
                "anomaly",
                "sum"
            ),
        )
    )

    service_analysis["anomaly_rate"] = (
        service_analysis["anomalies"]
        / service_analysis["sessions"]
    )

    service_analysis = (
        service_analysis
        .sort_values(
            [
                "anomalies",
                "anomaly_rate"
            ],
            ascending=False
        )
    )

    print(
        service_analysis.head(30)
        .to_string()
    )

    service_analysis.to_csv(
        OUTPUT_DIR
        / "traffic2_anomaly_by_service.csv"
    )

else:

    print(
        "Colonne 'service' absente."
    )


# ============================================================
# 13. ANALYSE PAR SOURCE IP
# ============================================================

print_section(
    "SECTION 12 — ANALYSE PAR SOURCE IP"
)

if "srcip" in results.columns:

    srcip_analysis = (
        results
        .groupby(
            results["srcip"]
            .fillna("<NA>")
            .astype(str)
        )
        .agg(
            sessions=(
                "anomaly",
                "size"
            ),
            anomalies=(
                "anomaly",
                "sum"
            ),
            max_anomaly_score=(
                "anomaly_score",
                "max"
            ),
        )
    )

    srcip_analysis["anomaly_rate"] = (
        srcip_analysis["anomalies"]
        / srcip_analysis["sessions"]
    )

    srcip_analysis = (
        srcip_analysis
        .sort_values(
            [
                "anomalies",
                "max_anomaly_score"
            ],
            ascending=False
        )
    )

    print(
        "\nTop sources par nombre de sessions détectées :"
    )

    print(
        srcip_analysis.head(30)
        .to_string()
    )

    srcip_analysis.to_csv(
        OUTPUT_DIR
        / "traffic2_anomaly_by_srcip.csv"
    )

else:

    print(
        "Colonne 'srcip' absente."
    )


# ============================================================
# 14. ANALYSE DES SESSIONS DÉTECTÉES
# ============================================================

print_section(
    "SECTION 13 — RÉSUMÉ DES SESSIONS DÉTECTÉES"
)

detected = (
    results[
        results["anomaly"] == 1
    ]
    .copy()
)

print(
    f"Nombre de sessions détectées : "
    f"{len(detected):,}"
)

print(
    f"Score minimal parmi les détectées : "
    f"{detected['anomaly_score'].min():.6f}"
)

print(
    f"Score médian parmi les détectées : "
    f"{detected['anomaly_score'].median():.6f}"
)

print(
    f"Score maximal parmi les détectées : "
    f"{detected['anomaly_score'].max():.6f}"
)

# ------------------------------------------------------------
# Quelques quantiles
# ------------------------------------------------------------

if len(detected) > 0:

    print("\nDistribution des scores détectés :")

    print(
        detected["anomaly_score"]
        .quantile(
            [
                0.00,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
                1.00,
            ]
        )
        .to_string()
    )


# ============================================================
# 15. COMPARAISON DISTRIBUTION VALIDATION / TRAFFIC2
# ============================================================

print_section(
    "SECTION 14 — COMPARAISON VALIDATION / TRAFFIC2"
)

# Valeurs issues de la calibration précédente.
#
# Validation propre :
# q50 = -0.079901
# q90 =  0.010214
# q95 =  0.065023
# q99 =  0.133472

validation_quantiles = {
    "q50": -0.079901,
    "q90": 0.010214,
    "q95": 0.065023,
    "q99": 0.133472,
}

traffic2_quantiles = {
    "q50": np.quantile(
        scores_test,
        0.50
    ),
    "q90": np.quantile(
        scores_test,
        0.90
    ),
    "q95": np.quantile(
        scores_test,
        0.95
    ),
    "q99": np.quantile(
        scores_test,
        0.99
    ),
}

comparison_rows = []

for q in validation_quantiles:

    validation_value = (
        validation_quantiles[q]
    )

    traffic2_value = (
        traffic2_quantiles[q]
    )

    comparison_rows.append({
        "quantile": q,
        "validation": validation_value,
        "traffic2": traffic2_value,
        "difference": (
            traffic2_value
            - validation_value
        ),
    })

distribution_comparison = pd.DataFrame(
    comparison_rows
)

print(
    distribution_comparison
    .to_string(index=False)
)

distribution_comparison.to_csv(
    OUTPUT_DIR
    / "validation_vs_traffic2_scores.csv",
    index=False
)


# ============================================================
# 16. CONTRÔLES FINAUX
# ============================================================

print_section(
    "SECTION 15 — CONTRÔLES FINAUX"
)

# ------------------------------------------------------------
# Contrôle 1 : nombre de lignes
# ------------------------------------------------------------

if len(results) != len(X_test):

    raise AssertionError(
        "Le nombre de résultats ne correspond pas à X_test."
    )

print(
    "✓ Nombre de résultats cohérent."
)

# ------------------------------------------------------------
# Contrôle 2 : seuil
# ------------------------------------------------------------

if FINAL_THRESHOLD != 0.133472:

    raise AssertionError(
        "Le seuil final a été modifié."
    )

print(
    "✓ Seuil final conservé : 0.133472"
)

# ------------------------------------------------------------
# Contrôle 3 : aucun recalibrage
# ------------------------------------------------------------

print(
    "✓ Aucun recalibrage du seuil sur Traffic2."
)

# ------------------------------------------------------------
# Contrôle 4 : modèle
# ------------------------------------------------------------

print(
    "✓ Modèle final : IF_200_1024_1.0"
)

# ------------------------------------------------------------
# Contrôle 5 : X_test non utilisé pour modifier le modèle
# ------------------------------------------------------------

print(
    "✓ Traffic2 utilisé uniquement pour le test final."
)


# ============================================================
# 17. SAUVEGARDE DE LA TABLE COMPLÈTE
# ============================================================

print_section(
    "SECTION 16 — SAUVEGARDE DES RÉSULTATS"
)

# ------------------------------------------------------------
# Toutes les sessions
# ------------------------------------------------------------

full_results_path = (
    OUTPUT_DIR
    / "traffic2_final_results.parquet"
)

results.to_parquet(
    full_results_path,
    index=False
)

print(
    f"✓ Résultats complets :\n"
    f"  {full_results_path}"
)

# ------------------------------------------------------------
# CSV complet
# ------------------------------------------------------------

full_results_csv = (
    OUTPUT_DIR
    / "traffic2_final_results.csv"
)

results.to_csv(
    full_results_csv,
    index=False
)

print(
    f"✓ CSV complet :\n"
    f"  {full_results_csv}"
)


# ============================================================
# 18. RÉSUMÉ JSON
# ============================================================

summary = {
    "dataset": "Traffic2",
    "n_sessions": int(n_total),
    "n_normal": int(n_normal),
    "n_anomaly_detected": int(n_anomaly),
    "anomaly_rate": float(anomaly_rate),

    "model": {
        "algorithm": "IsolationForest",
        "n_estimators": N_ESTIMATORS,
        "max_samples": MAX_SAMPLES,
        "max_features": MAX_FEATURES,
        "contamination": CONTAMINATION,
        "random_state": RANDOM_STATE,
    },

    "threshold": {
        "value": FINAL_THRESHOLD,
        "origin": "Q99 clean validation",
        "target_fpr": 0.01,
        "recalibrated_on_traffic2": False,
    },

    "score_distribution": {
        "min": float(np.min(scores_test)),
        "q50": float(np.quantile(scores_test, 0.50)),
        "q90": float(np.quantile(scores_test, 0.90)),
        "q95": float(np.quantile(scores_test, 0.95)),
        "q99": float(np.quantile(scores_test, 0.99)),
        "max": float(np.max(scores_test)),
        "mean": float(np.mean(scores_test)),
        "std": float(np.std(scores_test)),
    },

    "validation_vs_traffic2": (
        distribution_comparison
        .to_dict(orient="records")
    ),

    "interpretation": {
        "anomaly_rate_is_attack_rate": False,
        "ground_truth_available": False,
        "purpose": (
            "Final temporal generalization test "
            "on later Traffic2 data."
        ),
    },
}

summary_path = (
    OUTPUT_DIR
    / "traffic2_final_summary.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

print(
    f"✓ Résumé JSON :\n"
    f"  {summary_path}"
)


# ============================================================
# 19. RÉSUMÉ FINAL CONSOLE
# ============================================================

print_section(
    "RÉSUMÉ FINAL — TRAFFIC2"
)

print(
    f"""
Dataset :
    Traffic2

Sessions :
    {n_total:,}

Sessions détectées :
    {n_anomaly:,}

Taux détecté :
    {anomaly_rate:.4%}

Modèle :
    Isolation Forest
    n_estimators = {N_ESTIMATORS}
    max_samples  = {MAX_SAMPLES}
    max_features = {MAX_FEATURES}
    contamination = {CONTAMINATION}
    random_state  = {RANDOM_STATE}

Seuil :
    {FINAL_THRESHOLD:.6f}

Origine du seuil :
    Q99 de la Validation propre

Recalibrage sur Traffic2 :
    NON

Interprétation :
    Le modèle détecte les sessions dont le score
    dépasse le seuil fixé avant l'évaluation finale.

    Le taux de {anomaly_rate:.2%} ne doit pas être interprété
    comme un taux d'attaque ou un taux de faux positifs,
    car Traffic2 ne dispose pas d'une vérité terrain
    complète permettant cette conclusion.

    Traffic2 constitue donc un test de généralisation
    temporelle du modèle sur une fenêtre ultérieure.
"""
)

print(
    "=" * 70
)

print(
    "✓ ÉVALUATION FINALE TRAFFIC2 TERMINÉE."
)

print(
    f"Résultats disponibles dans :\n{OUTPUT_DIR}"
)

print(
    "=" * 70
)

