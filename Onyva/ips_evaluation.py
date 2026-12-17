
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
