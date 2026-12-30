"""Exécute en une seule commande toute la chaîne locale de monitoring (Sandra Aifa).

Étapes exécutées :
1. Préparation des données (référence + courant propre + courant avec drift simulé)
2. Rapport Evidently AI sur les données stables (`drift_clean`)
3. Rapport Evidently AI sur les données avec drift simulé (`drift_simulated`)
4. Évaluation des alertes sur les deux scénarios (OK vs WARNING/CRITICAL)
5. Génération d'un rapport récapitulatif Markdown prêt à présenter

Usage :
    python -m src.monitoring.run_pipeline
    python -m src.monitoring.run_pipeline --synthetic
"""

import argparse
from datetime import datetime, timezone

from src.monitoring.alert_checker import run_alert_check_from_files
from src.monitoring.config import (
    BASELINE_METRICS,
    DATASET_VERSION,
    DEFAULT_CURRENT_CLEAN_CSV,
    DEFAULT_CURRENT_DRIFT_CSV,
    DEFAULT_REFERENCE_CSV,
    MODEL_NAME,
    REPORTS_DIR,
)
from src.monitoring.dashboard_generator import generate_dashboard
from src.monitoring.drift_detector import run_drift_check
from src.monitoring.simulate_drift import prepare_monitoring_datasets


def _write_markdown_summary(
    clean_drift: dict,
    sim_drift: dict,
    clean_alerts: dict,
    sim_alerts: dict,
    mode_label: str,
) -> None:
    report_path = REPORTS_DIR / "monitoring_execution_report.md"
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    drifted_cols = ", ".join(sim_drift.get("drifted_columns", [])[:10]) or "Voir rapport HTML"

    clean_q = clean_drift.get("data_quality", {})
    sim_q = sim_drift.get("data_quality", {})

    content = f"""# Rapport d'exécution — Monitoring DefectPredict (Sandra Aifa)

**Date :** {now_str}
**Source des données :** {mode_label}
**Modèle de référence :** `{MODEL_NAME}` (`{DATASET_VERSION}`)
**Contrat de données :** `docs/data_contract.md` v1.0.1 (`X_train` = 1 552 réf. / `X_test` = 389 test, split 80/20 stratifié)

## 1. Comparaison des scénarios de Data Drift (Evidently AI) & Qualité (47 règles schéma)

| Scénario | Drift détecté | Part des features en dérive | Colonnes en dérive | Règles schéma (`schema.py`) | Sévérité | Statut alertes | Réentraînement requis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`X_test` stable (`drift_clean`)** | `{clean_drift['dataset_drift']}` | `{clean_drift['drift_share'] * 100:.1f}%` | `{clean_drift['drifted_columns_count']}/{clean_drift['total_columns']}` | `{clean_q.get('status', 'N/A')}` ({clean_q.get('violated_rules_count', 0)}/{clean_q.get('total_rules', 47)}) | `{clean_drift['severity']}` | `{clean_alerts['overall_status']}` | `{clean_alerts['retraining_required']}` |
| **Drift simulé (`drift_simulated`)** | `{sim_drift['dataset_drift']}` | `{sim_drift['drift_share'] * 100:.1f}%` | `{sim_drift['drifted_columns_count']}/{sim_drift['total_columns']}` | `{sim_q.get('status', 'N/A')}` ({sim_q.get('violated_rules_count', 0)}/{sim_q.get('total_rules', 47)}) | `{sim_drift['severity']}` | `{sim_alerts['overall_status']}` | `{sim_alerts['retraining_required']}` |

## 2. Principales features en dérive (scénario simulé)
`{drifted_cols}`

## 3. Recommandation générée automatiquement
* **Scénario stable (`X_test`) :** {clean_alerts['recommended_action']}
* **Scénario drift simulé :** {sim_alerts['recommended_action']}

## 4. Points d'attention du contrat d'Aziz
* Classes minoritaires en test : `Dirtiness` (**11** lignes) et `Stains` (**14** lignes) → une seule erreur fait varier le rappel de 7 à 9 points.
* 2 lignes à luminosité incohérente connues et conservées dans le train (`row_id` `518` et `591`, classe `K_Scatch`).
* 9 variables redondantes (ex. `LogOfAreas = log10(Pixels_Areas)`) : un drift réel se propage naturellement sur ces couples.

## 5. Fichiers générés
* `monitoring/reports/defectpredict_dashboard.html` *(dashboard interactif principal)*
* `monitoring/reports/drift_clean.html` / `drift_clean_summary.json`
* `monitoring/reports/drift_simulated.html` / `drift_simulated_summary.json`
* `monitoring/reports/alerts_clean_report.json` / `alerts_simulated_report.json`
"""
    report_path.write_text(content, encoding="utf-8")
    print(f"[OK] Synthèse Markdown : {report_path}")


def run_full_local_pipeline(use_synthetic: bool = False) -> None:
    print("=== [1/4] Préparation des jeux de données ===")
    prepare_monitoring_datasets(use_synthetic=use_synthetic)

    print("\n=== [2/4] Génération du rapport Evidently AI (données stables) ===")
    clean_drift = run_drift_check(
        reference_csv=DEFAULT_REFERENCE_CSV,
        current_csv=DEFAULT_CURRENT_CLEAN_CSV,
        report_name="drift_clean",
    )

    print("\n=== [3/4] Génération du rapport Evidently AI (drift simulé) ===")
    sim_drift = run_drift_check(
        reference_csv=DEFAULT_REFERENCE_CSV,
        current_csv=DEFAULT_CURRENT_DRIFT_CSV,
        report_name="drift_simulated",
    )

    print("\n=== [4/4] Évaluation des alertes et génération de la synthèse ===")
    base_acc = float(BASELINE_METRICS["accuracy"])
    base_rec = float(BASELINE_METRICS["recall_macro"])
    base_f1 = float(BASELINE_METRICS["f1_macro"])
    clean_alerts = run_alert_check_from_files(
        drift_summary_path=REPORTS_DIR / "drift_clean_summary.json",
        output_path=REPORTS_DIR / "alerts_clean_report.json",
        accuracy=base_acc,
        macro_recall=base_rec,
        macro_f1=base_f1,
        latency_p95_seconds=0.18,
        error_rate=0.005,
        availability=0.998,
        model_version=MODEL_NAME,
    )
    sim_alerts = run_alert_check_from_files(
        drift_summary_path=REPORTS_DIR / "drift_simulated_summary.json",
        output_path=REPORTS_DIR / "alerts_simulated_report.json",
        accuracy=round(base_acc - 0.11, 4),
        macro_recall=round(base_rec - 0.11, 4),
        macro_f1=round(base_f1 - 0.11, 4),
        latency_p95_seconds=0.42,
        error_rate=0.015,
        availability=0.995,
        model_version=MODEL_NAME,
    )

    mode_label = (
        "Données synthétiques (mode hors-ligne)"
        if use_synthetic
        else "Dataset UCI — Steel Plates Faults"
    )
    _write_markdown_summary(clean_drift, sim_drift, clean_alerts, sim_alerts, mode_label)
    generate_dashboard(mode_label=mode_label)
    print("\n[TERMINÉ] Pipeline complet de monitoring exécuté avec succès.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lance tout le pipeline local de monitoring DefectPredict."
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Utiliser des données synthétiques au lieu de télécharger UCI.",
    )
    args = parser.parse_args()
    run_full_local_pipeline(use_synthetic=args.synthetic)


if __name__ == "__main__":
    main()
