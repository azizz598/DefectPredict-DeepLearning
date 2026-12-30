"""Évaluateur d'alertes et recommandation de réentraînement — DefectPredict.

Analyse les résumés Evidently AI (Data Drift) ainsi que les métriques ML / API,
les compare aux seuils définis dans `src/monitoring/config.py`, puis produit un
rapport JSON structuré indiquant le niveau de sévérité (`OK`, `WARNING`, `CRITICAL`)
et l'action recommandée (investigation ou déclenchement du réentraînement).

Usage :
    python -m src.monitoring.alert_checker --drift-summary monitoring/reports/drift_simulated_summary.json
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.monitoring.config import REPORTS_DIR, THRESHOLDS
from src.monitoring.metrics import update_drift_metrics, update_model_performance


def evaluate_monitoring_state(
    drift_summary: dict[str, Any] | None = None,
    accuracy: float | None = None,
    macro_recall: float | None = None,
    macro_f1: float | None = None,
    latency_p95_seconds: float | None = None,
    error_rate: float | None = None,
    availability: float | None = None,
) -> dict[str, Any]:
    """Évalue toutes les métriques disponibles et retourne les alertes déclenchées."""
    alerts: list[dict[str, str]] = []
    retraining_required = False

    # --- 1. Vérification du Data Drift ---
    if drift_summary is not None:
        drift_share = float(drift_summary.get("drift_share", 0.0))
        drifted_count = int(drift_summary.get("drifted_columns_count", 0))
        total_cols = int(drift_summary.get("total_columns", 0))

        if drift_share >= THRESHOLDS["drift_share_critical"]:
            retraining_required = True
            alerts.append(
                {
                    "metric": "data_drift_share",
                    "severity": "CRITICAL",
                    "value": f"{drift_share * 100:.1f}% ({drifted_count}/{total_cols} colonnes)",
                    "threshold": f">= {THRESHOLDS['drift_share_critical'] * 100:.0f}%",
                    "message": "Data Drift majeur détecté. Lancer le réentraînement du modèle.",
                }
            )
        elif drift_share >= THRESHOLDS["drift_share_warning"]:
            alerts.append(
                {
                    "metric": "data_drift_share",
                    "severity": "WARNING",
                    "value": f"{drift_share * 100:.1f}% ({drifted_count}/{total_cols} colonnes)",
                    "threshold": f">= {THRESHOLDS['drift_share_warning'] * 100:.0f}%",
                    "message": "Data Drift modéré détecté. Inspecter le rapport HTML Evidently AI.",
                }
            )

    # --- 2. Vérification des performances ML ---
    if accuracy is not None:
        if accuracy < THRESHOLDS["accuracy_critical"]:
            retraining_required = True
            alerts.append(
                {
                    "metric": "accuracy",
                    "severity": "CRITICAL",
                    "value": f"{accuracy:.4f}",
                    "threshold": f"< {THRESHOLDS['accuracy_critical']}",
                    "message": "Chute critique de l'Accuracy. Réentraînement requis.",
                }
            )
        elif accuracy < THRESHOLDS["accuracy_warning"]:
            alerts.append(
                {
                    "metric": "accuracy",
                    "severity": "WARNING",
                    "value": f"{accuracy:.4f}",
                    "threshold": f"< {THRESHOLDS['accuracy_warning']}",
                    "message": f"Accuracy sous le seuil d'alerte baseline ({THRESHOLDS['accuracy_warning']}).",
                }
            )

    if macro_recall is not None:
        if macro_recall < THRESHOLDS["recall_critical"]:
            retraining_required = True
            alerts.append(
                {
                    "metric": "macro_recall",
                    "severity": "CRITICAL",
                    "value": f"{macro_recall:.4f}",
                    "threshold": f"< {THRESHOLDS['recall_critical']}",
                    "message": "Macro Recall critique : risque élevé de défauts non détectés.",
                }
            )
        elif macro_recall < THRESHOLDS["recall_warning"]:
            alerts.append(
                {
                    "metric": "macro_recall",
                    "severity": "WARNING",
                    "value": f"{macro_recall:.4f}",
                    "threshold": f"< {THRESHOLDS['recall_warning']}",
                    "message": f"Macro Recall sous le seuil d'alerte baseline ({THRESHOLDS['recall_warning']}).",
                }
            )

    if macro_f1 is not None:
        if macro_f1 < THRESHOLDS["f1_critical"]:
            retraining_required = True
            alerts.append(
                {
                    "metric": "macro_f1",
                    "severity": "CRITICAL",
                    "value": f"{macro_f1:.4f}",
                    "threshold": f"< {THRESHOLDS['f1_critical']}",
                    "message": "Macro F1-score critique. Lancer un réentraînement.",
                }
            )
        elif macro_f1 < THRESHOLDS["f1_warning"]:
            alerts.append(
                {
                    "metric": "macro_f1",
                    "severity": "WARNING",
                    "value": f"{macro_f1:.4f}",
                    "threshold": f"< {THRESHOLDS['f1_warning']}",
                    "message": f"Macro F1-score sous le seuil d'alerte baseline ({THRESHOLDS['f1_warning']}).",
                }
            )

    # --- 3. Vérification des KPI système / API ---
    if latency_p95_seconds is not None and latency_p95_seconds > THRESHOLDS["latency_seconds_max"]:
        alerts.append(
            {
                "metric": "latency_p95_seconds",
                "severity": "WARNING",
                "value": f"{latency_p95_seconds:.3f} s",
                "threshold": f"> {THRESHOLDS['latency_seconds_max']} s",
                "message": "Temps de prédiction p95 supérieur au SLA de 2 secondes.",
            }
        )

    if error_rate is not None:
        if error_rate > THRESHOLDS["error_rate_critical"]:
            alerts.append(
                {
                    "metric": "error_rate",
                    "severity": "CRITICAL",
                    "value": f"{error_rate * 100:.2f}%",
                    "threshold": f"> {THRESHOLDS['error_rate_critical'] * 100:.0f}%",
                    "message": "Taux d'erreur API critique. Vérifier les logs ou faire un rollback.",
                }
            )
        elif error_rate > THRESHOLDS["error_rate_warning"]:
            alerts.append(
                {
                    "metric": "error_rate",
                    "severity": "WARNING",
                    "value": f"{error_rate * 100:.2f}%",
                    "threshold": f"> {THRESHOLDS['error_rate_warning'] * 100:.0f}%",
                    "message": "Taux d'erreur API en hausse.",
                }
            )

    if availability is not None and availability < THRESHOLDS["availability_min"]:
        alerts.append(
            {
                "metric": "availability",
                "severity": "CRITICAL",
                "value": f"{availability * 100:.2f}%",
                "threshold": f"< {THRESHOLDS['availability_min'] * 100:.0f}%",
                "message": "Disponibilité sous l'objectif SLA (99%).",
            }
        )

    # Détermination du statut global
    severities = {alert["severity"] for alert in alerts}
    if "CRITICAL" in severities:
        overall_status = "CRITICAL"
    elif "WARNING" in severities:
        overall_status = "WARNING"
    else:
        overall_status = "OK"

    if retraining_required:
        recommended_action = (
            "Déclencher la procédure de réentraînement : "
            "Aziz (nouvelles données DVC) -> Hadil (réentraînement MLflow) -> "
            "Roudaina (redéploiement FastAPI/Docker) -> Sandra (nouvelle référence)."
        )
    elif overall_status == "WARNING":
        recommended_action = (
            "Investigation recommandée : ouvrir le rapport HTML Evidently AI, "
            "vérifier la qualité des données entrantes et les métriques Prometheus."
        )
    elif overall_status == "CRITICAL":
        recommended_action = (
            "Intervention technique immédiate : vérifier la disponibilité de l'API "
            "et envisager un rollback vers la version précédente du modèle."
        )
    else:
        recommended_action = "Système sain. Maintenir la surveillance périodique."

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall_status,
        "retraining_required": retraining_required,
        "alerts_count": len(alerts),
        "alerts": alerts,
        "recommended_action": recommended_action,
    }


def run_alert_check_from_files(
    drift_summary_path: Path,
    output_path: Path = REPORTS_DIR / "alerts_report.json",
    accuracy: float | None = None,
    macro_recall: float | None = None,
    macro_f1: float | None = None,
    latency_p95_seconds: float | None = None,
    error_rate: float | None = None,
    availability: float | None = None,
    model_version: str = "mock-v0",
) -> dict[str, Any]:
    """Charge un résumé JSON Evidently, évalue les alertes et sauvegarde le résultat."""
    drift_summary = None
    if drift_summary_path.exists():
        drift_summary = json.loads(drift_summary_path.read_text(encoding="utf-8"))
        update_drift_metrics(
            dataset_drift=bool(drift_summary.get("dataset_drift", False)),
            drift_share=float(drift_summary.get("drift_share", 0.0)),
            drifted_columns_count=int(drift_summary.get("drifted_columns_count", 0)),
        )

    if accuracy is not None and macro_recall is not None and macro_f1 is not None:
        update_model_performance(
            accuracy=accuracy,
            macro_recall=macro_recall,
            macro_f1=macro_f1,
            model_version=model_version,
        )

    result = evaluate_monitoring_state(
        drift_summary=drift_summary,
        accuracy=accuracy,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        latency_p95_seconds=latency_p95_seconds,
        error_rate=error_rate,
        availability=availability,
    )
    result["source_drift_summary"] = str(drift_summary_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Rapport d'alertes : {output_path}")
    print(
        f"[STATUT] {result['overall_status']} | "
        f"Alertes={result['alerts_count']} | "
        f"Réentraînement requis={result['retraining_required']}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évalue les alertes de monitoring DefectPredict et recommande une action."
    )
    parser.add_argument(
        "--drift-summary",
        type=Path,
        default=REPORTS_DIR / "drift_simulated_summary.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORTS_DIR / "alerts_report.json",
    )
    parser.add_argument("--accuracy", type=float, default=None)
    parser.add_argument("--macro-recall", type=float, default=None)
    parser.add_argument("--macro-f1", type=float, default=None)
    parser.add_argument("--latency-p95", type=float, default=None)
    parser.add_argument("--error-rate", type=float, default=None)
    parser.add_argument("--availability", type=float, default=None)
    args = parser.parse_args()

    run_alert_check_from_files(
        drift_summary_path=args.drift_summary,
        output_path=args.output,
        accuracy=args.accuracy,
        macro_recall=args.macro_recall,
        macro_f1=args.macro_f1,
        latency_p95_seconds=args.latency_p95,
        error_rate=args.error_rate,
        availability=args.availability,
    )


if __name__ == "__main__":
    main()
