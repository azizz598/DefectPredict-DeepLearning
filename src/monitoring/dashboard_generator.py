"""Génère le tableau de bord HTML v2.0 moderne, interactif et 100 % hors-ligne — DefectPredict.

Fonctionnalités (Sandra Aifa — Reliability & Monitoring Lead) :
- Thème sombre moderne par défaut + switch Clair / Sombre (mémorisé) + Export PDF / Impression
- Export JSON du rapport complet et Export CSV de la table des 27 variables
- Grille KPI 4 x 2 avec seuils SLA & barres de progression colorées
- Onglets interactifs : Data Drift simulé (alerte) vs Données stables (nominal)
- Courbes d'évolution temporelle SVG avec lignes de seuil et infobulles (historique simulé)
- Section dédiée Qualité des données (47 règles schema.py, lignes 518/591, Dirtiness/Stains)
- Tableau des 27 variables triable, filtrable, recherchable et CLIQUABLE
- Modale détaillée au clic : grand histogramme, min/médiane/moyenne/écart-type/max & règle physique

Usage :
    python -m src.monitoring.dashboard_generator
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.monitoring.config import (
    BASELINE_METRICS,
    CATEGORICAL_FEATURES,
    DATASET_VERSION,
    DEFAULT_CURRENT_CLEAN_CSV,
    DEFAULT_CURRENT_DRIFT_CSV,
    DEFAULT_REFERENCE_CSV,
    FEATURE_COLUMNS,
    INTEGER_FEATURES,
    MODEL_NAME,
    PHYSICAL_RANGES,
    REPORTS_DIR,
    TARGET_COLUMN,
    THRESHOLDS,
)

# Notes métier et redondances issues de reports/data_quality_report.md (Aziz)
FEATURE_NOTES: dict[str, str] = {
    "Pixels_Areas": "Surface du défaut en pixels. Signal majeur pour K_Scatch (médiane élevée). Redondante avec LogOfAreas.",
    "LogOfAreas": "log10(Pixels_Areas) — variable dérivée. Un drift sur Pixels_Areas se propage automatiquement ici.",
    "Log_X_Index": "log10(X_Maximum - X_Minimum) — dimension horizontale en échelle logarithmique.",
    "Log_Y_Index": "log10(Y_Maximum - Y_Minimum) — dimension verticale en échelle logarithmique.",
    "X_Perimeter": "Périmètre horizontal du défaut (forte asymétrie, transformé via log1p côté ML).",
    "Y_Perimeter": "Périmètre vertical du défaut (forte asymétrie, transformé via log1p côté ML).",
    "Sum_of_Luminosity": "Somme de luminosité. 2 lignes incohérentes connues dans le train (row_id 518 et 591).",
    "Luminosity_Index": "(Sum_of_Luminosity / Pixels_Areas) / 128 - 1. Impactée par les lignes 518 et 591.",
    "Minimum_of_Luminosity": "Niveau de gris minimum (8 bits : 0 à 255). Doit rester <= Maximum_of_Luminosity.",
    "Maximum_of_Luminosity": "Niveau de gris maximum (8 bits : 0 à 255). Doit rester >= Minimum_of_Luminosity.",
    "TypeOfSteel_A300": "Indicateur binaire catégoriel du type d'acier A300 (A300 + A400 = 1).",
    "TypeOfSteel_A400": "Indicateur binaire catégoriel du type d'acier A400 (= 1 - TypeOfSteel_A300).",
    "Steel_Plate_Thickness": "Épaisseur de la plaque d'acier (mesure critique en contrôle qualité industriel).",
    "Orientation_Index": "Orientation géométrique du défaut entre -1 et 1.",
    "Edges_Index": "Indice normalisé des contours du défaut (0 à 1).",
    "Empty_Index": "1 - Pixels_Areas / (largeur × hauteur) — proportion vide dans le rectangle englobant.",
    "Square_Index": "min(largeur, hauteur) / max(largeur, hauteur) — proximité d'une forme carrée.",
    "Outside_X_Index": "largeur / Length_of_Conveyer — taille relative sur le convoyeur.",
    "Edges_X_Index": "largeur / X_Perimeter — régularité du contour horizontal.",
    "Edges_Y_Index": "hauteur / Y_Perimeter — régularité du contour vertical.",
    "Outside_Global_Index": "Indice global discret (0 ; 0,5 ; 1).",
    "Length_of_Conveyer": "Longueur du convoyeur industriel (doit être >= X_Maximum).",
    "SigmoidOfAreas": "Transformation sigmoïde normalisée de la surface du défaut (0 à 1).",
    "X_Minimum": "Coordonnée X minimale (corrélée à r = 0,99 avec X_Maximum).",
    "X_Maximum": "Coordonnée X maximale (doit être >= X_Minimum).",
    "Y_Minimum": "Coordonnée Y minimale (corrélée à r ≈ 1 avec Y_Maximum).",
    "Y_Maximum": "Coordonnée Y maximale (doit être >= Y_Minimum).",
}


def _format_rule(col: str) -> str:
    lo, hi = PHYSICAL_RANGES.get(col, (None, None))
    dtype_label = "entier (int64)" if col in INTEGER_FEATURES else "réel (float64)"
    if col in CATEGORICAL_FEATURES:
        return "Binaire {0, 1} · A300 + A400 = 1 · entier (int64)"
    if lo is not None and hi is not None:
        return f"[{lo} ; {hi}] · {dtype_label}"
    if lo is not None:
        return f"≥ {lo} · {dtype_label}"
    if hi is not None:
        return f"≤ {hi} · {dtype_label}"
    return dtype_label


def _summary_stats(arr: np.ndarray) -> dict[str, float]:
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "min": round(float(np.min(arr)), 3),
        "p25": round(float(q25), 3),
        "median": round(float(med), 3),
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr)), 3),
        "p75": round(float(q75), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _compute_feature_stats(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    drift_summary: dict[str, Any],
    bins: int = 12,
) -> list[dict[str, Any]]:
    """Calcule histogrammes, statistiques détaillées et métadonnées pour les 27 variables."""
    drifted_set = set(drift_summary.get("drifted_columns", []))
    scores_map = drift_summary.get("column_drift_scores", {})
    features_out: list[dict[str, Any]] = []

    for col in FEATURE_COLUMNS:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue

        is_cat = col in CATEGORICAL_FEATURES
        ref_vals = pd.to_numeric(ref_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(cur_df[col], errors="coerce").dropna().to_numpy()
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        if is_cat:
            categories = sorted(set(ref_vals.tolist()) | set(cur_vals.tolist()))
            bin_labels = [str(int(c)) if float(c).is_integer() else str(c) for c in categories]
            ref_hist = [float((ref_vals == c).mean()) for c in categories]
            cur_hist = [float((cur_vals == c).mean()) for c in categories]
        else:
            combined = np.concatenate([ref_vals, cur_vals])
            lo, hi = float(np.percentile(combined, 1)), float(np.percentile(combined, 99))
            if hi <= lo:
                hi = lo + 1.0
            edges = np.linspace(lo, hi, bins + 1)
            r_counts, _ = np.histogram(ref_vals, bins=edges)
            c_counts, _ = np.histogram(cur_vals, bins=edges)
            ref_hist = (r_counts / max(r_counts.sum(), 1)).tolist()
            cur_hist = (c_counts / max(c_counts.sum(), 1)).tolist()
            bin_labels = [f"{edges[i]:.2g}–{edges[i + 1]:.2g}" for i in range(bins)]

        ref_stats = _summary_stats(ref_vals)
        cur_stats = _summary_stats(cur_vals)
        denom = abs(ref_stats["mean"]) if abs(ref_stats["mean"]) > 1e-6 else 1.0
        mean_shift_pct = ((cur_stats["mean"] - ref_stats["mean"]) / denom) * 100.0
        score = float(scores_map.get(col, 0.0))
        drifted = col in drifted_set

        features_out.append(
            {
                "name": col,
                "type": "cat" if is_cat else "num",
                "drifted": drifted,
                "score": round(score, 4),
                "ref_mean": ref_stats["mean"],
                "cur_mean": cur_stats["mean"],
                "ref_stats": ref_stats,
                "cur_stats": cur_stats,
                "shift_pct": round(mean_shift_pct, 1),
                "bin_labels": bin_labels,
                "ref_hist": [round(x, 4) for x in ref_hist],
                "cur_hist": [round(x, 4) for x in cur_hist],
                "rule": _format_rule(col),
                "note": FEATURE_NOTES.get(col, "Variable physique issue du dataset UCI Steel Plates Faults."),
            }
        )

    features_out.sort(key=lambda f: (0 if f["drifted"] else 1, -f["score"], -abs(f["shift_pct"])))
    return features_out


def _compute_class_distribution(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> list[dict[str, Any]]:
    if TARGET_COLUMN not in ref_df.columns:
        return []
    vc_ref = ref_df[TARGET_COLUMN].value_counts()
    vc_cur = cur_df[TARGET_COLUMN].value_counts() if TARGET_COLUMN in cur_df.columns else pd.Series(dtype=int)
    total = int(vc_ref.sum()) or 1
    out = []
    for label, count in vc_ref.items():
        test_count = int(vc_cur.get(label, 0))
        out.append(
            {
                "label": str(label),
                "count": int(count),
                "test_count": test_count,
                "pct": round(int(count) * 100.0 / total, 1),
                "rare": test_count > 0 and test_count <= 15,
            }
        )
    return out


def _build_simulated_timeline(final_drift_pct: float, scenario: str) -> dict[str, Any]:
    """Construit un historique simulé (12 lots) ancré sur la baseline réelle du modèle."""
    labels = [f"L{i}" for i in range(1, 13)]
    base_acc = float(BASELINE_METRICS["accuracy"])
    base_rec = float(BASELINE_METRICS["recall_macro"])
    base_f1 = float(BASELINE_METRICS["f1_macro"])
    if scenario == "clean":
        offsets = [0.00, 0.01, -0.01, 0.00, 0.01, -0.01, 0.00, 0.00, 0.01, -0.01, 0.00, 0.00]
        return {
            "labels": labels,
            "accuracy": [round(base_acc + d, 4) for d in offsets],
            "recall": [round(base_rec + d, 4) for d in offsets],
            "f1": [round(base_f1 + d, 4) for d in offsets],
            "drift_pct": [3.7, 3.7, 7.4, 3.7, 0.0, 7.4, 3.7, 7.4, 3.7, 3.7, 0.0, round(final_drift_pct, 1)],
            "latency": [0.16, 0.17, 0.18, 0.15, 0.19, 0.18, 0.17, 0.16, 0.18, 0.19, 0.17, 0.18],
        }
    end_d = round(final_drift_pct, 1)
    drops = [0.00, 0.00, -0.01, -0.01, -0.02, -0.03, -0.04, -0.05, -0.07, -0.08, -0.10, -0.11]
    return {
        "labels": labels,
        "accuracy": [round(base_acc + d, 4) for d in drops],
        "recall": [round(base_rec + d, 4) for d in drops],
        "f1": [round(base_f1 + d, 4) for d in drops],
        "drift_pct": [3.7, 3.7, 7.4, 11.1, 14.8, 18.5, 22.2, 25.9, 29.6, 33.3, 33.3, end_d],
        "latency": [0.18, 0.19, 0.21, 0.22, 0.24, 0.26, 0.29, 0.31, 0.35, 0.38, 0.40, 0.42],
    }


def _load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def generate_dashboard(
    reference_csv: Path = DEFAULT_REFERENCE_CSV,
    clean_csv: Path = DEFAULT_CURRENT_CLEAN_CSV,
    drifted_csv: Path = DEFAULT_CURRENT_DRIFT_CSV,
    reports_dir: Path = REPORTS_DIR,
    output_path: Path | None = None,
    mode_label: str = "Contrat de données v1.0.1 — X_train (1 552) vs X_test (389)",
) -> Path:
    """Construit le dashboard HTML v2.0 interactif complet `defectpredict_dashboard.html`."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = reports_dir / "defectpredict_dashboard.html"

    ref_df = pd.read_csv(reference_csv)
    clean_df = pd.read_csv(clean_csv)
    drifted_df = pd.read_csv(drifted_csv)

    clean_summary = _load_json(reports_dir / "drift_clean_summary.json", {})
    sim_summary = _load_json(reports_dir / "drift_simulated_summary.json", {})
    clean_alerts = _load_json(reports_dir / "alerts_clean_report.json", {"overall_status": "OK", "alerts": []})
    sim_alerts = _load_json(reports_dir / "alerts_simulated_report.json", {"overall_status": "WARNING", "alerts": []})

    sim_drift_pct = float(sim_summary.get("drift_share", 0.0)) * 100.0
    clean_drift_pct = float(clean_summary.get("drift_share", 0.0)) * 100.0
    base_acc = float(BASELINE_METRICS["accuracy"])
    base_rec = float(BASELINE_METRICS["recall_macro"])
    base_f1 = float(BASELINE_METRICS["f1_macro"])

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%d/%m/%Y %H:%M UTC"),
        "mode_label": mode_label,
        "model_name": MODEL_NAME,
        "dataset_version": DATASET_VERSION,
        "thresholds": THRESHOLDS,
        "reference_rows": len(ref_df),
        "classes": _compute_class_distribution(ref_df, clean_df),
        "scenarios": {
            "simulated": {
                "label": "Data Drift simulé",
                "subtitle": "Production perturbée (dérive capteurs & mix acier A300/A400)",
                "raw_report_link": "drift_simulated.html",
                "rows": len(drifted_df),
                "drift": sim_summary,
                "alerts": sim_alerts,
                "kpis": {
                    "accuracy": round(base_acc - 0.11, 4),
                    "macro_recall": round(base_rec - 0.11, 4),
                    "macro_f1": round(base_f1 - 0.11, 4),
                    "latency_p95": 0.42,
                    "error_rate": 1.5,
                    "availability": 99.5,
                    "metrics_source": "dégradation simulée (-11 pts)",
                },
                "timeline": _build_simulated_timeline(sim_drift_pct, "simulated"),
                "features": _compute_feature_stats(ref_df, drifted_df, sim_summary),
            },
            "clean": {
                "label": "Données stables",
                "subtitle": f"Production nominale (X_train vs X_test · {MODEL_NAME})",
                "raw_report_link": "drift_clean.html",
                "rows": len(clean_df),
                "drift": clean_summary,
                "alerts": clean_alerts,
                "kpis": {
                    "accuracy": base_acc,
                    "macro_recall": base_rec,
                    "macro_f1": base_f1,
                    "latency_p95": 0.18,
                    "error_rate": 0.5,
                    "availability": 99.8,
                    "metrics_source": "baseline réelle X_test",
                },
                "timeline": _build_simulated_timeline(clean_drift_pct, "clean"),
                "features": _compute_feature_stats(ref_df, clean_df, clean_summary),
            },
        },
    }

    html = _HTML_TEMPLATE.replace(
        "__DASHBOARD_DATA__",
        json.dumps(payload, ensure_ascii=False),
    )
    output_path.write_text(html, encoding="utf-8")
    print(f"[OK] Dashboard HTML v2.0 généré : {output_path}")
    return output_path


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="fr" data-theme="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>DefectPredict — Monitoring & Reliability Dashboard v2.0</title>
<style>
  :root, [data-theme="dark"] {
    --bg: #0b1120;
    --bg-grad: radial-gradient(circle at top right, #172542 0%, #0b1120 55%);
    --surface: #111827;
    --surface-2: #1f2937;
    --surface-hover: rgba(255, 255, 255, 0.035);
    --header-bg: linear-gradient(135deg, rgba(30, 41, 59, 0.95), rgba(15, 23, 42, 0.98));
    --border: #263244;
    --text: #f3f4f6;
    --muted: #9ca3af;
    --primary: #38bdf8;
    --indigo: #818cf8;
    --ok: #10b981;
    --ok-text: #6ee7b7;
    --ok-bg: rgba(16, 185, 129, 0.14);
    --warn: #f59e0b;
    --warn-text: #fcd34d;
    --warn-bg: rgba(245, 158, 11, 0.14);
    --crit: #ef4444;
    --crit-text: #fca5a5;
    --crit-bg: rgba(239, 68, 68, 0.15);
    --ref-bar: #38bdf8;
    --cur-bar: #f43f5e;
    --shadow: 0 18px 40px rgba(0, 0, 0, 0.35);
    --grid-line: rgba(148, 163, 184, 0.14);
  }
  [data-theme="light"] {
    --bg: #f1f5f9;
    --bg-grad: linear-gradient(180deg, #e2e8f0 0%, #f8fafc 30%);
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --surface-hover: #f8fafc;
    --header-bg: linear-gradient(135deg, #ffffff, #f1f5f9);
    --border: #cbd5e1;
    --text: #0f172a;
    --muted: #475569;
    --primary: #0284c7;
    --indigo: #4f46e5;
    --ok: #059669;
    --ok-text: #047857;
    --ok-bg: #d1fae5;
    --warn: #d97706;
    --warn-text: #b45309;
    --warn-bg: #fef3c7;
    --crit: #dc2626;
    --crit-text: #b91c1c;
    --crit-bg: #fee2e2;
    --ref-bar: #0284c7;
    --cur-bar: #e11d48;
    --shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
    --grid-line: rgba(71, 85, 105, 0.16);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg-grad);
    background-color: var(--bg);
    color: var(--text);
    line-height: 1.5;
    padding: 24px 20px 64px;
    min-height: 100vh;
    transition: background-color 0.25s ease, color 0.25s ease;
  }
  .container { max-width: 1360px; margin: 0 auto; }

  /* Header — clean identity & system health card */
  .header {
    padding: 24px 28px 22px;
    border-radius: 20px;
    margin-bottom: 22px;
    background: linear-gradient(145deg, #0b1b3a 0%, #071226 100%);
    border: 1px solid rgba(96, 165, 250, 0.22);
    box-shadow: 0 18px 40px rgba(2, 6, 23, 0.45);
  }
  [data-theme="light"] .header {
    background: linear-gradient(145deg, #0f254f 0%, #08152e 100%);
    border-color: rgba(59, 130, 246, 0.35);
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.20);
  }
  .header-top {
    display: flex;
    align-items: center;
    gap: 18px;
  }
  .monogram-badge {
    width: 60px;
    height: 60px;
    border-radius: 16px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: #c7dcff;
    background: linear-gradient(145deg, #1d3c7a, #142b5c);
    border: 1.5px solid #4d7ee6;
    box-shadow: 0 0 18px rgba(77, 126, 230, 0.22);
  }
  .header-identity { min-width: 0; }
  .header-identity h1 {
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
    color: #f8fafc;
  }
  .header-role {
    margin-top: 4px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #60a5fa;
  }
  .header-platform {
    margin-top: 2px;
    font-size: 13px;
    color: #94a3b8;
  }
  .header-divider {
    height: 1px;
    background: rgba(148, 163, 184, 0.18);
    margin: 18px 0 14px;
  }
  .health-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 10px;
  }
  .health-label {
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94a3b8;
  }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    background: transparent;
    border: none;
    padding: 0;
  }
  .status-pill::before {
    content: "";
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: currentColor;
    box-shadow: 0 0 8px currentColor;
  }
  .status-OK { color: #34d399; }
  .status-WARNING { color: #fbbf24; }
  .status-CRITICAL { color: #f87171; }
  .health-track {
    width: 100%;
    height: 5px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.18);
    overflow: hidden;
  }
  .health-fill {
    height: 100%;
    width: 72%;
    border-radius: 999px;
    background: linear-gradient(90deg, #4f7cff, #60a5fa);
    transition: width 0.4s ease;
  }

  /* Controls & utility bar */
  .controls-bar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 20px;
  }
  .tabs {
    display: inline-flex;
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 4px;
    border-radius: 12px;
    gap: 4px;
  }
  .tab-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 13px;
    font-weight: 600;
    padding: 8px 15px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.2s ease;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active {
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    color: #fff;
    box-shadow: 0 4px 12px rgba(14, 165, 233, 0.3);
  }
  .actions-group { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .action-btn, .raw-link {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 8px 12px;
    border-radius: 10px;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text);
    background: var(--surface);
    border: 1px solid var(--border);
    cursor: pointer;
    text-decoration: none;
    transition: border-color 0.2s, transform 0.15s;
  }
  .action-btn:hover, .raw-link:hover { border-color: var(--primary); transform: translateY(-1px); }

  /* KPI Grid (4x2 symétrique) */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 20px;
  }
  @media (max-width: 1024px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 560px) { .kpi-grid { grid-template-columns: 1fr; } }
  .kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 17px 19px;
    box-shadow: var(--shadow);
    transition: transform 0.2s, border-color 0.2s;
  }
  .kpi-card:hover { transform: translateY(-2px); border-color: var(--primary); }
  .kpi-label { font-size: 12px; color: var(--muted); font-weight: 600; margin-bottom: 6px; }
  .kpi-value { font-size: 27px; font-weight: 800; letter-spacing: -0.02em; }
  .kpi-target { font-size: 11.5px; color: var(--muted); margin-top: 3px; }
  .bar-track {
    height: 6px;
    background: var(--surface-2);
    border-radius: 999px;
    margin-top: 11px;
    overflow: hidden;
  }
  .bar-fill { height: 100%; border-radius: 999px; transition: width 0.45s ease; }

  /* Panels */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: var(--shadow);
    margin-bottom: 20px;
  }
  .card-title {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    font-size: 15.5px;
    font-weight: 700;
    margin-bottom: 14px;
  }
  .card-title span.meta { font-size: 12px; font-weight: 500; color: var(--muted); }
  .grid-2 {
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 18px;
    margin-bottom: 20px;
  }
  .grid-2 .card { margin-bottom: 0; }
  @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }

  /* Trend chart */
  .chart-wrap { position: relative; width: 100%; overflow-x: auto; }
  .chart-legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 10px; align-items: center; }
  .chart-legend i { display: inline-block; width: 12px; height: 3px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: var(--surface);
    border: 1px solid var(--primary);
    color: var(--text);
    padding: 8px 11px;
    border-radius: 9px;
    font-size: 12px;
    box-shadow: var(--shadow);
    opacity: 0;
    transition: opacity 0.12s;
    z-index: 90;
  }

  /* Alerts */
  .alert-list { display: flex; flex-direction: column; gap: 9px; }
  .alert-item {
    padding: 11px 13px;
    border-radius: 12px;
    border: 1px solid var(--border);
    font-size: 12.5px;
  }
  .alert-item.CRITICAL { background: var(--crit-bg); border-color: var(--crit); }
  .alert-item.WARNING { background: var(--warn-bg); border-color: var(--warn); }
  .alert-item.OK { background: var(--ok-bg); border-color: var(--ok); }
  .alert-head { display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 2px; gap: 8px; }
  .action-box {
    margin-top: 12px;
    padding: 11px 13px;
    border-radius: 11px;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.35);
    font-size: 12.5px;
  }

  /* Class distribution */
  .class-row { display: grid; grid-template-columns: 118px 1fr 122px; align-items: center; gap: 10px; margin-bottom: 9px; font-size: 12.5px; }
  .class-bar { height: 10px; background: var(--surface-2); border-radius: 999px; overflow: hidden; }
  .class-fill { height: 100%; background: linear-gradient(90deg, var(--primary), var(--indigo)); border-radius: 999px; }
  .rare-tag {
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 6px;
    background: var(--warn-bg);
    color: var(--warn-text);
    margin-left: 4px;
  }

  /* Data quality highlights */
  .quality-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
  }
  @media (max-width: 960px) { .quality-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 560px) { .quality-grid { grid-template-columns: 1fr; } }
  .q-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px 14px;
    font-size: 12.5px;
  }
  .q-box .q-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 700; }
  .q-box .q-val { font-size: 19px; font-weight: 800; margin: 3px 0; }
  .q-box .q-desc { font-size: 11.5px; color: var(--muted); }

  /* Features table */
  .table-toolbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
  }
  .legend { display: inline-flex; gap: 14px; font-size: 12px; color: var(--muted); align-items: center; }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; }
  .filter-group { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
  .search-input {
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 7px 12px;
    border-radius: 9px;
    font-size: 12.5px;
    min-width: 210px;
    outline: none;
  }
  .search-input:focus { border-color: var(--primary); }
  .chip {
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 6px 11px;
    border-radius: 9px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .chip.active { background: rgba(56, 189, 248, 0.16); border-color: var(--primary); color: var(--text); }

  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.8px; }
  th {
    text-align: left;
    color: var(--muted);
    font-weight: 700;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 11px 10px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  th.sortable { cursor: pointer; user-select: none; }
  th.sortable:hover { color: var(--primary); }
  td { padding: 11px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }
  tbody tr { cursor: pointer; transition: background 0.15s; }
  tbody tr:hover { background: var(--surface-hover); }
  .type-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
  }
  .type-num { background: rgba(56, 189, 248, 0.14); color: var(--primary); }
  .type-cat { background: rgba(168, 85, 247, 0.18); color: #a855f7; }
  .drift-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    white-space: nowrap;
  }
  .drift-yes { background: var(--crit-bg); color: var(--crit-text); border: 1px solid var(--crit); }
  .drift-no { background: var(--ok-bg); color: var(--ok-text); border: 1px solid var(--ok); }
  .shift-pos { color: var(--crit-text); font-weight: 700; }
  .shift-neg { color: var(--primary); font-weight: 700; }
  .shift-flat { color: var(--muted); }
  .click-hint { font-size: 11px; color: var(--muted); margin-top: 8px; }

  /* Modal */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(2, 6, 23, 0.72);
    backdrop-filter: blur(4px);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
    z-index: 100;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    width: 100%;
    max-width: 780px;
    max-height: 90vh;
    overflow-y: auto;
    padding: 24px 26px;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.5);
  }
  .modal-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 14px; }
  .modal-close {
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    width: 34px;
    height: 34px;
    border-radius: 10px;
    font-size: 18px;
    cursor: pointer;
  }
  .modal-close:hover { border-color: var(--primary); }
  .stats-table { margin-top: 14px; }
  .stats-table td, .stats-table th { padding: 8px 10px; font-size: 12.5px; }
  .rule-box {
    margin-top: 14px;
    padding: 12px 14px;
    border-radius: 11px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    font-size: 12.5px;
  }
  .footer { text-align: center; color: var(--muted); font-size: 12px; margin-top: 22px; }

  /* Print / Export PDF */
  @media print {
    body { background: #fff !important; color: #0f172a !important; padding: 8px !important; }
    .controls-bar, .filter-group, .click-hint, .modal-backdrop { display: none !important; }
    .card, .kpi-card, .header { box-shadow: none !important; break-inside: avoid; }
    .kpi-grid { grid-template-columns: repeat(4, 1fr) !important; }
  }
</style>
</head>
<body>
<div class="tooltip" id="chart-tooltip"></div>

<div class="container">
  <header class="header">
    <div class="header-top">
      <div class="monogram-badge" aria-hidden="true">SA</div>
      <div class="header-identity">
        <h1>Sandra Aifa</h1>
        <div class="header-role">Reliability &amp; Monitoring Lead</div>
        <div class="header-platform">DefectPredict · MLOps Platform</div>
      </div>
    </div>
    <div class="header-divider"></div>
    <div class="health-row">
      <span class="health-label">System Health</span>
      <span class="status-pill" id="overall-status-pill">...</span>
    </div>
    <div class="health-track"><div class="health-fill" id="health-fill"></div></div>
  </header>

  <div class="controls-bar">
    <div class="tabs">
      <button class="tab-btn active" data-scenario="simulated">Data Drift simulé (alerte)</button>
      <button class="tab-btn" data-scenario="clean">Données stables (nominal)</button>
    </div>
    <div class="actions-group">
      <button class="action-btn" id="theme-toggle" title="Basculer entre thème clair et sombre">☀️ Mode clair</button>
      <button class="action-btn" id="export-csv-btn">⬇ CSV (27 var.)</button>
      <button class="action-btn" id="export-json-btn">⬇ JSON</button>
      <button class="action-btn" id="print-btn">🖨 PDF / Imprimer</button>
      <a class="raw-link" id="raw-evidently-link" href="drift_simulated.html" target="_blank">Evidently brut ↗</a>
    </div>
  </div>

  <section class="kpi-grid" id="kpi-grid"></section>

  <section class="card">
    <div class="card-title">
      <span>Évolution temporelle des métriques <span class="meta">(12 lots — historique simulé de démonstration)</span></span>
      <div class="filter-group">
        <button class="chip active" data-chart="ml">Accuracy / Recall / F1</button>
        <button class="chip" data-chart="drift">Data Drift (%)</button>
        <button class="chip" data-chart="latency">Latence p95 (s)</button>
      </div>
    </div>
    <div class="chart-wrap" id="trend-chart"></div>
    <div class="chart-legend" id="trend-legend"></div>
  </section>

  <section class="grid-2">
    <div class="card">
      <div class="card-title">
        <span>Alertes actives</span>
        <span class="meta" id="alerts-count-meta"></span>
      </div>
      <div class="alert-list" id="alert-list"></div>
    </div>
    <div class="card">
      <div class="card-title">
        <span>Distribution des 7 défauts (référence vs test)</span>
        <span class="meta" id="ref-rows-meta"></span>
      </div>
      <div id="class-chart"></div>
    </div>
  </section>

  <section class="card">
    <div class="card-title">
      <span>Qualité des données & contrat schéma</span>
      <span class="meta">data_contract.md v1.0.1 • 47 règles physiques</span>
    </div>
    <div class="quality-grid" id="quality-grid"></div>
  </section>

  <section class="card">
    <div class="card-title">
      <span>Analyse détaillée des 27 variables (Référence vs Courant)</span>
      <span class="meta" id="scenario-subtitle"></span>
    </div>
    <div class="table-toolbar">
      <div class="legend">
        <span><i style="background: var(--ref-bar)"></i>Référence (X_train)</span>
        <span><i style="background: var(--cur-bar)"></i>Production / Courant</span>
      </div>
      <div class="filter-group">
        <button class="chip active" data-filter="all">Toutes (27)</button>
        <button class="chip" data-filter="drifted">En dérive</button>
        <button class="chip" data-filter="stable">Stables</button>
        <button class="chip" data-filter="cat">Catégorielles</button>
        <input class="search-input" id="search-input" type="text" placeholder="Rechercher une variable..." />
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="sortable" data-sort="name">Variable ⇅</th>
            <th class="sortable" data-sort="type">Type ⇅</th>
            <th>Distribution comparée</th>
            <th>Moy. Réf → Courant</th>
            <th class="sortable" data-sort="shift_pct">Δ Moyenne ⇅</th>
            <th class="sortable" data-sort="score">Score ⇅</th>
            <th class="sortable" data-sort="drifted">Statut ⇅</th>
          </tr>
        </thead>
        <tbody id="features-tbody"></tbody>
      </table>
    </div>
    <div class="click-hint">Astuce : clique sur n'importe quelle ligne pour ouvrir sa fiche détaillée (grand histogramme, min/médiane/max, règle physique).</div>
  </section>

  <p class="footer">
    DefectPredict — Généré par <code>src/monitoring/dashboard_generator.py</code> v2.1 • Modèle : <code id="footer-model"></code> • 100 % hors-ligne
  </p>
</div>

<!-- Modale détaillée d'une variable -->
<div class="modal-backdrop" id="detail-modal" role="dialog" aria-modal="true">
  <div class="modal">
    <div class="modal-head">
      <div>
        <div class="brand-tag" id="modal-type-tag"></div>
        <h2 id="modal-title" style="font-size:22px;"></h2>
      </div>
      <button class="modal-close" id="modal-close" aria-label="Fermer">×</button>
    </div>
    <div id="modal-chart"></div>
    <table class="stats-table" id="modal-stats-table"></table>
    <div class="rule-box" id="modal-rule-box"></div>
  </div>
</div>

<script>
const DATA = __DASHBOARD_DATA__;
let currentScenarioKey = "simulated";
let currentFilter = "all";
let currentChartMode = "ml";
let sortKey = "score";
let sortDir = "desc";

// --- Thème clair / sombre ---
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  document.getElementById("theme-toggle").textContent = theme === "dark" ? "☀️ Mode clair" : "🌙 Mode sombre";
  try { localStorage.setItem("dp-theme", theme); } catch (_) {}
}
const savedTheme = (() => { try { return localStorage.getItem("dp-theme"); } catch (_) { return null; } })();
applyTheme(savedTheme === "light" ? "light" : "dark");

document.getElementById("theme-toggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(cur === "dark" ? "light" : "dark");
  renderTrendChart(DATA.scenarios[currentScenarioKey]);
});

document.getElementById("print-btn").addEventListener("click", () => {
  const prev = document.documentElement.getAttribute("data-theme");
  applyTheme("light");
  setTimeout(() => { window.print(); if (prev === "dark") applyTheme("dark"); }, 120);
});

// --- Exports JSON & CSV ---
function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click();
  a.remove(); URL.revokeObjectURL(url);
}
document.getElementById("export-json-btn").addEventListener("click", () => {
  downloadBlob(JSON.stringify(DATA, null, 2), `defectpredict_monitoring_${currentScenarioKey}.json`, "application/json;charset=utf-8");
});
document.getElementById("export-csv-btn").addEventListener("click", () => {
  const sc = DATA.scenarios[currentScenarioKey];
  const header = ["Variable", "Type", "Drift", "Score", "Ref_Mean", "Cur_Mean", "Shift_Pct", "Ref_Median", "Cur_Median", "Rule"];
  const lines = sc.features.map(f => [
    f.name, f.type, f.drifted ? "YES" : "NO", f.score,
    f.ref_mean, f.cur_mean, f.shift_pct,
    f.ref_stats.median, f.cur_stats.median,
    `"${f.rule.replace(/"/g, '""')}"`
  ].join(","));
  downloadBlob("\uFEFF" + [header.join(","), ...lines].join("\n"), `defectpredict_features_${currentScenarioKey}.csv`, "text/csv;charset=utf-8");
});

// --- Histogrammes SVG ---
function makeOverlaySvg(refHist, curHist, w = 175, h = 40, showLabels = false, labels = []) {
  const n = Math.max(refHist.length, 1);
  const padB = showLabels ? 24 : 2;
  const plotH = h - padB - 6;
  const maxV = Math.max(...refHist, ...curHist, 0.001);
  const bw = (w - 16) / n;
  let bars = "";
  for (let i = 0; i < n; i++) {
    const x = 8 + i * bw;
    const rh = Math.max(1.5, (refHist[i] / maxV) * plotH);
    const ch = Math.max(1.5, (curHist[i] / maxV) * plotH);
    const sub = Math.max(2.5, bw / 2 - 2);
    bars += `<rect x="${x.toFixed(1)}" y="${(h - padB - rh).toFixed(1)}" width="${sub.toFixed(1)}" height="${rh.toFixed(1)}" rx="2" fill="var(--ref-bar)" fill-opacity="0.9" />`;
    bars += `<rect x="${(x + sub + 1.5).toFixed(1)}" y="${(h - padB - ch).toFixed(1)}" width="${sub.toFixed(1)}" height="${ch.toFixed(1)}" rx="2" fill="var(--cur-bar)" fill-opacity="0.9" />`;
    if (showLabels && labels[i] && (n <= 6 || i % 2 === 0)) {
      bars += `<text x="${(x + bw / 2).toFixed(1)}" y="${h - 6}" text-anchor="middle" font-size="10" fill="var(--muted)">${labels[i]}</text>`;
    }
  }
  return `<svg width="${showLabels ? '100%' : w}" height="${h}" viewBox="0 0 ${w} ${h}" style="max-width:${w}px;display:block;">${bars}</svg>`;
}

function colorForThreshold(val, warn, crit, higherIsBetter) {
  if (higherIsBetter) {
    if (val >= warn) return "var(--ok)";
    if (val >= crit) return "var(--warn)";
    return "var(--crit)";
  }
  if (val < warn) return "var(--ok)";
  if (val < crit) return "var(--warn)";
  return "var(--crit)";
}

// --- KPI 4x2 ---
function renderKpis(sc) {
  const k = sc.kpis;
  const d = sc.drift || {};
  const q = d.data_quality || { status: "N/A", violated_rules_count: 0, total_rules: 47 };
  const driftPct = ((d.drift_share || 0) * 100);
  const qColor = q.status === "OK" ? "var(--ok)" : (q.status === "VIOLATION" ? "var(--crit)" : "var(--muted)");

  const t = DATA.thresholds || { accuracy_warning: 0.7495, accuracy_critical: 0.6995, recall_warning: 0.7751, recall_critical: 0.7251, f1_warning: 0.7766, f1_critical: 0.7266 };
  const srcNote = k.metrics_source || "";

  const cards = [
    { label: "Data Drift global", value: `${driftPct.toFixed(1)}%`, target: `${d.drifted_columns_count || 0} / ${d.total_columns || 27} colonnes (seuil < 25%)`, pct: Math.min(100, driftPct), color: colorForThreshold(driftPct, 25, 50, false) },
    { label: "Contrat schéma", value: `${q.status}`, target: `${q.violated_rules_count || 0} violation(s) / ${q.total_rules || 47} règles`, pct: q.status === "OK" ? 100 : 35, color: qColor },
    { label: "Accuracy modèle", value: `${(k.accuracy * 100).toFixed(1)}%`, target: `Seuil ≥ ${(t.accuracy_warning * 100).toFixed(1)}% · ${srcNote}`, pct: k.accuracy * 100, color: colorForThreshold(k.accuracy, t.accuracy_warning, t.accuracy_critical, true) },
    { label: "Macro Recall (prioritaire)", value: `${(k.macro_recall * 100).toFixed(1)}%`, target: `Seuil ≥ ${(t.recall_warning * 100).toFixed(1)}% · ${srcNote}`, pct: k.macro_recall * 100, color: colorForThreshold(k.macro_recall, t.recall_warning, t.recall_critical, true) },
    { label: "Macro F1-score", value: `${(k.macro_f1 * 100).toFixed(1)}%`, target: `Seuil ≥ ${(t.f1_warning * 100).toFixed(1)}% · ${srcNote}`, pct: k.macro_f1 * 100, color: colorForThreshold(k.macro_f1, t.f1_warning, t.f1_critical, true) },
    { label: "Latence API (p95)", value: `${k.latency_p95.toFixed(2)} s`, target: "Objectif SLA ≤ 2.0 s", pct: Math.min(100, (k.latency_p95 / 2.0) * 100), color: colorForThreshold(k.latency_p95, 1.5, 2.0, false) },
    { label: "Taux d'erreur API", value: `${k.error_rate.toFixed(1)}%`, target: "Objectif < 2% (critique > 5%)", pct: Math.min(100, (k.error_rate / 5.0) * 100), color: colorForThreshold(k.error_rate, 2.0, 5.0, false) },
    { label: "Disponibilité API", value: `${k.availability.toFixed(1)}%`, target: "Objectif SLA ≥ 99%", pct: k.availability, color: colorForThreshold(k.availability, 99.0, 97.0, true) },
  ];

  document.getElementById("kpi-grid").innerHTML = cards.map(c => `
    <div class="kpi-card">
      <div class="kpi-label">${c.label}</div>
      <div class="kpi-value" style="color:${c.color}">${c.value}</div>
      <div class="kpi-target">${c.target}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${c.pct.toFixed(1)}%; background:${c.color}"></div></div>
    </div>
  `).join("");
}

// --- Courbes d'évolution SVG ---
function renderTrendChart(sc) {
  const tl = sc.timeline;
  const W = 920, H = 220, padL = 48, padR = 20, padT = 18, padB = 30;
  const pw = W - padL - padR, ph = H - padT - padB;
  const n = tl.labels.length;

  let series = [], yMin = 0, yMax = 1, threshold = null, unit = "";
  if (currentChartMode === "ml") {
    const rw = (DATA.thresholds && DATA.thresholds.recall_warning) || 0.7751;
    yMin = 0.62; yMax = 0.90; threshold = { val: rw, label: `Seuil Recall = ${rw.toFixed(4)}` };
    series = [
      { name: "Accuracy", color: "#38bdf8", vals: tl.accuracy },
      { name: "Macro Recall", color: "#f43f5e", vals: tl.recall },
      { name: "Macro F1", color: "#f59e0b", vals: tl.f1 },
    ];
  } else if (currentChartMode === "drift") {
    yMin = 0; yMax = Math.max(55, Math.ceil(Math.max(...tl.drift_pct) / 10) * 10 + 5);
    threshold = { val: 25, label: "Seuil Warning = 25%" }; unit = "%";
    series = [{ name: "Data Drift (%)", color: "#f59e0b", vals: tl.drift_pct }];
  } else {
    yMin = 0; yMax = 2.4; threshold = { val: 2.0, label: "SLA Max = 2.0 s" }; unit = " s";
    series = [{ name: "Latence p95", color: "#10b981", vals: tl.latency }];
  }

  const xOf = i => padL + (i / Math.max(n - 1, 1)) * pw;
  const yOf = v => padT + (1 - (v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:240px;display:block;">`;
  for (let g = 0; g <= 4; g++) {
    const val = yMin + (g / 4) * (yMax - yMin);
    const y = yOf(val);
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--grid-line)" />`;
    svg += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="var(--muted)">${val.toFixed(currentChartMode === 'drift' ? 0 : 2)}${unit}</text>`;
  }
  for (let i = 0; i < n; i++) {
    svg += `<text x="${xOf(i).toFixed(1)}" y="${H - 8}" text-anchor="middle" font-size="11" fill="var(--muted)">${tl.labels[i]}</text>`;
  }
  if (threshold) {
    const ty = yOf(threshold.val);
    svg += `<line x1="${padL}" y1="${ty.toFixed(1)}" x2="${W - padR}" y2="${ty.toFixed(1)}" stroke="#ef4444" stroke-dasharray="6 4" stroke-width="1.5" />`;
    svg += `<text x="${W - padR}" y="${(ty - 5).toFixed(1)}" text-anchor="end" font-size="11" font-weight="600" fill="#ef4444">${threshold.label}</text>`;
  }
  series.forEach(s => {
    const pts = s.vals.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    if (series.length === 1) {
      const area = `${xOf(0).toFixed(1)},${yOf(yMin).toFixed(1)} ${pts} ${xOf(n - 1).toFixed(1)},${yOf(yMin).toFixed(1)}`;
      svg += `<polygon points="${area}" fill="${s.color}" fill-opacity="0.14" />`;
    }
    svg += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" />`;
    s.vals.forEach((v, i) => {
      svg += `<circle class="pt" cx="${xOf(i).toFixed(1)}" cy="${yOf(v).toFixed(1)}" r="4.5" fill="${s.color}" stroke="var(--surface)" stroke-width="1.5" data-label="${tl.labels[i]}" data-series="${s.name}" data-val="${v}${unit}" style="cursor:pointer" />`;
    });
  });
  svg += `</svg>`;

  document.getElementById("trend-chart").innerHTML = svg;
  document.getElementById("trend-legend").innerHTML = series.map(s => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join("") +
    (threshold ? `<span><i style="background:#ef4444"></i>${threshold.label}</span>` : "");

  const tip = document.getElementById("chart-tooltip");
  document.querySelectorAll("#trend-chart .pt").forEach(pt => {
    pt.addEventListener("mouseenter", e => {
      tip.innerHTML = `<strong>${pt.dataset.series}</strong> (${pt.dataset.label}) : <b>${pt.dataset.val}</b>`;
      tip.style.opacity = "1";
    });
    pt.addEventListener("mousemove", e => {
      tip.style.left = (e.clientX + 12) + "px";
      tip.style.top = (e.clientY - 28) + "px";
    });
    pt.addEventListener("mouseleave", () => { tip.style.opacity = "0"; });
  });
}

// --- Alertes & Classes ---
function renderAlerts(sc) {
  const al = sc.alerts || { overall_status: "OK", alerts: [], recommended_action: "" };
  const pill = document.getElementById("overall-status-pill");
  pill.className = `status-pill status-${al.overall_status}`;
  pill.textContent = al.overall_status;
  const hf = document.getElementById("health-fill");
  if (hf) {
    hf.style.width = al.overall_status === "OK" ? "98%" : (al.overall_status === "WARNING" ? "72%" : "58%");
  }
  document.getElementById("alerts-count-meta").textContent = `${(al.alerts || []).length} alerte(s)`;

  const listEl = document.getElementById("alert-list");
  if (!al.alerts || al.alerts.length === 0) {
    listEl.innerHTML = `<div class="alert-item OK"><div class="alert-head"><span>Aucune alerte active</span><span>OK</span></div><div>Toutes les métriques sont conformes aux seuils de qualité et de fiabilité.</div></div>`;
  } else {
    listEl.innerHTML = al.alerts.map(a => `
      <div class="alert-item ${a.severity}">
        <div class="alert-head"><span>${a.metric}</span><span>${a.severity} • ${a.value}</span></div>
        <div>${a.message} <span style="color:var(--muted)">(seuil : ${a.threshold})</span></div>
      </div>
    `).join("");
  }
}

function renderClasses() {
  const maxPct = Math.max(...DATA.classes.map(c => c.pct), 1);
  document.getElementById("ref-rows-meta").textContent = `${DATA.reference_rows} train • 389 test`;
  document.getElementById("class-chart").innerHTML = DATA.classes.map(c => `
    <div class="class-row">
      <span>${c.label}${c.rare ? '<span class="rare-tag">RARE</span>' : ''}</span>
      <div class="class-bar"><div class="class-fill" style="width:${((c.pct / maxPct) * 100).toFixed(1)}%"></div></div>
      <span style="text-align:right; color:var(--muted)">${c.count} (${c.pct}%) · ${c.test_count} test</span>
    </div>
  `).join("");
}

// --- Qualité des données ---
function renderQuality(sc) {
  const q = (sc.drift && sc.drift.data_quality) || { status: "OK", total_rules: 47, violated_rules_count: 0, missing_values: 0 };
  document.getElementById("quality-grid").innerHTML = `
    <div class="q-box">
      <div class="q-title">Règles physiques (schema.py)</div>
      <div class="q-val" style="color:${q.status === 'OK' ? 'var(--ok)' : 'var(--crit)'}">${q.total_rules - (q.violated_rules_count || 0)} / ${q.total_rules} OK</div>
      <div class="q-desc">${q.missing_values || 0} valeur(s) manquante(s) détectée(s).</div>
    </div>
    <div class="q-box">
      <div class="q-title">Anomalies connues (train)</div>
      <div class="q-val" style="color:var(--warn)">2 lignes</div>
      <div class="q-desc">row_id 518 & 591 (K_Scatch, luminosité incohérente — conservées).</div>
    </div>
    <div class="q-box">
      <div class="q-title">Sensibilité classes rares</div>
      <div class="q-val" style="color:var(--warn)">±7 à 9 pts</div>
      <div class="q-desc">Test : Dirtiness (11) & Stains (14) — 1 erreur pèse lourd sur le rappel.</div>
    </div>
    <div class="q-box">
      <div class="q-title">Redondances suivies</div>
      <div class="q-val" style="color:var(--primary)">9 variables</div>
      <div class="q-desc">Ex. LogOfAreas = log10(Pixels_Areas), A400 = 1 - A300.</div>
    </div>
  `;
}

// --- Tableau triable + modale ---
function renderTable(sc) {
  const q = document.getElementById("search-input").value.trim().toLowerCase();
  const driftedCount = sc.features.filter(f => f.drifted).length;
  const stableCount = sc.features.length - driftedCount;
  const catCount = sc.features.filter(f => f.type === "cat").length;

  document.querySelector('[data-filter="all"]').textContent = `Toutes (${sc.features.length})`;
  document.querySelector('[data-filter="drifted"]').textContent = `En dérive (${driftedCount})`;
  document.querySelector('[data-filter="stable"]').textContent = `Stables (${stableCount})`;
  document.querySelector('[data-filter="cat"]').textContent = `Catégorielles (${catCount})`;

  let rows = sc.features.filter(f => {
    if (currentFilter === "drifted" && !f.drifted) return false;
    if (currentFilter === "stable" && f.drifted) return false;
    if (currentFilter === "cat" && f.type !== "cat") return false;
    if (q && !f.name.toLowerCase().includes(q)) return false;
    return true;
  });

  rows.sort((a, b) => {
    let va = a[sortKey], vb = b[sortKey];
    if (sortKey === "shift_pct") { va = Math.abs(va); vb = Math.abs(vb); }
    if (sortKey === "drifted") { va = va ? 1 : 0; vb = vb ? 1 : 0; }
    if (typeof va === "string") return sortDir === "asc" ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortDir === "asc" ? va - vb : vb - va;
  });

  document.getElementById("features-tbody").innerHTML = rows.map(f => {
    const shiftCls = Math.abs(f.shift_pct) < 1 ? "shift-flat" : (f.shift_pct > 0 ? "shift-pos" : "shift-neg");
    const shiftTxt = `${f.shift_pct > 0 ? "+" : ""}${f.shift_pct.toFixed(1)}%`;
    return `
      <tr data-feature="${f.name}">
        <td><strong>${f.name}</strong></td>
        <td><span class="type-badge type-${f.type}">${f.type === "cat" ? "catégoriel" : "numérique"}</span></td>
        <td>${makeOverlaySvg(f.ref_hist, f.cur_hist)}</td>
        <td style="color:var(--muted)">${f.ref_mean} → <span style="color:var(--text)">${f.cur_mean}</span></td>
        <td class="${shiftCls}">${shiftTxt}</td>
        <td>${f.score ? f.score.toFixed(4) : "—"}</td>
        <td><span class="drift-badge ${f.drifted ? "drift-yes" : "drift-no"}">${f.drifted ? "Dérive détectée" : "Stable"}</span></td>
      </tr>
    `;
  }).join("");

  document.querySelectorAll("#features-tbody tr").forEach(tr => {
    tr.addEventListener("click", () => {
      const f = sc.features.find(x => x.name === tr.dataset.feature);
      if (f) openModal(f);
    });
  });
}

function openModal(f) {
  document.getElementById("modal-type-tag").textContent = `${f.type === "cat" ? "VARIABLE CATÉGORIELLE" : "VARIABLE NUMÉRIQUE"} • ${f.drifted ? "DÉRIVE DÉTECTÉE" : "STABLE"}`;
  document.getElementById("modal-title").textContent = f.name;
  document.getElementById("modal-chart").innerHTML =
    `<div class="legend" style="margin-bottom:8px;"><span><i style="background:var(--ref-bar)"></i>Référence (X_train)</span><span><i style="background:var(--cur-bar)"></i>Courant</span><span style="margin-left:auto;">Score : <strong>${f.score.toFixed(4)}</strong></span></div>` +
    makeOverlaySvg(f.ref_hist, f.cur_hist, 700, 210, true, f.bin_labels);

  const rs = f.ref_stats, cs = f.cur_stats;
  document.getElementById("modal-stats-table").innerHTML = `
    <thead><tr><th>Statistique</th><th>Référence (X_train)</th><th>Courant</th></tr></thead>
    <tbody>
      <tr><td>Minimum</td><td>${rs.min}</td><td>${cs.min}</td></tr>
      <tr><td>25e percentile (Q1)</td><td>${rs.p25}</td><td>${cs.p25}</td></tr>
      <tr><td><strong>Médiane</strong></td><td><strong>${rs.median}</strong></td><td><strong>${cs.median}</strong></td></tr>
      <tr><td>Moyenne (Δ ${f.shift_pct > 0 ? "+" : ""}${f.shift_pct}%)</td><td>${rs.mean}</td><td>${cs.mean}</td></tr>
      <tr><td>Écart-type</td><td>${rs.std}</td><td>${cs.std}</td></tr>
      <tr><td>75e percentile (Q3)</td><td>${rs.p75}</td><td>${cs.p75}</td></tr>
      <tr><td>Maximum</td><td>${rs.max}</td><td>${cs.max}</td></tr>
    </tbody>
  `;
  document.getElementById("modal-rule-box").innerHTML =
    `<strong>Règle physique (<code>src/data/schema.py</code>) :</strong> ${f.rule}<br/><br/><strong>Note métier :</strong> ${f.note}`;
  document.getElementById("detail-modal").classList.add("open");
}

document.getElementById("modal-close").addEventListener("click", () => document.getElementById("detail-modal").classList.remove("open"));
document.getElementById("detail-modal").addEventListener("click", e => {
  if (e.target.id === "detail-modal") e.currentTarget.classList.remove("open");
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape") document.getElementById("detail-modal").classList.remove("open");
});

// --- Render all ---
function renderAll() {
  const sc = DATA.scenarios[currentScenarioKey];
  document.getElementById("scenario-subtitle").textContent = sc.subtitle;
  const fm = document.getElementById("footer-model");
  if (fm) fm.textContent = `${DATA.model_name} (${DATA.dataset_version})`;
  document.getElementById("raw-evidently-link").setAttribute("href", sc.raw_report_link);
  renderKpis(sc);
  renderTrendChart(sc);
  renderAlerts(sc);
  renderQuality(sc);
  renderTable(sc);
}

// --- Événements ---
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentScenarioKey = btn.dataset.scenario;
    renderAll();
  });
});

document.querySelectorAll("[data-chart]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-chart]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentChartMode = btn.dataset.chart;
    renderTrendChart(DATA.scenarios[currentScenarioKey]);
  });
});

document.querySelectorAll("[data-filter]").forEach(chip => {
  chip.addEventListener("click", () => {
    document.querySelectorAll("[data-filter]").forEach(c => c.classList.remove("active"));
    chip.classList.add("active");
    currentFilter = chip.dataset.filter;
    renderTable(DATA.scenarios[currentScenarioKey]);
  });
});

document.querySelectorAll("th.sortable").forEach(th => {
  th.addEventListener("click", () => {
    const key = th.dataset.sort;
    if (sortKey === key) { sortDir = sortDir === "desc" ? "asc" : "desc"; }
    else { sortKey = key; sortDir = key === "name" || key === "type" ? "asc" : "desc"; }
    renderTable(DATA.scenarios[currentScenarioKey]);
  });
});

document.getElementById("search-input").addEventListener("input", () => {
  renderTable(DATA.scenarios[currentScenarioKey]);
});

renderClasses();
renderAll();
</script>
</body>
</html>
"""


def main() -> None:
    generate_dashboard()


if __name__ == "__main__":
    main()
