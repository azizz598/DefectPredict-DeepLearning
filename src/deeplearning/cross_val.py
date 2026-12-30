"""Validation croisée StratifiedKFold (5 folds) sans fuite de données sur X_train.

Dans chaque fold, `fit_classifier` ne voit que les 4 folds d'entraînement : préprocesseur,
poids de classes, Autoencoder et choix du nombre d'époques (validation interne) en sont
tirés. Le 5e fold ne sert qu'à noter le modèle terminé. `X_test` n'est jamais utilisé.

Chaque fold est entraîné avec plusieurs graines (`CV_SEEDS`) pour mesurer la stabilité.

C'est ce score, et non celui du test, qui désigne le meilleur modèle Deep Learning.
Les folds sont les mêmes que ceux de XGBoost (`src/models/data_loader.py`).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from src.deeplearning.config import (
    AE_CLASSIFIER_CONFIG,
    CV_CONFIG,
    CV_SEEDS,
    DL_REPORTS_DIR,
    INNER_VALIDATION_SIZE,
    MLP_CONFIG,
)
from src.deeplearning.data import encode_labels, load_train_test_dataframes
from src.deeplearning.training import CANDIDATES, fit_classifier
from src.deeplearning.utils import compute_classification_metrics, log_mlflow_run_safe

CV_RESULTS_PATH = DL_REPORTS_DIR / "cv_5fold_results.json"


METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "balanced_accuracy"]


def _aggregate(runs: list[dict]) -> dict:
    """Moyenne, écart-type entre folds (graines moyennées) et entre graines (folds moyennés)."""
    df = pd.DataFrame(runs)
    return {
        k: {
            "mean": round(float(df[k].mean()), 4),
            "std": round(float(df.groupby("fold")[k].mean().std(ddof=0)), 4),
            "std_seeds": round(float(df.groupby("seed")[k].mean().std(ddof=0)), 4),
        }
        for k in METRICS
    }


def evaluate_fold(
    name: str, X: pd.DataFrame, y: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray,
    fold: int, seed: int,
) -> dict:
    """Entraîne sur `tr_idx`, note sur `va_idx`."""
    torch.set_num_threads(1)  # un entraînement par processus : évite de surcharger le PC
    result = fit_classifier(name, X.iloc[tr_idx], y[tr_idx], seed=seed + fold)
    metrics = compute_classification_metrics(
        y[va_idx], result.predict(X.iloc[va_idx]), f"{name}_fold{fold}_seed{seed}"
    )
    kept = {k: v for k, v in metrics.items() if k not in ("per_class_report", "confusion_matrix")}
    return {**kept, "fold": fold, "seed": seed, "best_epoch": result.best_epoch}


def experiment_config() -> dict:
    """Réglages dont dépendent les scores : permet de détecter un rapport périmé."""
    return {
        "cv": CV_CONFIG,
        "seeds": CV_SEEDS,
        "inner_validation_size": INNER_VALIDATION_SIZE,
        "mlp": MLP_CONFIG,
        "ae_classifier": AE_CLASSIFIER_CONFIG,
        "candidates": CANDIDATES,
    }


def select_best_candidate(cv_report: dict) -> str:
    """Meilleur candidat selon le F1 macro moyen de la validation croisée uniquement."""
    models = cv_report["models"]
    return max(models, key=lambda name: models[name]["summary"]["f1_macro"]["mean"])


def load_or_run_cv() -> dict:
    """Relit le rapport s'il correspond aux réglages actuels, sinon relance la validation."""
    if CV_RESULTS_PATH.exists():
        report = json.loads(CV_RESULTS_PATH.read_text(encoding="utf-8"))
        if report.get("config") == experiment_config():
            return report
    return run_stratified_cv()


def run_stratified_cv(jobs: int = 6) -> dict:
    """Exécute la validation croisée stratifiée sur `X_train`."""
    X_train, y_train_s, _, _ = load_train_test_dataframes()
    y_train = encode_labels(y_train_s)
    folds = list(StratifiedKFold(**CV_CONFIG).split(X_train, y_train))

    tasks = [
        (name, fold, seed)
        for name in CANDIDATES for seed in CV_SEEDS for fold in range(1, len(folds) + 1)
    ]
    runs = Parallel(n_jobs=jobs, verbose=1)(
        delayed(evaluate_fold)(name, X_train, y_train, *folds[fold - 1], fold, seed)
        for name, fold, seed in tasks
    )
    runs_by_model: dict[str, list[dict]] = {name: [] for name in CANDIDATES}
    for (name, _, _), run in zip(tasks, runs):
        runs_by_model[name].append(run)

    report = {
        "n_splits": CV_CONFIG["n_splits"],
        "seeds": CV_SEEDS,
        "train_samples": int(len(X_train)),
        "config": experiment_config(),
        "models": {
            name: {"label": CANDIDATES[name]["label"], "summary": _aggregate(r), "runs": r}
            for name, r in runs_by_model.items()
        },
    }
    report["best_candidate"] = select_best_candidate(report)

    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CV_RESULTS_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )

    for name, info in report["models"].items():
        log_mlflow_run_safe(
            run_name=f"CV5Fold_{name}",
            params={"n_splits": CV_CONFIG["n_splits"], "model": name, **CANDIDATES[name]},
            metrics={f"cv_{m}_mean": v["mean"] for m, v in info["summary"].items()},
            artifacts=[CV_RESULTS_PATH],
        )
        f1 = info["summary"]["f1_macro"]
        print(f"{name:<24} F1 macro CV = {f1['mean']:.4f} ± {f1['std']:.4f} (graines ± {f1['std_seeds']:.4f})")
    print(f"Meilleur candidat (validation croisée) : {report['best_candidate']}")
    return report


if __name__ == "__main__":
    run_stratified_cv()
