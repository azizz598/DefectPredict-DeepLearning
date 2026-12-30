"""Recherche d'hyperparamètres du MLP, par validation croisée sur `X_train` uniquement.

1. Exploration : `N_CONFIGS` réglages tirés au hasard (graine fixe), notés sur les 5 folds
   de `CV_CONFIG` avec une graine d'entraînement.
2. Confirmation : les `N_FINALISTS` meilleurs et le MLP de départ sont renotés avec
   plusieurs graines, pour ne pas retenir un réglage seulement chanceux.

Le gagnant est celui qui a le meilleur F1 macro moyen à l'étape 2. `X_test` n'est jamais
chargé dans un calcul. Le gagnant est ensuite recopié dans `CANDIDATES["mlp_tuned"]`.

Sorties dans `reports/deeplearning/` : `mlp_tuning.csv`, `mlp_tuning_results.json`.

Usage : python -m src.deeplearning.tune_mlp [--jobs 6]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold

from src.deeplearning.config import CV_CONFIG, DL_REPORTS_DIR, MLP_CONFIG
from src.deeplearning.data import encode_labels, load_train_test_dataframes
from src.deeplearning.training import CANDIDATES, fit_classifier
from src.deeplearning.utils import log_mlflow_run_safe

N_CONFIGS = 40
N_FINALISTS = 5
SEARCH_SEED = 42
CONFIRMATION_SEEDS = [142, 242, 342]  # différentes de la graine d'exploration
BASELINE = "mlp_ce"

SEARCH_SPACE = {
    "hidden_dims": [[64], [128], [256], [512], [128, 64], [256, 128], [128, 64, 32], [256, 128, 64]],
    "dropout": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    "lr": [3e-4, 1e-3, 2e-3, 5e-3],
    "weight_decay": [1e-5, 1e-4, 1e-3, 1e-2],
    "batch_size": [32, 64, 128],
    "loss": ["ce", "focal"],
    "weight_power": [0.0, 0.25, 0.5],
}


def sample_specs(n_configs: int = N_CONFIGS) -> dict[str, dict]:
    """Tire des réglages distincts et les décrit comme des candidats de `training.py`."""
    specs = {}
    for i, p in enumerate(ParameterSampler(SEARCH_SPACE, n_configs, random_state=SEARCH_SEED), 1):
        params = dict(p)
        name = f"config_{i:02d}"
        specs[name] = {
            "label": name, "kind": "mlp",
            "loss": params.pop("loss"), "weight_power": params.pop("weight_power"),
            "params": params,
        }
    return specs


def score_fold(spec: dict, X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, va: np.ndarray, seed: int) -> float:
    """F1 macro sur un fold que le modèle n'a pas vu."""
    torch.set_num_threads(1)  # un processus par entraînement : évite de surcharger le PC
    result = fit_classifier(spec, X.iloc[tr], y[tr], seed=seed, device=torch.device("cpu"))
    return float(f1_score(y[va], result.predict(X.iloc[va]), average="macro", zero_division=0))


def cross_validate(
    specs: dict[str, dict], X: pd.DataFrame, y: np.ndarray, seeds: list[int], jobs: int
) -> dict[str, np.ndarray]:
    """Scores de forme (graines, folds) pour chaque réglage."""
    folds = list(StratifiedKFold(**CV_CONFIG).split(X, y))
    tasks = [(n, s, f) for n in specs for s in range(len(seeds)) for f in range(len(folds))]
    scores = Parallel(n_jobs=jobs, verbose=5)(
        delayed(score_fold)(specs[n], X, y, *folds[f], seeds[s] + f + 1) for n, s, f in tasks
    )
    out = {n: np.zeros((len(seeds), len(folds))) for n in specs}
    for (n, s, f), value in zip(tasks, scores):
        out[n][s, f] = value
    return out


def describe(spec: dict) -> dict:
    return {**{k: MLP_CONFIG[k] for k in ("hidden_dims", "dropout", "lr", "weight_decay", "batch_size")},
            **spec.get("params", {}), "loss": spec["loss"], "weight_power": spec["weight_power"]}


def run_tuning(jobs: int = 6) -> dict:
    X, y_s, _, _ = load_train_test_dataframes()
    y = encode_labels(y_s)
    specs = {BASELINE: CANDIDATES[BASELINE], **sample_specs()}

    exploration = cross_validate(specs, X, y, [SEARCH_SEED], jobs)
    ranking = sorted(sample_specs(), key=lambda n: exploration[n].mean(), reverse=True)
    finalists = {n: specs[n] for n in [BASELINE, *ranking[:N_FINALISTS]]}
    confirmation = cross_validate(finalists, X, y, CONFIRMATION_SEEDS, jobs)
    best = max(finalists, key=lambda n: confirmation[n].mean())

    rows = [
        {
            "config": n, **describe(specs[n]),
            "cv_f1_exploration": round(float(exploration[n].mean()), 4),
            "cv_f1_confirmation": round(float(confirmation[n].mean()), 4) if n in confirmation else None,
        }
        for n in specs
    ]
    DL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("cv_f1_exploration", ascending=False).to_csv(
        DL_REPORTS_DIR / "mlp_tuning.csv", index=False, lineterminator="\n"
    )
    report = {
        "selection": "F1 macro moyen en validation croisée, X_train uniquement",
        "n_configs": N_CONFIGS,
        "exploration_seed": SEARCH_SEED,
        "confirmation_seeds": CONFIRMATION_SEEDS,
        "best_config": best,
        "best_settings": describe(specs[best]),
        "finalists": {
            n: {
                "f1_macro_mean": round(float(v.mean()), 4),
                "f1_macro_std_folds": round(float(v.mean(axis=0).std()), 4),
                "f1_macro_std_seeds": round(float(v.mean(axis=1).std()), 4),
                "f1_macro_by_seed": [round(float(x), 4) for x in v.mean(axis=1)],
            }
            for n, v in confirmation.items()
        },
    }
    out_path = DL_REPORTS_DIR / "mlp_tuning_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    for row in rows:
        log_mlflow_run_safe(
            run_name=f"Tuning_{row['config']}",
            params=describe(specs[row["config"]]),
            metrics={k: v for k, v in row.items() if k.startswith("cv_f1") and v is not None},
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=6, help="entraînements en parallèle")
    run_tuning(jobs=parser.parse_args().jobs)
