# DefectPredict – Deep Learning

Classification de 7 types de défauts sur des tôles d'acier (UCI Steel Plates Faults) avec des réseaux de neurones PyTorch, comparés à un modèle XGBoost.

**Question étudiée :** sur un petit jeu de données tabulaires, le Deep Learning fait-il mieux que XGBoost ?

**Réponse :** non. Le meilleur réseau (un MLP) atteint un F1 macro de 0.783 en validation croisée, contre 0.817 pour XGBoost.

**Voir les résultats sans rien installer :** [ouvrir le notebook dans Google Colab](https://colab.research.google.com/github/azizz598/DefectPredict-DeepLearning/blob/main/DefectPredict_DeepLearning_Colab.ipynb). Les figures y sont déjà affichées.

Ce dépôt prolonge le projet MLOps [DefectPredict](https://github.com/azizz598/DefectPredict), dont il reprend les données, le modèle XGBoost, l'API et le monitoring.

## Résultats

| Modèle | F1 macro (validation croisée) | F1 macro (test) | Accuracy (test) |
|---|---|---|---|
| **XGBoost** (référence) | **0.817 ± 0.023** | **0.827** | **0.799** |
| **MLP réglé** (meilleur réseau) | **0.783 ± 0.015** | 0.769 | 0.730 |
| MLP de départ | 0.776 ± 0.024 | 0.764 | 0.746 |
| MLP (Focal, poids racine) | 0.741 ± 0.010 | 0.764 | 0.730 |
| MLP (CrossEntropy équilibrée) | 0.725 ± 0.005 | 0.750 | 0.730 |
| MLP (Focal équilibrée) | 0.655 ± 0.017 | 0.673 | 0.650 |
| Autoencoder + MLP | 0.587 ± 0.014 | 0.612 | 0.602 |

`±` : écart-type entre les 5 folds. Les réseaux sont évalués avec 3 graines par fold.

![Scores de test de XGBoost et des réseaux de neurones](reports/deeplearning/comparison_models.png)

L'analyse complète et les limites sont dans [docs/deep_learning.md](docs/deep_learning.md).

## Méthode

- **Données :** 1 941 tôles, 27 variables, 7 classes déséquilibrées. 1 552 lignes d'entraînement et 389 de test (découpage stratifié).
- **Modèles :** MLP, autoencoder, et MLP branché sur l'encodeur de l'autoencoder.
- **Réglage du MLP :** 40 réglages tirés au hasard, puis les 5 meilleurs confirmés avec 3 autres graines.
- **Pas de fuite de données :** prétraitement, poids de classes, autoencoder et nombre d'époques sont ajustés sur les seules données d'entraînement. Le meilleur réseau est choisi en validation croisée ; le test ne sert qu'à noter les modèles terminés.
- **Autres usages de l'autoencoder :** visualisation des données (PCA, t-SNE) et détection d'un data drift simulé.

## Installation (Windows, PowerShell, Python 3.11)

```powershell
git clone https://github.com/azizz598/DefectPredict-DeepLearning.git
cd DefectPredict-DeepLearning
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-ml.txt -r requirements-dl.txt
dvc repro
python -m pytest -q
```

Si l'activation est bloquée : `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

`dvc repro` télécharge les données depuis UCI, les vérifie par SHA-256 et crée les fichiers train et test. Les données ne sont pas dans Git.

## Refaire les expériences

```powershell
python -m src.deeplearning.train_mlp             # courbes d'apprentissage du MLP
python -m src.deeplearning.train_autoencoder     # autoencoder et data drift
python -m src.deeplearning.visualize_embeddings  # PCA et t-SNE
python -m src.deeplearning.train_ae_classifier   # autoencoder + MLP
python -m src.deeplearning.tune_mlp              # réglage du MLP (facultatif, environ 10 min)
python -m src.deeplearning.cross_val             # validation croisée (environ 4 min)
python -m src.deeplearning.compare_models        # comparaison finale avec XGBoost
```

Les résultats sont écrits dans `reports/deeplearning/` et les modèles dans `models/deeplearning/`. Les essais sont suivis dans MLflow :

```powershell
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

## Utiliser les modèles

```powershell
uvicorn src.api.main:app --reload
```

Dans http://127.0.0.1:8000/docs, `/predict` utilise XGBoost et `/predict-dl` le meilleur réseau. `/predict-dl` fonctionne en local, pas encore dans l'image Docker. Détails : [docs/api.md](docs/api.md).

## Structure

```
DefectPredict-DeepLearning/
├── src/deeplearning/        # réseaux, entraînement, réglage, comparaison
├── src/data/                # pipeline de données
├── src/models/              # XGBoost et autres modèles classiques
├── src/api/                 # API FastAPI
├── src/monitoring/          # data drift, alertes, métriques
├── models/                  # modèles entraînés
├── reports/deeplearning/    # résultats et figures du Deep Learning
├── reports/ml/              # résultats des modèles classiques
├── docs/                    # documentation
├── tests/                   # tests automatiques
├── dvc.yaml, params.yaml    # pipeline de données et paramètres
└── requirements*.txt        # dépendances par partie
```

## Documentation

| Sujet | Document |
|---|---|
| Deep Learning : architectures, méthode, résultats | [docs/deep_learning.md](docs/deep_learning.md) |
| Deep Learning : rôle de chaque script, notebook Colab | [README_DEEPLEARNING.md](README_DEEPLEARNING.md) |
| Données : contrat, pipeline, qualité | [contrat](docs/data_contract.md), [pipeline](docs/data_pipeline.md), [qualité](reports/data_quality_report.md) |
| Modèles classiques et MLflow | [docs/ml_tracking.md](docs/ml_tracking.md) |
| API | [docs/api.md](docs/api.md) |
| Monitoring | [README_MONITORING.md](README_MONITORING.md) |

## Équipe

| Partie | Responsable |
|---|---|
| Données et pipeline | Aziz Jlassi |
| Modèles classiques et MLflow | Hadil Mansour |
| API, Docker et CI | Roudaina Mdoukhi |
| Monitoring | Sandra Aifa |
| Deep Learning | Équipe DefectPredict |

Pour contribuer : créer une branche, ouvrir une pull request vers `main`, et ne jamais commiter de secret (`.env`).

Source des données : Buscema, Terzi et Tastle, *Steel Plates Faults*, UCI Machine Learning Repository (id 198).
