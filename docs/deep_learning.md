# Module Deep Learning — DefectPredict

## 1. Objectif
Enrichir **DefectPredict** (classification de 7 défauts sur tôles d'acier *UCI Steel Plates Faults*) avec des approches **Deep Learning (PyTorch)** tout en conservant le pipeline ML/MLOps d'origine intact et en comparant honnêtement les résultats face à la baseline **`XGB_Reg_27_SqrtBalanced`**.

## 2. Architectures implémentées (`src/deeplearning/models.py`)
* **`DefectMLP`** : réseau tabulaire régularisé (`Linear → BatchNorm1d → SiLU → Dropout`) avec couches `[128, 64, 32] → 7`.
* **`FocalLoss`** : perte multiclasse pondérée ($\gamma = 2.0$) pour améliorer le recall sur les classes minoritaires (`Dirtiness`, `Stains`).
* **`DefectAutoencoder`** : autoencodeur symétrique (`27 → 20 → 8 → 20 → 27`) utilisé à la fois pour :
  * la **détection de Data Drift** multivariée via l'erreur de reconstruction (`MSE`),
  * l'**extraction de représentations latentes** (embeddings 8D).
* **`AEClassifier` (`Autoencoder + MLP`)** : réutilise l'encodeur pré-entraîné de `DefectAutoencoder` (8D) suivi d'une tête MLP `[32, 16] → 7`.

## 3. Méthodologie expérimentale (anti-fuite)
* Même dataset (1 941 lignes, 27 variables, 7 classes) et même split stratifié 80/20 (`random_state=42`).
* Prétraitement (`médiane + log1p + StandardScaler`) ajusté **uniquement** sur `X_train` (ou sur chaque fold d'entraînement en validation croisée).
* **Validation croisée `StratifiedKFold` (5 folds)** (`src/deeplearning/cross_val.py`) sur `X_train` uniquement : le scaler, les poids de classes et l'Autoencoder sont ajustés à l'intérieur de chaque fold.
* **Jeu de test (`X_test`, 389 lignes)** réservé à l'évaluation finale (`src/deeplearning/compare_models.py`).
* **Visualisation des embeddings** (`src/deeplearning/visualize_embeddings.py`) : projections 2D **PCA** et **t-SNE** + score de silhouette.

## 4. Commandes d'exécution
```powershell
pip install -r requirements-dl.txt
python -m src.deeplearning.train_mlp
python -m src.deeplearning.train_autoencoder
python -m src.deeplearning.train_ae_classifier
python -m src.deeplearning.cross_val
python -m src.deeplearning.visualize_embeddings
python -m src.deeplearning.compare_models
```

## 5. Intégration MLOps
* **MLflow** : journalisation automatique des runs (`CV5Fold_*`, `AEClassifier_*`, `Compare_*`) via `src/utils/mlflow_config.py`.
* **FastAPI** : endpoint optionnel `POST /predict-dl` dans `src/api/main.py` (actif dès qu'un checkpoint `models/deeplearning/best_dl_model.pt` ou `mlp_best.pt` est présent).
* **Tests** : `pytest tests/test_deeplearning.py`.
