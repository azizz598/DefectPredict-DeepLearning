# Module Deep Learning — DefectPredict

## 1. Objectif
Enrichir **DefectPredict** (classification de 7 défauts sur tôles d'acier *UCI Steel Plates Faults*) avec des approches **Deep Learning (PyTorch)** tout en conservant le pipeline ML/MLOps d'origine intact et en comparant honnêtement les résultats face à la baseline **`XGB_Reg_27_SqrtBalanced`**.

## 2. Architectures implémentées (`src/deeplearning/models.py`)
* **`DefectMLP`** : réseau tabulaire régularisé (`Linear → BatchNorm1d → SiLU → Dropout`) avec couches `[128, 64, 32] → 7` au départ, puis `[512] → 7` après réglage.
* **`FocalLoss`** : perte multiclasse pondérée ($\gamma = 2.0$) pour améliorer le recall sur les classes minoritaires (`Dirtiness`, `Stains`).
* **`DefectAutoencoder`** : autoencodeur symétrique (`27 → 20 → 8 → 20 → 27`) utilisé à la fois pour :
  * la **détection de Data Drift** multivariée via l'erreur de reconstruction (`MSE`),
  * l'**extraction de représentations latentes** (embeddings 8D).
* **`AEClassifier` (`Autoencoder + MLP`)** : réutilise l'encodeur pré-entraîné de `DefectAutoencoder` (8D) suivi d'une tête MLP `[32, 16] → 7`.

## 3. Méthodologie expérimentale (anti-fuite)
* Même dataset (1 941 lignes, 27 variables, 7 classes) et même split stratifié 80/20 (`random_state=42`).
* Prétraitement (`médiane + log1p + StandardScaler`) ajusté **uniquement** sur `X_train` (ou sur chaque fold d'entraînement en validation croisée).
* **Validation croisée `StratifiedKFold` (5 folds)** (`src/deeplearning/cross_val.py`) sur `X_train` uniquement : le scaler, les poids de classes et l'Autoencoder sont ajustés à l'intérieur de chaque fold.
* **Nombre d'époques** choisi sur une validation interne stratifiée (15 % des données d'entraînement, `src/deeplearning/training.py`), puis réentraînement sur toutes les données d'entraînement. Ni le fold noté ni `X_test` n'interviennent dans ce choix.
* **Hyperparamètres du MLP** (`src/deeplearning/tune_mlp.py`) : 40 réglages tirés au hasard et notés en validation croisée, puis les 5 meilleurs renotés avec 3 autres graines.
* **Meilleur modèle Deep Learning** désigné par le F1 macro moyen en validation croisée, sur les mêmes 5 folds que XGBoost et avec 3 graines par fold.
* **Jeu de test (`X_test`, 389 lignes)** réservé à la notation des modèles terminés (`src/deeplearning/compare_models.py`). `tests/test_deeplearning.py` vérifie ces règles.
* **Visualisation des embeddings** (`src/deeplearning/visualize_embeddings.py`) : projections 2D **PCA** et **t-SNE** + score de silhouette.

## 4. Résultats

| Modèle | F1 macro (validation croisée) | F1 macro (test) | Recall macro (test) | Accuracy (test) |
|---|---|---|---|---|
| **XGBoost** (`XGB_Reg_27_SqrtBalanced`) | **0.8172 ± 0.0228** | **0.8266** | **0.8251** | **0.7995** |
| **MLP réglé** | 0.7833 ± 0.0147 | 0.7695 | 0.7884 | 0.7301 |
| MLP (CrossEntropy) | 0.7756 ± 0.0239 | 0.7642 | 0.7602 | 0.7455 |
| MLP (Focal, poids racine) | 0.7411 ± 0.0101 | 0.7644 | 0.8197 | 0.7301 |
| MLP (CrossEntropy équilibrée) | 0.7251 ± 0.0050 | 0.7498 | 0.8127 | 0.7301 |
| MLP (Focal équilibrée) | 0.6549 ± 0.0172 | 0.6727 | 0.7849 | 0.6504 |
| Autoencoder + MLP (Focal équilibrée) | 0.5866 ± 0.0139 | 0.6115 | 0.7530 | 0.6015 |

`±` : écart-type entre les 5 folds. Réseaux : moyenne de 3 graines (écart entre graines inférieur à 0.01, voir `cv_5fold_results.json`). XGBoost : une graine.

* **Modèle Deep Learning retenu :** MLP réglé (une couche de 512 neurones, dropout 0.4, learning rate 0.002, lots de 32, poids de classes légers). Il ne dépasse pas XGBoost.
* **Apport du réglage :** +0.011 à l'étape de confirmation (0.7854 contre 0.7746, `mlp_tuning_results.json`), +0.008 dans le tableau ci-dessus. Les 5 finalistes, d'architectures très différentes, se tiennent entre 0.774 et 0.785 : le MLP semble proche de son plafond dans cet espace de recherche.
* **Pondération des classes :** une pondération forte augmente le recall de `Dirtiness` et `Pastry`, mais dégrade nettement `Other_Faults`. Une pondération légère donne le meilleur compromis.
* **Autoencoder + MLP :** l'approche la moins performante. Le recall de `Other_Faults` tombe à 0.16 sur le test. Ses hyperparamètres n'ont pas été réglés.
* **Limites :** le score de validation croisée du MLP réglé est légèrement optimiste, car les mêmes folds ont servi à choisir ses réglages (c'est aussi le cas de XGBoost). Le test ne contient que 11 lignes `Dirtiness` et 14 lignes `Stains` : les scores par classe y sont instables. Le modèle XGBoost a été retenu par l'équipe ML en tenant compte aussi de ses scores de test.

## 5. Commandes d'exécution
```powershell
pip install -r requirements-dl.txt
python -m src.deeplearning.train_mlp
python -m src.deeplearning.train_autoencoder
python -m src.deeplearning.train_ae_classifier
python -m src.deeplearning.tune_mlp      # facultatif, environ 10 minutes
python -m src.deeplearning.cross_val
python -m src.deeplearning.visualize_embeddings
python -m src.deeplearning.compare_models
```

## 6. Intégration MLOps
* **MLflow** : journalisation automatique des runs (`CV5Fold_*`, `AEClassifier_*`, `Compare_*`) via `src/utils/mlflow_config.py`.
* **FastAPI** : endpoint optionnel `POST /predict-dl` dans `src/api/main.py` (actif dès qu'un checkpoint `models/deeplearning/best_dl_model.pt` ou `mlp_best.pt` est présent).
* **Tests** : `pytest tests/test_deeplearning.py`.
