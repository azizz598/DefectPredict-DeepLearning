# DefectPredict DeepLearning — Partie Deep Learning

Ce dossier étend le projet **DefectPredict** (MLOps) avec un module **Deep Learning (PyTorch)**, reposant exactement sur le même dataset (*UCI Steel Plates Faults*, 27 variables, 7 classes, split 80/20 stratifié `random_state=42`).

## 1. Contenu ajouté (`src/deeplearning/`)

* `config.py` : schéma officiel, hyperparamètres MLP & Autoencoder, baseline réelle **`XGB_Reg_27_SqrtBalanced`** (`Accuracy 0.7995`, `Macro Recall 0.8251`, `Macro F1 0.8266`).
* `data.py` : chargement de `data/processed/X_train.csv`/`X_test.csv` (ou téléchargement UCI), préprocesseur sans fuite (`médiane + log1p + StandardScaler` ajusté sur `X_train`), simulation de Data Drift physiquement valide.
* `models.py` :
  * **`DefectMLP`** (PyTorch : `BatchNorm1d` + `SiLU` + `Dropout`) pour la classification 7 classes.
  * **`FocalLoss`** pondérée pour améliorer la sensibilité sur les classes rares (`Dirtiness`, `Stains`).
  * **`DefectAutoencoder`** (`27 → 20 → 8 → 20 → 27`) pour la détection d'anomalies et de **Data Drift** par erreur de reconstruction (`MSE`).
* `training.py` : entraînement commun. Choisit le nombre d'époques sur une validation interne (jamais sur le test), puis réentraîne sur toutes les données d'entraînement.
* `train_mlp.py` : entraîne `DefectMLP (CrossEntropy)` et `DefectMLP (Focal Loss)`, sauvegarde le meilleur checkpoint (`models/deeplearning/mlp_best.pt`) et génère :
  * `reports/deeplearning/mlp_learning_curves.png`
  * `reports/deeplearning/mlp_vs_xgboost.png`
  * `reports/deeplearning/mlp_focal_confusion_matrix.png`
  * `reports/deeplearning/mlp_results.json`
* `train_autoencoder.py` : entraîne `DefectAutoencoder` sur `X_train`, compare l'erreur MSE sur `X_test` (stable) vs lot drifté et génère :
  * `reports/deeplearning/autoencoder_mse_distribution.png`
  * `reports/deeplearning/autoencoder_roc.png`
  * `reports/deeplearning/autoencoder_drift_results.json`
* `train_ae_classifier.py` : pré-entraîne `DefectAutoencoder` puis entraîne **`AEClassifier` (Autoencoder + MLP)** avec `FocalLoss` et sauvegarde `models/deeplearning/ae_classifier_best.pt`.
* `cross_val.py` : validation croisée **`StratifiedKFold` à 5 folds** sur `X_train` sans fuite de données (5 variantes de MLP et `AE + MLP`), avec 3 graines par fold. Elle désigne le meilleur modèle.
* `tune_mlp.py` : recherche d'hyperparamètres du MLP en validation croisée (`mlp_tuning.csv`, `mlp_tuning_results.json`).
* `visualize_embeddings.py` : projections **PCA** et **t-SNE** des embeddings latents (8D) + score de silhouette.
* `compare_models.py` : comparaison complète **`XGBoost` vs `MLP` vs `Autoencoder + MLP`** (`accuracy`, `precision macro`, `recall macro`, `F1 macro`, `recall par classe`, matrices de confusion) avec journalisation **MLflow**.

## 2. Exécution

### Option A — Google Colab *(recommandé sans rien installer)*
1. Ouvre [Google Colab](https://colab.research.google.com/).
2. Importe **`DefectPredict_DeepLearning_Colab.ipynb`**.
3. Clique sur **Runtime → Run all** *(télécharge automatiquement le `.zip` de toutes tes figures et rapports JSON)*.

### Option B — En local (si Python 3.11+ est installé)
```powershell
pip install -r requirements-dl.txt
python -m src.deeplearning.train_mlp
python -m src.deeplearning.train_autoencoder
python -m src.deeplearning.train_ae_classifier
python -m src.deeplearning.cross_val
python -m src.deeplearning.visualize_embeddings
python -m src.deeplearning.compare_models
```

## 3. Angle scientifique pour la soutenance
* **Classification :** le Deep Learning tabulaire (`MLP` / `Focal Loss`) bat-il `XGBoost` sur `1 941` lignes ? Non : F1 macro de 0.783 contre 0.817 en validation croisée (détails dans `docs/deep_learning.md`).
* **Monitoring :** comparaison entre **Evidently AI** *(statistique univariée)* et **Autoencoder** *(Deep Learning multivarié via MSE & ROC-AUC)* sur le même scénario de Data Drift.
