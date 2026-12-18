# Week 03 — Unsupervised Learning & Model Evaluation

This folder contains a reproducible study of K-Means, Ward hierarchical clustering, PCA, cross-validation, model evaluation and hyperparameter tuning.

## Dataset
The project uses scikit-learn's built-in Wine Recognition dataset: 178 samples, 13 numeric features and three reference classes. The labels are kept separate from the clustering features. They are used only after fitting to calculate Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI).

## Unsupervised workflow
- Standardize the numeric features before distance-based learning.
- Fit K-Means with three clusters, k-means++ initialization, 20 starts and random_state=42.
- Fit Ward Agglomerative Clustering with three clusters.
- Compare silhouette, Davies-Bouldin and Calinski-Harabasz measures, plus external ARI and NMI.
- Explore K-Means values k=2..6 with inertia and silhouette.
- Apply PCA to visualize the data in two dimensions and estimate the number of components needed to retain 95% of variance.

## Supervised evaluation workflow
This is a separate classification exercise. It uses a stratified 80/20 train/test split, five-fold StratifiedKFold cross-validation, Logistic Regression and Random Forest. GridSearchCV selects models using macro F1. The held-out test partition is used only for final evaluation. Metrics include accuracy, macro precision, macro recall, macro F1, one-vs-rest ROC-AUC, per-class reports and confusion matrices.

## Setup and run
Python 3.10+ is recommended.

~~~bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_week3.py --output-dir outputs/run
pytest -q
~~~

The script generates CSV and JSON results plus PCA, cluster-sweep, confusion-matrix and ROC figures under outputs/run.

## Main results
- K-Means silhouette: 0.2849; Ward hierarchical silhouette: 0.2774.
- K-Means ARI: 0.8975; Ward hierarchical ARI: 0.7899.
- Ten PCA components retain 96.17% of variance; the first two retain 55.41%.
- Mean five-fold macro F1: 0.9796 for Logistic Regression and 0.9789 for Random Forest.
- Holdout macro F1: 0.9710 for Logistic Regression and 1.0000 for Random Forest on 36 test records.

High scores on this small curated dataset are educational results, not guarantees of production performance. Internal cluster measures do not use labels; ARI and NMI are external checks after fitting.

## References
- UCI Wine dataset: https://archive.ics.uci.edu/dataset/109/wine
- scikit-learn load_wine: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
- Clustering evaluation: https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation
- Cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html
- Grid search: https://scikit-learn.org/stable/modules/grid_search.html
