# Week 03 — Unsupervised Learning & Model Evaluation

## Objective and dataset
This exercise implements K-Means and Ward hierarchical clustering, PCA dimensionality reduction, and a separate supervised model-evaluation workflow. The dataset is scikit-learn's built-in Wine Recognition data: 178 observations, 13 numeric attributes, and three reference classes. Labels are not supplied to clustering algorithms and are used only for external validation after fitting.

## Unsupervised methodology
All 13 features are standardized. K-Means is fit with k=3, k-means++ initialization, 20 starts, and random_state=42. Ward Agglomerative Clustering is also fit with three groups. The cluster count is explored from k=2 to k=6 using inertia and silhouette. Cluster compactness/separation is measured using silhouette, Davies-Bouldin, and Calinski-Harabasz metrics. ARI and NMI are included as external comparisons with the known labels.

### Clustering results
| Algorithm | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI |
|---|---:|---:|---:|---:|---:|
| K-Means | 0.2849 | 1.3892 | 70.9400 | 0.8975 | 0.8759 |
| Ward hierarchical | 0.2774 | 1.4186 | 67.6475 | 0.7899 | 0.7865 |

K-Means is slightly stronger on the reported internal and external measures for this dataset. The best silhouette among the tested K-Means values occurs at k=3 (0.2849). This supports the choice in this experiment but is not a universal rule for other datasets.

## PCA
The first two components explain 36.20% and 19.21% of variance, respectively, or 55.41% together. Ten principal components retain 96.17% of the variance. The two-dimensional view is useful for visualization but omits part of the original information.

## Supervised model evaluation
A stratified 80/20 split yields 142 training and 36 test observations. Logistic Regression uses scaling inside a Pipeline; Random Forest does not require feature scaling. Five-fold StratifiedKFold cross-validation and GridSearchCV operate only on the training partition. Macro F1 is the refit objective. The test partition is reserved for the final evaluation.

### Baseline five-fold cross-validation
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC OvR |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9791 | 0.9789 | 0.9828 | 0.9796 | 0.9993 |
| Random Forest | 0.9791 | 0.9785 | 0.9828 | 0.9789 | 0.9980 |

### Final holdout results
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC OvR |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9722 | 0.9778 | 0.9667 | 0.9710 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Logistic Regression makes one error: one class-2 sample is predicted as class 1. Random Forest classifies all 36 test observations correctly in this run. A perfect score on this small test partition is not evidence of guaranteed performance on new populations.

## Reproducibility and limitations
Install requirements, then run:
~~~bash
python scripts/run_week3.py --output-dir outputs/run
pytest -q
~~~
The script exports CSV/JSON metrics and PCA, cluster-sweep, confusion-matrix, and ROC charts. The automated tests check dataset shape, clustering outputs, split sizes, and confusion-matrix totals. The dataset is small and curated; broader generalization would require external datasets, repeated/nested cross-validation, cluster stability checks, and additional algorithms such as DBSCAN or Gaussian Mixture Models.

## References
- UCI Machine Learning Repository, Wine data: https://archive.ics.uci.edu/dataset/109/wine
- scikit-learn load_wine: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
- scikit-learn clustering evaluation: https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation
- scikit-learn cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html
- scikit-learn grid search: https://scikit-learn.org/stable/modules/grid_search.html