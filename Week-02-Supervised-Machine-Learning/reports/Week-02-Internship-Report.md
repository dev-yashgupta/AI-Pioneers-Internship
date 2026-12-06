# Week 02 — Supervised Machine Learning Models

## Executive summary
This practical implements supervised classification and regression using Scikit-learn. The banking classification workflow is designed for the UCI Bank Marketing dataset and predicts whether a client subscribed to a term deposit. The separate regression practice uses the built-in Scikit-learn Diabetes teaching dataset (442 observations, 10 numerical features). It is not a banking dataset or a medical decision system.

## Algorithms implemented

| Task | Models |
|---|---|
| Classification | Logistic Regression, Decision Tree Classifier, Random Forest Classifier, K-Nearest Neighbors Classifier |
| Regression | Linear Regression, Decision Tree Regressor, Random Forest Regressor, K-Nearest Neighbors Regressor |

## Data preparation
The classification task uses a stratified 80/20 split. The target is encoded as no=0 and yes=1. The post-call duration attribute is excluded in the pre-call prediction scenario. Numerical fields are median-imputed and standardized; categorical fields are imputed and one-hot encoded. All transformations are inside Scikit-learn Pipelines and are fitted on training data only.

Classification metrics: accuracy, positive-class precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix. Regression metrics: MAE, MSE, RMSE and R-squared.

## Offline demonstration results
**Important:** the classification scores below come from a deterministic synthetic banking-style fixture (1,800 generated rows, 20 input features). These are code-validation results, not results from the original UCI data.

| Classifier | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.642 | 0.359 | 0.511 | 0.422 | 0.634 |
| Decision Tree | 0.603 | 0.335 | 0.565 | 0.421 | 0.610 |
| Random Forest | 0.747 | 0.516 | 0.174 | 0.260 | 0.633 |
| KNN | 0.714 | 0.366 | 0.163 | 0.226 | 0.508 |

| Regressor | MAE | RMSE | R-squared |
|---|---:|---:|---:|
| Linear Regression | 42.79 | 53.85 | 0.453 |
| KNN Regressor | 42.38 | 54.24 | 0.445 |
| Random Forest Regressor | 44.03 | 54.36 | 0.442 |
| Decision Tree Regressor | 43.42 | 54.52 | 0.439 |

Regression results above are computed using the built-in Diabetes dataset. Linear Regression had the lowest RMSE and highest R-squared in this split; KNN had the lowest MAE.

## Reproduce
```bash
pip install -r requirements.txt
python scripts/run_week2.py --demo --output-dir outputs/demo
pytest -q tests
```

Run with the official UCI banking file (internet required for first download):
```bash
python scripts/run_week2.py --output-dir outputs/full_dataset
```

The two automated tests passed and the notebook was executed in offline demo mode. This validates the code path, not UCI-specific performance.

## References
- Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
- UCI Bank Marketing dataset (ID 222): https://archive.ics.uci.edu/dataset/222/bank+marketing
- Scikit-learn load_diabetes documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
