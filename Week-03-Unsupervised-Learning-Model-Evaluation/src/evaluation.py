"""Cross-validation, hyperparameter tuning, and holdout evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCORING = {
    "accuracy": "accuracy", "precision_macro": "precision_macro",
    "recall_macro": "recall_macro", "f1_macro": "f1_macro",
    "roc_auc_ovr": "roc_auc_ovr",
}


def build_models(random_state=42):
    logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, solver="lbfgs",
                                     random_state=random_state)),
    ])
    forest = Pipeline([
        ("model", RandomForestClassifier(random_state=random_state, n_jobs=-1)),
    ])
    grids = {
        "Logistic Regression": {
            "model__C": [0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"],
        },
        "Random Forest": {
            "model__n_estimators": [100, 250],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 4],
            "model__min_samples_leaf": [1, 2],
            "model__max_features": ["sqrt"],
        },
    }
    return {"Logistic Regression": logistic, "Random Forest": forest}, grids


def run_model_evaluation(X: pd.DataFrame, y: pd.Series, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    models, param_grids = build_models(random_state)
    baseline_rows, tuning_rows, test_rows = [], [], []
    reports, confusion_matrices, fitted_models = {}, {}, {}
    for name, estimator in models.items():
        baseline = cross_validate(
            estimator, X_train, y_train, cv=cv, scoring=SCORING,
            return_train_score=False, n_jobs=-1,
        )
        baseline_rows.append({
            "model": name,
            **{f"{m}_mean": float(np.mean(baseline[f"test_{m}"])) for m in SCORING},
            **{f"{m}_std": float(np.std(baseline[f"test_{m}"])) for m in SCORING},
        })
        search = GridSearchCV(
            estimator, param_grids[name], scoring=SCORING,
            refit="f1_macro", cv=cv, n_jobs=-1, return_train_score=False,
        ).fit(X_train, y_train)
        best, index = search.best_estimator_, int(search.best_index_)
        fitted_models[name] = best
        tuning_rows.append({
            "model": name, "best_cv_macro_f1": float(search.best_score_),
            "cv_accuracy": float(search.cv_results_["mean_test_accuracy"][index]),
            "cv_precision_macro": float(search.cv_results_["mean_test_precision_macro"][index]),
            "cv_recall_macro": float(search.cv_results_["mean_test_recall_macro"][index]),
            "cv_roc_auc_ovr": float(search.cv_results_["mean_test_roc_auc_ovr"][index]),
            "best_params": str(search.best_params_),
            "parameter_combinations_tested": int(len(search.cv_results_["params"])),
        })
        prediction, probability = best.predict(X_test), best.predict_proba(X_test)
        classes = best.classes_
        cm = confusion_matrix(y_test, prediction, labels=classes)
        confusion_matrices[name] = pd.DataFrame(
            cm, index=[f"actual_{c}" for c in classes],
            columns=[f"predicted_{c}" for c in classes],
        )
        reports[name] = pd.DataFrame(classification_report(
            y_test, prediction, labels=classes, output_dict=True, zero_division=0,
        )).transpose().reset_index(names="class_or_average")
        test_rows.append({
            "model": name,
            "accuracy": float(accuracy_score(y_test, prediction)),
            "precision_macro": float(precision_score(y_test, prediction, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, prediction, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, prediction, average="macro", zero_division=0)),
            "roc_auc_ovr_macro": float(roc_auc_score(
                y_test, probability, multi_class="ovr", average="macro", labels=classes)),
            "test_samples": int(len(y_test)),
        })
    return {
        "baseline_cv": pd.DataFrame(baseline_rows),
        "tuning_summary": pd.DataFrame(tuning_rows),
        "test_metrics": pd.DataFrame(test_rows),
        "classification_reports": reports,
        "confusion_matrices": confusion_matrices,
        "fitted_models": fitted_models, "X_test": X_test, "y_test": y_test,
        "split_summary": {
            "train_samples": int(len(X_train)), "test_samples": int(len(X_test)),
            "class_names": [str(v) for v in sorted(pd.Series(y).unique())],
            "random_state": random_state, "test_size": 0.20, "cv_folds": 5,
        },
    }
