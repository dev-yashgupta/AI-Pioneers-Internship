"""Scikit-learn estimators, preprocessing pipelines and metrics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

POST_CONTACT_FEATURES = ["duration"]


def classification_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer(
        [("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)],
        remainder="drop", verbose_feature_names_out=False
    )


def classifier_specs():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=42
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=9, weights="distance", n_jobs=-1)
    }


def regression_specs():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=42),
        "K-Nearest Neighbors Regressor": KNeighborsRegressor(n_neighbors=7, weights="distance", n_jobs=-1)
    }


def build_classification_pipeline(X, estimator):
    return Pipeline([("preprocess", classification_preprocessor(X)), ("model", estimator)])


def build_regression_pipeline(estimator):
    preprocessing = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    return Pipeline([("preprocess", preprocessing), ("model", estimator)])


def evaluate_classifier(model, X_test, y_test):
    prediction = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, prediction),
        "precision_yes": precision_score(y_test, prediction, pos_label=1, zero_division=0),
        "recall_yes": recall_score(y_test, prediction, pos_label=1, zero_division=0),
        "f1_yes": f1_score(y_test, prediction, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability),
        "pr_auc": average_precision_score(y_test, probability),
        "confusion_matrix": confusion_matrix(y_test, prediction, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, prediction, target_names=["no", "yes"], output_dict=True, zero_division=0
        )
    }


def evaluate_regressor(model, X_test, y_test):
    prediction = model.predict(X_test)
    mse = mean_squared_error(y_test, prediction)
    return {
        "mae": mean_absolute_error(y_test, prediction),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_test, prediction),
        "predictions": prediction
    }
