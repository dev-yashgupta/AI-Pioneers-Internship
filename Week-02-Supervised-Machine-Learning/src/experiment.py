"""Train and compare Week 2 classification and regression estimators."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay
from .data_loader import load_bank_marketing, load_regression_dataset
from .models import (
    POST_CONTACT_FEATURES, classifier_specs, regression_specs,
    build_classification_pipeline, build_regression_pipeline,
    evaluate_classifier, evaluate_regressor
)


def run_classification(csv_path, output_dir, random_state=42):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = load_bank_marketing(csv_path).drop_duplicates().reset_index(drop=True)
    target = frame["y"].map({"no": 0, "yes": 1}).astype(int)
    excluded = [column for column in POST_CONTACT_FEATURES if column in frame.columns]
    features = frame.drop(columns=["y"] + excluded)
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=.20, random_state=random_state, stratify=target
    )
    rows, details, fitted = [], {}, {}
    for name, estimator in classifier_specs().items():
        model = build_classification_pipeline(X_train, estimator)
        model.fit(X_train, y_train)
        metrics = evaluate_classifier(model, X_test, y_test)
        rows.append({key: value for key, value in metrics.items()
                     if key not in ("confusion_matrix", "classification_report")} | {"model": name})
        details[name] = {
            "confusion_matrix": metrics["confusion_matrix"],
            "classification_report": metrics["classification_report"]
        }
        joblib.dump(model, output / (name.lower().replace(" ", "_") + ".joblib"))
        fitted[name] = model
    comparison = pd.DataFrame(rows).sort_values("f1_yes", ascending=False)
    comparison.to_csv(output / "classification_model_comparison.csv", index=False)
    (output / "classification_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    (output / "classification_run_manifest.json").write_text(json.dumps({
        "dataset": str(csv_path), "rows_after_duplicate_removal": len(frame),
        "input_features_before_encoding": features.shape[1], "target": "y (no=0, yes=1)",
        "excluded_features": excluded, "train_rows": len(X_train), "test_rows": len(X_test),
        "test_size": .20, "random_state": random_state, "stratified": True,
        "warning": "Holdout comparison is for learning, not a deployment guarantee."
    }, indent=2), encoding="utf-8")
    plot = comparison.set_index("model")[["precision_yes", "recall_yes", "f1_yes"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    plot.plot(kind="bar", ax=ax)
    ax.set(title="Classification model comparison (positive class: yes)", ylabel="Score", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(output / "classification_metric_comparison.png", dpi=160)
    plt.close(fig)
    best_name = str(comparison.iloc[0]["model"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, fitted[best_name].predict(X_test), display_labels=["no", "yes"], ax=ax, colorbar=False
    )
    ax.set_title(f"Best holdout F1 model: {best_name}")
    fig.tight_layout()
    fig.savefig(output / "best_classifier_confusion_matrix.png", dpi=160)
    plt.close(fig)
    return comparison, {
        "best_by_f1": best_name, "rows": len(frame),
        "positive_rate": float(target.mean()), "excluded_features": excluded
    }


def run_regression(output_dir, random_state=42):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    X, y, _ = load_regression_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.20, random_state=random_state
    )
    rows, fitted = [], {}
    for name, estimator in regression_specs().items():
        model = build_regression_pipeline(estimator)
        model.fit(X_train, y_train)
        metrics = evaluate_regressor(model, X_test, y_test)
        rows.append({"model": name, "mae": metrics["mae"], "mse": metrics["mse"],
                     "rmse": metrics["rmse"], "r2": metrics["r2"]})
        joblib.dump(model, output / (name.lower().replace(" ", "_") + ".joblib"))
        fitted[name] = model
    comparison = pd.DataFrame(rows).sort_values("rmse", ascending=True)
    comparison.to_csv(output / "regression_model_comparison.csv", index=False)
    (output / "regression_run_manifest.json").write_text(json.dumps({
        "dataset": "scikit-learn built-in Diabetes regression dataset",
        "rows": len(X), "features": list(X.columns), "train_rows": len(X_train),
        "test_rows": len(X_test), "test_size": .20, "random_state": random_state,
        "note": "General teaching benchmark; not banking or medical decision software."
    }, indent=2), encoding="utf-8")
    best_name = str(comparison.iloc[0]["model"])
    prediction = fitted[best_name].predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, prediction, alpha=.75)
    low = min(float(y_test.min()), float(prediction.min()))
    high = max(float(y_test.max()), float(prediction.max()))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set(xlabel="Actual target", ylabel="Predicted target", title=f"Regression predictions: {best_name}")
    fig.tight_layout()
    fig.savefig(output / "best_regression_actual_vs_predicted.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    comparison.set_index("model")[["mae", "rmse"]].plot(kind="bar", ax=ax)
    ax.set(title="Regression error comparison (lower is better)", ylabel="Error")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(output / "regression_error_comparison.png", dpi=160)
    plt.close(fig)
    return comparison, {"best_by_rmse": best_name, "rows": len(X), "feature_count": X.shape[1]}


def run_all(classification_path, output_root):
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    classification, c_summary = run_classification(classification_path, root / "classification")
    regression, r_summary = run_regression(root / "regression")
    summary = {
        "classification": c_summary, "regression": r_summary,
        "model_families": ["Logistic Regression", "Linear Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors"],
        "note": "Classification scores depend on selected CSV; regression uses Scikit-learn Diabetes."
    }
    (root / "week2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return classification, regression, summary
