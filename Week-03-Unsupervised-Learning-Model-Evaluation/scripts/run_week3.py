#!/usr/bin/env python3
"""Run the Week 03 clustering and model-evaluation workflow."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_wine_data
from src.clustering import run_clustering
from src.evaluation import run_model_evaluation
from src.visualization import create_figures


def main():
    parser = argparse.ArgumentParser(description="Run Week 03 experiments.")
    parser.add_argument("--output-dir", default="outputs/run")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    X, y, feature_names, target_names = load_wine_data()
    cluster, sweep, pca_frame, pca_summary, labels, scaled = run_clustering(
        X, y, random_state=args.random_state)
    evaluation = run_model_evaluation(X, y, random_state=args.random_state)
    cluster.to_csv(output / "clustering_metrics.csv", index=False)
    sweep.to_csv(output / "kmeans_cluster_sweep.csv", index=False)
    pca_frame.to_csv(output / "pca_coordinates_and_labels.csv", index=False)
    evaluation["baseline_cv"].to_csv(output / "cv_baseline.csv", index=False)
    evaluation["tuning_summary"].to_csv(output / "tuning_summary.csv", index=False)
    evaluation["test_metrics"].to_csv(output / "test_metrics.csv", index=False)
    for name, frame in evaluation["classification_reports"].items():
        frame.to_csv(output / f"classification_report_{name.lower().replace(' ', '_')}.csv", index=False)
    for name, frame in evaluation["confusion_matrices"].items():
        frame.to_csv(output / f"confusion_matrix_{name.lower().replace(' ', '_')}.csv")
    summary = {
        "dataset": "scikit-learn Wine Recognition dataset",
        "samples": int(X.shape[0]), "features": int(X.shape[1]),
        "classes": target_names, "feature_names": feature_names,
        "pca": pca_summary, "split": evaluation["split_summary"],
        "clustering_metrics": cluster.to_dict(orient="records"),
        "kmeans_sweep": sweep.to_dict(orient="records"),
        "baseline_cv": evaluation["baseline_cv"].to_dict(orient="records"),
        "tuning_summary": evaluation["tuning_summary"].to_dict(orient="records"),
        "test_metrics": evaluation["test_metrics"].to_dict(orient="records"),
        "note": "Labels were not used to fit clustering models; ARI and NMI are external validation only."
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    create_figures(pca_frame, sweep, evaluation["confusion_matrices"],
                   evaluation["fitted_models"], evaluation["X_test"],
                   evaluation["y_test"], output / "figures")
    print("Completed Week 03; outputs saved to", output)
    print(cluster.to_string(index=False))
    print(evaluation["test_metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
