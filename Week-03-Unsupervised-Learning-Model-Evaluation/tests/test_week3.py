from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.dataset import load_wine_data
from src.clustering import run_clustering
from src.evaluation import run_model_evaluation


def test_wine_dataset_and_clustering_metrics():
    X, y, names, classes = load_wine_data()
    assert X.shape == (178, 13)
    assert len(names) == 13 and len(classes) == 3
    metrics, sweep, frame, pca, labels, scaled = run_clustering(X, y)
    assert set(metrics.model) == {"K-Means", "Hierarchical (Ward)"}
    assert len(sweep) == 5 and frame.shape[0] == 178
    assert pca["n_components_for_95_percent_variance"] <= 13
    assert scaled.shape == (178, 13)
    assert all(len(v) == 178 for v in labels.values())


def test_model_evaluation_outputs():
    X, y, _, _ = load_wine_data()
    result = run_model_evaluation(X, y)
    assert set(result["test_metrics"].model) == {"Logistic Regression", "Random Forest"}
    assert result["split_summary"]["train_samples"] + result["split_summary"]["test_samples"] == 178
    for matrix in result["confusion_matrices"].values():
        assert matrix.to_numpy().sum() == result["split_summary"]["test_samples"]
