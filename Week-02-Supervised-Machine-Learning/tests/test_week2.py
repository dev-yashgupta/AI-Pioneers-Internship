from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.demo_data import make_synthetic_bank_marketing
from src.experiment import run_classification, run_regression


def test_classification_models_run_and_export(tmp_path):
    data = make_synthetic_bank_marketing(500, 42)
    csv_path = tmp_path / "demo.csv"
    data.to_csv(csv_path, sep=";", index=False)
    metrics, summary = run_classification(csv_path, tmp_path / "classification")
    assert len(metrics) == 4
    assert {"accuracy", "precision_yes", "recall_yes", "f1_yes", "roc_auc", "pr_auc"}.issubset(metrics.columns)
    assert summary["rows"] == 500
    assert (tmp_path / "classification" / "classification_model_comparison.csv").exists()


def test_regression_models_run_and_export(tmp_path):
    metrics, summary = run_regression(tmp_path / "regression")
    assert len(metrics) == 4
    assert {"mae", "mse", "rmse", "r2"}.issubset(metrics.columns)
    assert summary["rows"] == 442
    assert (tmp_path / "regression" / "regression_model_comparison.csv").exists()
