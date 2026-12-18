"""Dataset helpers for the Week 03 Wine Recognition experiments."""
from sklearn.datasets import load_wine


def load_wine_data():
    """Return features, target labels, feature names, and target names."""
    dataset = load_wine(as_frame=True)
    return (
        dataset.data.copy(),
        dataset.target.copy(),
        list(dataset.feature_names),
        list(dataset.target_names),
    )
