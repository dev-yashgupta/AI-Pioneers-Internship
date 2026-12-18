"""Unsupervised clustering and dimensionality-reduction workflow."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
    normalized_mutual_info_score, silhouette_score,
)
from sklearn.preprocessing import StandardScaler


def run_clustering(X: pd.DataFrame, y_true: pd.Series, random_state: int = 42):
    """Fit clustering models on X only; use y_true only for external scores."""
    X_scaled = StandardScaler().fit_transform(X)
    models = {
        "K-Means": KMeans(n_clusters=3, init="k-means++", n_init=20,
                          random_state=random_state),
        "Hierarchical (Ward)": AgglomerativeClustering(n_clusters=3, linkage="ward"),
    }
    labels_by_model, rows = {}, []
    for name, model in models.items():
        labels = model.fit_predict(X_scaled)
        labels_by_model[name] = labels
        rows.append({
            "model": name,
            "n_clusters_found": int(np.unique(labels).size),
            "silhouette": float(silhouette_score(X_scaled, labels)),
            "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
            "adjusted_rand_index": float(adjusted_rand_score(y_true, labels)),
            "normalized_mutual_info": float(normalized_mutual_info_score(y_true, labels)),
        })
    sweep_rows = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, init="k-means++", n_init=20,
                       random_state=random_state)
        labels = model.fit_predict(X_scaled)
        sweep_rows.append({
            "k": k, "inertia": float(model.inertia_),
            "silhouette": float(silhouette_score(X_scaled, labels)),
        })
    pca_2d = PCA(n_components=2, random_state=random_state)
    coords = pca_2d.fit_transform(X_scaled)
    pca_frame = pd.DataFrame({
        "pc1": coords[:, 0], "pc2": coords[:, 1],
        "true_class": np.asarray(y_true),
        "kmeans_cluster": labels_by_model["K-Means"],
        "hierarchical_cluster": labels_by_model["Hierarchical (Ward)"],
    })
    pca_95 = PCA(n_components=0.95, random_state=random_state).fit(X_scaled)
    pca_summary = {
        "n_original_features": int(X.shape[1]),
        "n_components_for_95_percent_variance": int(pca_95.n_components_),
        "explained_variance_pc1": float(pca_2d.explained_variance_ratio_[0]),
        "explained_variance_pc2": float(pca_2d.explained_variance_ratio_[1]),
        "explained_variance_2d_total": float(pca_2d.explained_variance_ratio_.sum()),
        "explained_variance_95_total": float(pca_95.explained_variance_ratio_.sum()),
    }
    return (pd.DataFrame(rows), pd.DataFrame(sweep_rows), pca_frame,
            pca_summary, labels_by_model, X_scaled)
