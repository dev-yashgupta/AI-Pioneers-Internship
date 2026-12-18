"""Plot generation for Week 03 outputs."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize


def create_figures(pca_frame, sweep, confusion_matrices, fitted_models,
                   X_test, y_test, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    for column, title, filename in [
        ("kmeans_cluster", "PCA projection coloured by K-Means clusters", "pca_kmeans_clusters.png"),
        ("hierarchical_cluster", "PCA projection coloured by hierarchical clusters", "pca_hierarchical_clusters.png"),
        ("true_class", "PCA projection coloured by known wine class", "pca_known_classes.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for value in sorted(pca_frame[column].unique()):
            part = pca_frame[pca_frame[column] == value]
            ax.scatter(part.pc1, part.pc2, label=str(value), alpha=.8, s=35)
        ax.set(title=title, xlabel="Principal component 1", ylabel="Principal component 2")
        ax.legend(title=column.replace("_", " "))
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)
    fig, left = plt.subplots(figsize=(8, 5.5))
    left.plot(sweep.k, sweep.inertia, marker="o", label="Inertia")
    left.set(xlabel="Number of clusters (k)", ylabel="Inertia", xticks=sweep.k)
    right = left.twinx()
    right.plot(sweep.k, sweep.silhouette, marker="s", linestyle="--", label="Silhouette")
    right.set_ylabel("Silhouette score")
    lines = left.get_lines() + right.get_lines()
    left.legend(lines, [line.get_label() for line in lines])
    left.set_title("K-Means cluster-count exploration")
    fig.tight_layout()
    fig.savefig(output_dir / "kmeans_cluster_sweep.png", dpi=160)
    plt.close(fig)
    for name, cm in confusion_matrices.items():
        matrix = cm.to_numpy()
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        image = ax.imshow(matrix, interpolation="nearest")
        ax.figure.colorbar(image, ax=ax)
        ax.set(title=f"Confusion matrix — {name}", xlabel="Predicted class", ylabel="Actual class")
        ax.set_xticks(np.arange(matrix.shape[1]), labels=[c.replace("predicted_", "") for c in cm.columns])
        ax.set_yticks(np.arange(matrix.shape[0]), labels=[c.replace("actual_", "") for c in cm.index])
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
        fig.tight_layout()
        safe = name.lower().replace(" ", "_")
        fig.savefig(output_dir / f"confusion_matrix_{safe}.png", dpi=160)
        plt.close(fig)
    for name, model in fitted_models.items():
        fig, ax = plt.subplots(figsize=(7, 5.5))
        classes = model.classes_
        binary = label_binarize(y_test, classes=classes)
        probability = model.predict_proba(X_test)
        for i, label in enumerate(classes):
            fpr, tpr, _ = roc_curve(binary[:, i], probability[:, i])
            ax.plot(fpr, tpr, label=f"Class {label} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
        ax.set(title=f"One-vs-rest ROC curves — {name}",
               xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(loc="lower right")
        ax.grid(alpha=.2)
        fig.tight_layout()
        safe = name.lower().replace(" ", "_")
        fig.savefig(output_dir / f"roc_ovr_{safe}.png", dpi=160)
        plt.close(fig)
