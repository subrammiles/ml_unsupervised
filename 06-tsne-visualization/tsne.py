"""t-SNE: squeeze high-dimensional data into 2-D for visualization.

t-SNE keeps NEIGHBOURS close: points that are similar in 64 dimensions end up
near each other in 2-D. It is non-linear, so it can untangle structure PCA misses.
It is for LOOKING at data, not for feeding into models.
"""
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

matplotlib.use("Agg")  # save the picture to a file instead of opening a window
import matplotlib.pyplot as plt  # noqa: E402

digits = load_digits()
X, y = digits.data, digits.target

pca_2d = PCA(n_components=2, random_state=0).fit_transform(X)
tsne_2d = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X)

# How well does each 2-D picture keep the digits apart?
# (k-NN accuracy in 2-D: high means same digits sit together.)
for name, emb in [("PCA", pca_2d), ("t-SNE", tsne_2d)]:
    knn_acc = cross_val_score(KNeighborsClassifier(5), emb, y, cv=5).mean()
    trust = trustworthiness(X, emb, n_neighbors=5)
    print(f"{name:<6} 2-D: neighbours preserved (trustworthiness) {trust:.3f}, "
          f"digits separable {knn_acc:.3f}")

# Save a side-by-side picture
out = Path(__file__).parent / "pca_vs_tsne.png"
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, emb, title in [(axes[0], pca_2d, "PCA"), (axes[1], tsne_2d, "t-SNE")]:
    points = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab10", s=6)
    ax.set_title(f"{title}: 64-D digits in 2-D")
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(points, ax=axes, label="digit")
fig.savefig(out, dpi=110, bbox_inches="tight")
print(f"\nSaved the comparison picture to {out}")

# Perplexity ~ how many neighbours each point pays attention to (try 5-50)
for perplexity in [5, 30, 50]:
    emb = TSNE(perplexity=perplexity, init="pca", random_state=0).fit_transform(X[:600])
    acc = cross_val_score(KNeighborsClassifier(5), emb, y[:600], cv=5).mean()
    print(f"perplexity {perplexity:>2}: digits separable {acc:.3f}")

# Reading t-SNE plots safely:
#  - distances BETWEEN clusters and cluster SIZES are not meaningful
#  - different random_state values give different layouts
#  - it cannot place new points (no transform), so it is not for preprocessing
# UMAP (separate umap-learn package) is a faster alternative with similar goals.
print(f"\nSpread of each layout: PCA {np.ptp(pca_2d, axis=0).round(1)}, t-SNE {np.ptp(tsne_2d, axis=0).round(1)}")
