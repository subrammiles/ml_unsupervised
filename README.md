# Unsupervised learning

Runnable examples of learning from data **without labels**: finding groups (clustering), compressing and visualizing data (dimensionality reduction), spotting unusual records (anomaly detection), and finding items that go together (association rules). Each script prints its results and explains them in comments. Data is generated in the script or built into scikit-learn, so nothing needs to be downloaded.

New to machine learning? Start with the `ml_intro` repository, then `ml_supervised`.

## Setup

```bash
python -m pip install numpy pandas scikit-learn scipy matplotlib
```

Run a script from the repository root, for example:

```bash
python 01-k-means/kmeans.py
```

## Learning path

### Clustering

- `01-k-means/kmeans.py` — k-means by hand, choosing k (elbow and silhouette), why scaling matters.
- `02-hierarchical-clustering/hierarchical.py` — merge history, dendrogram, cutting the tree, linkage methods.
- `03-dbscan/dbscan.py` — density-based clusters of any shape, noise points, choosing `eps`.
- `04-gaussian-mixture/gaussian_mixture.py` — soft clustering with probabilities, tilted clusters, BIC, multiple starts.

### Dimensionality reduction

- `05-pca/pca.py` — PCA by hand, explained variance, compression and reconstruction, PCA before a model.
- `06-tsne-visualization/tsne.py` — t-SNE vs. PCA for 2-D pictures, perplexity, how to read t-SNE plots safely. Saves `pca_vs_tsne.png`.

### Other unsupervised tasks

- `07-anomaly-detection/anomaly_detection.py` — z-score rule, Isolation Forest, Local Outlier Factor, ranking cases for review.
- `08-association-rules/market_basket.py` — support, confidence, lift, and the Apriori idea, built from scratch.

### Project

- `09-customer-segmentation-project/segmentation.py` — RFM features from transactions, log + scale, choose k, profile and name segments, assign new customers.

## Choosing a method (rules of thumb)

| Goal | Good first choices |
|---|---|
| Round, similar-sized groups | k-means |
| Groups of any shape, with outliers | DBSCAN / HDBSCAN |
| Want the group structure at every level | Hierarchical clustering |
| Overlapping groups, want probabilities | Gaussian mixture |
| Fewer features for a model | PCA |
| A 2-D picture of high-dimensional data | t-SNE (or UMAP) |
| Find rare, unusual records | Isolation Forest, Local Outlier Factor |
| Find items bought together | Association rules (Apriori) |

Without labels there is no single right answer: use metrics (silhouette, BIC) as guides, then check that the result makes sense for the problem.
