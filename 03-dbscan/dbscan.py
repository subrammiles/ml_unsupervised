"""DBSCAN: clusters are dense regions; points in sparse regions are noise.

eps:         radius of a point's neighbourhood
min_samples: points needed within eps for a "core" point
Clusters grow from core points through their neighbours. Points that belong
to no dense region get the label -1 (noise). No need to choose k.
"""
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# Two crescent shapes plus some scattered noise points
X, y = make_moons(n_samples=400, noise=0.07, random_state=0)
rng = np.random.default_rng(0)
noise = rng.uniform(-1.5, 2.5, size=(20, 2))
X = np.vstack([X, noise])
y = np.concatenate([y, [-1] * 20])
X = StandardScaler().fit_transform(X)

# k-means draws straight boundaries between centres, so it cuts the moons wrongly
kmeans_labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
print(f"k-means agreement with true shapes: {adjusted_rand_score(y[:400], kmeans_labels[:400]):.3f}")

# DBSCAN follows the shape of dense regions
db = DBSCAN(eps=0.3, min_samples=5).fit(X)
labels = db.labels_
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
print(f"DBSCAN agreement with true shapes:  {adjusted_rand_score(y[:400], labels[:400]):.3f}")
print(f"DBSCAN found {n_clusters} clusters and {np.sum(labels == -1)} noise points")
print(f"Of the 20 added noise points, {np.sum(labels[400:] == -1)} were labelled noise")

# Choosing eps: k-distance plot. Sort each point's distance to its
# min_samples-th neighbour; the "knee" where it shoots up is a good eps.
distances, _ = NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)
k_dist = np.sort(distances[:, -1])
print("\nk-distance percentiles (look for the jump):")
for q in [50, 75, 90, 95, 98, 100]:
    print(f"  {q:>3}th: {np.percentile(k_dist, q):.3f}")

# Sensitivity to eps
print("\n eps | clusters | noise points")
for eps in [0.1, 0.2, 0.3, 0.5, 1.0]:
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    print(f"{eps:>4} | {len(set(lab)) - (1 if -1 in lab else 0):>8} | {np.sum(lab == -1):>4}")
# Too small: everything is noise. Too large: everything merges into one cluster.

# Pros: any cluster shape, finds outliers, no k.
# Cons: one eps for the whole dataset, so clusters with very different
# densities are hard (HDBSCAN, also in scikit-learn, handles this better).
