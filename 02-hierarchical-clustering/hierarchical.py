"""Hierarchical (agglomerative) clustering: build a tree of merges.

Start with every point as its own cluster, then repeatedly merge the two
closest clusters until one remains. Cut the tree at any height to get a
number of clusters, so you do not have to choose k in advance.
"""
import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

# Small example: cities by [average temperature, yearly rainfall in 100 mm]
cities = ["Oslo", "Stockholm", "Helsinki", "Madrid", "Lisbon", "Rome", "Mumbai", "Chennai"]
climate = np.array([
    [6, 7.6], [7, 6.4], [6, 6.5],
    [15, 4.2], [17, 7.3], [16, 7.0],
    [27, 22.0], [29, 14.0],
])

# Linkage = how distance between two CLUSTERS is measured:
#   single:   closest pair of points     complete: farthest pair
#   average:  average of all pairs       ward:     smallest increase in variance
merges = linkage(climate, method="ward")
print("Merge history (cluster a, cluster b, distance, new size):")
for a, b, dist, size in merges:
    print(f"  {int(a):>2} + {int(b):>2}   distance {dist:6.2f}   size {int(size)}")
# Indexes below 8 are the original cities; 8 and up are clusters made by earlier merges.

# Dendrogram as text: the order in which leaves appear groups similar cities together
tree = dendrogram(merges, labels=cities, no_plot=True)
print("\nDendrogram leaf order:", tree["ivl"])

# Cut the tree to get a chosen number of clusters...
for k in [2, 3]:
    groups = fcluster(merges, t=k, criterion="maxclust")
    print(f"\n{k} clusters:")
    for g in sorted(set(groups)):
        print(f"  {[c for c, gg in zip(cities, groups) if gg == g]}")

# ...or at a distance: a big jump in merge distance suggests a natural cut
jumps = np.diff(merges[:, 2])
print(f"\nBiggest jump in merge distance after merge {np.argmax(jumps) + 1} "
      f"-> suggests {len(cities) - (np.argmax(jumps) + 1)} clusters")

# Linkage choice matters: compare on data with known groups
X, y = make_blobs(n_samples=300, centers=3, cluster_std=[0.5, 1.5, 0.8], random_state=3)
print("\nlinkage  | agreement with true groups (adjusted Rand index, 1 = perfect)")
for method in ["ward", "complete", "average", "single"]:
    labels = AgglomerativeClustering(n_clusters=3, linkage=method).fit_predict(X)
    print(f"{method:<8} | {adjusted_rand_score(y, labels):.3f}")
# "single" tends to chain points into one long cluster; "ward" is a good default.

# Pros: no k needed up front, the tree shows structure at every scale.
# Cons: slow for large data (memory grows with n^2), merges cannot be undone.
# To draw the dendrogram: scipy.cluster.hierarchy.dendrogram(merges, labels=cities)
# followed by matplotlib's plt.show().
