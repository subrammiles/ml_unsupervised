"""k-means clustering: split data into k groups around k centre points.

Algorithm:
 1. Pick k starting centres.
 2. Assign each point to its nearest centre.
 3. Move each centre to the mean of its points.
 4. Repeat 2-3 until nothing changes.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

X, true_groups = make_blobs(n_samples=300, centers=4, cluster_std=0.9, random_state=7)

# 1) k-means by hand
rng = np.random.default_rng(0)
k = 4
centres = X[rng.choice(len(X), k, replace=False)]
for step in range(1, 21):
    distances = np.linalg.norm(X[:, None, :] - centres[None, :, :], axis=2)  # (300, k)
    labels = distances.argmin(axis=1)
    new_centres = np.array([X[labels == c].mean(axis=0) for c in range(k)])
    inertia = ((X - new_centres[labels]) ** 2).sum()
    print(f"step {step}: inertia (sum of squared distances) = {inertia:.1f}")
    if np.allclose(new_centres, centres):
        print("Centres stopped moving: converged.")
        break
    centres = new_centres

# 2) The library version. n_init=10 runs 10 random starts and keeps the best,
#    because a bad start can get stuck in a poor solution.
model = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
print(f"\nscikit-learn inertia: {model.inertia_:.1f}")
print("Points per cluster:", np.bincount(model.labels_))

# 3) Choosing k
#    Elbow method: inertia always drops as k grows; look for where it stops dropping fast.
#    Silhouette score: -1..1, how much closer points are to their own cluster than to
#    the next one. Higher is better, and unlike inertia it can pick a k.
print("\n k | inertia | silhouette")
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(f"{k:>2} | {km.inertia_:7.0f} | {silhouette_score(X, km.labels_):.3f}")
# Both point to k=4, the true number of groups here. Real data is rarely this clear.

# 4) Scaling: k-means uses distances, so a feature measured in big numbers dominates
rng = np.random.default_rng(1)
age = np.concatenate([rng.normal(25, 3, 100), rng.normal(55, 3, 100)])  # two age groups
income = rng.normal(50_000, 15_000, 200)                                  # no groups
people = np.column_stack([age, income])
true_age_group = np.array([0] * 100 + [1] * 100)


def agreement(labels):
    """Share of people put in the same group as their true age group."""
    match = (labels == true_age_group).mean()
    return max(match, 1 - match)


raw = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(people)
scaled = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(
    StandardScaler().fit_transform(people))
print(f"\nFinds the two age groups without scaling: {agreement(raw):.0%}")
print(f"Finds the two age groups with scaling:    {agreement(scaled):.0%}")
# Unscaled, income (tens of thousands) swamps age (tens), so k-means splits on income.

# Limits: you must choose k; assumes round, similar-sized clusters;
# sensitive to outliers. See 03-dbscan and 04-gaussian-mixture for alternatives.
