"""Gaussian mixture models: soft clustering with probabilities.

Each cluster is a bell-shaped (Gaussian) blob with its own centre, size,
and orientation. Instead of a hard label, every point gets a probability of
belonging to each cluster. Fitted with the EM algorithm (Expectation-Maximization).
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(0)
# Two long, thin, tilted clusters lying side by side: hard for k-means
cov = [[3.0, 2.8], [2.8, 3.0]]
a = rng.multivariate_normal([0, 0], cov, 300)
b = rng.multivariate_normal([2, -2], cov, 300)
X = np.vstack([a, b])
y = np.array([0] * 300 + [1] * 300)

km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
gmm = GaussianMixture(n_components=2, covariance_type="full", n_init=10,
                      random_state=0).fit(X)
print(f"k-means agreement: {adjusted_rand_score(y, km):.3f}")
print(f"GMM agreement:     {adjusted_rand_score(y, gmm.predict(X)):.3f}")
# k-means assumes round clusters, so it cuts across both strips.
# A full-covariance GMM learns each cluster's long, tilted shape.

# EM can get stuck: by default it starts from the k-means answer, which is
# wrong here. n_init=10 tries 10 starts and keeps the best one.
one_start = GaussianMixture(n_components=2, random_state=0).fit(X)
print(f"GMM with a single start: {adjusted_rand_score(y, one_start.predict(X)):.3f} "
      f"(log-likelihood {one_start.score(X):.2f} vs {gmm.score(X):.2f} with 10 starts)")

print("\nLearned cluster weights (share of points):", gmm.weights_.round(2))
print("Learned centres:\n", gmm.means_.round(2))

# Soft assignment: points between clusters get split probabilities
points = np.array([[0, 0], [2, -2], [1, -1]])  # centre A, centre B, in between
for p, prob in zip(points, gmm.predict_proba(points)):
    print(f"point {p} -> P(cluster 0)={prob[0]:.2f}, P(cluster 1)={prob[1]:.2f}")

# Choosing the number of components with BIC (lower is better).
# BIC rewards a good fit but penalises extra parameters.
print("\ncomponents | BIC")
for k in range(1, 6):
    g = GaussianMixture(n_components=k, n_init=10, random_state=0).fit(X)
    print(f"{k:>10} | {g.bic(X):.0f}")

# A GMM is also a density model: score_samples gives the log-likelihood of each
# point. Very unlikely points are candidate anomalies.
log_density = gmm.score_samples(np.array([[0, 0], [10, 10]]))
print(f"\nLog-likelihood: typical point {log_density[0]:.1f}, far-away point {log_density[1]:.1f}")

# It can also generate new, realistic samples
new_points, components = gmm.sample(3)
print("Generated samples:\n", new_points.round(2), "from components", components)
