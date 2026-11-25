"""Principal Component Analysis: compress many features into a few, keeping the most variation.

PCA finds new axes (principal components): the direction the data varies most,
then the next most, and so on, all at right angles. Keeping the first few
components gives a smaller dataset that keeps most of the information.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1) PCA by hand on 2-D data that lies roughly along a line
rng = np.random.default_rng(0)
x = rng.normal(0, 3, 200)
data = np.column_stack([x, 0.5 * x + rng.normal(0, 0.7, 200)])

centred = data - data.mean(axis=0)
cov = np.cov(centred, rowvar=False)
eigenvalues, eigenvectors = np.linalg.eigh(cov)
order = np.argsort(eigenvalues)[::-1]
eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
print("By hand: component directions (columns):\n", eigenvectors.round(3))
print("Share of variance per component:", (eigenvalues / eigenvalues.sum()).round(3))

pca = PCA().fit(data)
print("scikit-learn:", pca.explained_variance_ratio_.round(3), "(same; signs may flip)")

# 2) Real use: 64-pixel images of handwritten digits
digits = load_digits()
X, y = digits.data, digits.target
print(f"\nDigits: {X.shape[0]} images x {X.shape[1]} pixel features")

pca_full = PCA().fit(X)
cumulative = np.cumsum(pca_full.explained_variance_ratio_)
for target in [0.5, 0.8, 0.9, 0.95, 0.99]:
    print(f"  {np.argmax(cumulative >= target) + 1:>2} components keep {target:.0%} of the variance")

# Pass a fraction to keep enough components for that much variance
pca_90 = PCA(n_components=0.90).fit(X)
compressed = pca_90.transform(X)
restored = pca_90.inverse_transform(compressed)
print(f"\n90% variance: {X.shape[1]} -> {compressed.shape[1]} features")
print(f"Average reconstruction error per pixel: {np.abs(X - restored).mean():.2f} (pixel range 0-16)")

# 3) PCA before a model: fewer features, faster, often similar accuracy
for n in [5, 10, 20, 40, None]:
    steps = [StandardScaler()] + ([PCA(n_components=n)] if n else []) + [LogisticRegression(max_iter=3000)]
    score = cross_val_score(make_pipeline(*steps), X, y, cv=5).mean()
    print(f"{'all 64' if n is None else n:>6} features -> accuracy {score:.3f}")

# 4) Which original features matter in a component? Look at its loadings.
first = pca_full.components_[0]
print("\nPixels with the largest weight in component 1:", np.argsort(np.abs(first))[::-1][:5].tolist())

# Notes:
#  - Scale features first when they use different units (PCA chases big variances).
#  - Components are combinations of all features, so they are harder to interpret.
#  - PCA only captures straight-line structure; see 06 for non-linear methods.
