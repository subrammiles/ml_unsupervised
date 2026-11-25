"""Anomaly detection: find rare, unusual records without labelled examples.

Uses: fraud, broken sensors, network intrusions, data-entry errors.
Three approaches: a statistical rule, Isolation Forest, Local Outlier Factor.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
# Card transactions: [amount, hour of day, km from home]
normal = np.column_stack([
    rng.lognormal(3.5, 0.6, 2_000),      # amounts around 30-60
    rng.normal(14, 3.5, 2_000),          # daytime
    rng.exponential(5, 2_000),           # usually near home
])
fraud = np.column_stack([
    rng.uniform(300, 1_500, 25),         # large amounts
    rng.uniform(1, 5, 25),               # middle of the night
    rng.uniform(200, 3_000, 25),         # far from home
])
subtle = np.column_stack([               # normal amount and time, but far away
    rng.lognormal(3.5, 0.6, 15),
    rng.normal(14, 3.5, 15),
    rng.uniform(150, 400, 15),
])
X = np.vstack([normal, fraud, subtle])
is_anomaly = np.array([0] * 2_000 + [1] * 40)  # labels are only used to EVALUATE
X_scaled = StandardScaler().fit_transform(X)
print(f"{len(X)} transactions, {is_anomaly.sum()} anomalies ({is_anomaly.mean():.1%})\n")


def evaluate(name, flagged):
    print(f"{name:<34} flagged {flagged.sum():>3}  "
          f"precision {precision_score(is_anomaly, flagged):.2f}  "
          f"recall {recall_score(is_anomaly, flagged):.2f}")


# 1) Statistical rule: flag any feature more than 3 standard deviations from its mean
evaluate("z-score > 3 on any feature", (np.abs(X_scaled) > 3).any(axis=1).astype(int))

# 2) Isolation Forest: anomalies are easy to isolate with few random splits.
#    contamination = expected share of anomalies (sets the cut-off)
iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=0).fit(X_scaled)
iso_flag = (iso.predict(X_scaled) == -1).astype(int)   # -1 = anomaly, 1 = normal
evaluate("Isolation Forest", iso_flag)

# 3) Local Outlier Factor: a point in a much sparser area than its neighbours
lof = LocalOutlierFactor(n_neighbors=30, contamination=0.02)
lof_flag = (lof.fit_predict(X_scaled) == -1).astype(int)
evaluate("Local Outlier Factor", lof_flag)

# Scores instead of yes/no: rank transactions for a human to review
scores = -iso.score_samples(X_scaled)  # higher = more unusual
top = np.argsort(scores)[::-1][:10]
print(f"\nTop 10 most unusual: {is_anomaly[top].sum()} are real anomalies")
amount, hour, km = X[top[0]]
print(f"Most unusual: amount {amount:.0f}, hour {hour:.1f}, {km:.0f} km from home")

# Which kind does each method miss?
print(f"\nObvious fraud caught by Isolation Forest: {iso_flag[2_000:2_025].sum()}/25")
print(f"Subtle cases caught by Isolation Forest:  {iso_flag[2_025:].sum()}/15")

# In practice: there are no labels to check against, so review the top-ranked
# cases, set the threshold by how many alerts people can handle, and feed
# confirmed cases back (later a supervised model can use them).
