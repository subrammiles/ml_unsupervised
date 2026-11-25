"""End-to-end project: segment customers from their purchase history (RFM).

Steps:
 1. Build features per customer: Recency, Frequency, Monetary value
 2. Fix skew with a log transform, then scale
 3. Choose the number of clusters
 4. Profile and name each segment
 5. Assign new customers to segments
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

rng = np.random.default_rng(3)
today = pd.Timestamp("2025-06-30")

# 1) Raw transaction log for four kinds of customers (unknown to the analysis)
profiles = {  # customers, orders per year, average order value, days since last order
    "loyal": (120, 25, 60, 10),
    "big_spender": (40, 8, 400, 30),
    "occasional": (250, 4, 40, 90),
    "lapsed": (150, 2, 50, 300),
}
rows, cid = [], 0
for kind, (count, orders, value, last) in profiles.items():
    for _ in range(count):
        cid += 1
        n_orders = max(1, rng.poisson(orders))
        last_order = today - pd.Timedelta(days=int(rng.exponential(last)) + 1)
        for k in range(n_orders):
            rows.append({
                "customer_id": cid,
                "date": last_order - pd.Timedelta(days=int(rng.uniform(0, 365)) if k else 0),
                "amount": round(rng.lognormal(np.log(value), 0.4), 2),
            })
transactions = pd.DataFrame(rows)
print(f"{len(transactions):,} transactions from {transactions['customer_id'].nunique()} customers\n")

# RFM features per customer
rfm = transactions.groupby("customer_id").agg(
    recency=("date", lambda d: (today - d.max()).days),
    frequency=("date", "count"),
    monetary=("amount", "sum"),
)
print("RFM summary:\n", rfm.describe().round(1).loc[["mean", "50%", "max"]], "\n")

# 2) Spending and frequency are right-skewed, so log them first, then scale
prep = make_pipeline(FunctionTransformer(np.log1p), StandardScaler())
features = prep.fit_transform(rfm)

# 3) Choose k with the silhouette score
print(" k | silhouette")
scores = {}
for k in range(2, 8):
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(features)
    scores[k] = silhouette_score(features, labels)
    print(f"{k:>2} | {scores[k]:.3f}")
print(f"Highest silhouette: k = {max(scores, key=scores.get)}")
# Silhouette often prefers a coarse split (here: "active" vs "not active").
# That is mathematically tidy but too broad to act on. Analysts usually weigh
# the metric against how USEFUL the segments are, and check several k values.
best_k = 4
print(f"Chosen k = {best_k} (more actionable segments; silhouette still reasonable)\n")

# 4) Fit and profile the segments in ORIGINAL units, so they can be explained
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=0).fit(features)
rfm["segment"] = kmeans.labels_
profile = rfm.groupby("segment").agg(
    customers=("recency", "size"),
    recency_days=("recency", "median"),
    orders=("frequency", "median"),
    total_spend=("monetary", "median"),
)


def name_segment(row):
    if row["recency_days"] > 180:
        return "Lapsed: win-back offer"
    if row["total_spend"] > 2 * profile["total_spend"].median():
        return "High value: VIP treatment"
    if row["recency_days"] <= 30:
        return "Recent, small: nudge to buy again"
    return "Cooling off: reminder before they lapse"


profile["suggested_action"] = profile.apply(name_segment, axis=1)
print(profile.round(0).to_string(), "\n")

# 5) New customers go through the SAME preprocessing, then predict
new_customers = pd.DataFrame(
    {"recency": [5, 400], "frequency": [30, 1], "monetary": [1_800, 45]}
)
segments = kmeans.predict(prep.transform(new_customers))
for (_, c), s in zip(new_customers.iterrows(), segments):
    print(f"recency {c['recency']:>3}, orders {c['frequency']:>2}, spend {c['monetary']:>5} "
          f"-> segment {s}: {profile.loc[s, 'suggested_action']}")

# The clusters are a starting point: check them with the business, and
# re-run regularly because customers move between segments.
