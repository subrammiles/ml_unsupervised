"""Association rules (market basket analysis): "people who buy X also buy Y".

support(X)         = share of baskets containing X
confidence(X -> Y) = P(Y | X) = support(X and Y) / support(X)
lift(X -> Y)       = confidence / support(Y)
                     > 1: X makes Y more likely;  = 1: unrelated;  < 1: less likely
Apriori idea: an itemset can only be frequent if all its subsets are frequent,
so we only extend itemsets that already passed the support threshold.
"""
from itertools import combinations

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
items = ["bread", "milk", "eggs", "butter", "coffee", "sugar", "beer", "chips", "diapers"]
baskets = []
for _ in range(1_000):
    basket = set(rng.choice(items, size=rng.integers(1, 4), replace=False))
    if "bread" in basket and rng.random() < 0.6:
        basket.add("butter")
    if "coffee" in basket and rng.random() < 0.5:
        basket.add("sugar")
    if "beer" in basket and rng.random() < 0.7:
        basket.add("chips")
    if "diapers" in basket and rng.random() < 0.4:
        basket.add("beer")
    baskets.append(basket)

# One-hot table: one row per basket, one True/False column per item
table = pd.DataFrame([[item in b for item in items] for b in baskets], columns=items)
print("First baskets:\n", table.head(3).astype(int), "\n")
print("Item support:\n", table.mean().sort_values(ascending=False).round(3), "\n")


def support(itemset):
    return table[list(itemset)].all(axis=1).mean()


# Apriori: frequent single items, then pairs built only from frequent items
min_support = 0.05
frequent_1 = [i for i in items if support([i]) >= min_support]
frequent_2 = [pair for pair in combinations(frequent_1, 2) if support(pair) >= min_support]
print(f"Frequent items: {len(frequent_1)}, frequent pairs: {len(frequent_2)}")

# Rules from each frequent pair, in both directions
rules = []
for a, b in frequent_2:
    for x, y in [(a, b), (b, a)]:
        s_xy = support([x, y])
        confidence = s_xy / support([x])
        rules.append({
            "rule": f"{x} -> {y}",
            "support": s_xy,
            "confidence": confidence,
            "lift": confidence / support([y]),
        })
rules = pd.DataFrame(rules)

strong = rules[(rules["confidence"] >= 0.4) & (rules["lift"] > 1.2)]
print("\nStrong rules (confidence >= 0.4, lift > 1.2):")
print(strong.sort_values("lift", ascending=False).round(3).to_string(index=False))

print("\nWeakest rules by lift (items bought together less than chance):")
print(rules.nsmallest(3, "lift").round(3).to_string(index=False))

# Why lift matters: a rule can have decent confidence just because the right-hand
# item is popular. Lift corrects for that.
# For real data, the mlxtend library provides apriori() and association_rules().
