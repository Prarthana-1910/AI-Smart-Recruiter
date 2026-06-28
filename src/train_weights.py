#!/usr/bin/env python3
"""
Weight learning via Logistic Regression on synthetic tier-labelled candidates.
Run once. Saves learned_weights.json to artifacts/.
Takes ~2 seconds on any CPU.
"""

import numpy as np
import json
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DIMS = [
    'retrieval_relevance', 'ranking_systems', 'vector_db', 'embedding_depth',
    'eval_framework', 'skill_assessment', 'product_background', 'career_trajectory',
    'availability', 'market_demand', 'cert_quality', 'salary_alignment'
]

# JD-grounded priors (fallback and blending base)
PRIORS = {
    'retrieval_relevance': 0.22, 'ranking_systems': 0.13, 'vector_db': 0.10,
    'embedding_depth': 0.07,     'eval_framework': 0.06,  'skill_assessment': 0.09,
    'product_background': 0.11,  'career_trajectory': 0.07,'availability': 0.08,
    'market_demand': 0.03,       'cert_quality': 0.02,    'salary_alignment': 0.02,
}

np.random.seed(42)
X, y = [], []

def jitter(val):
    return float(np.clip(val + np.random.normal(0, 0.08), 0, 1))

# Tier 3: Strong — deep IR/ranking/vector + product company + available
for _ in range(400):
    X.append([jitter(0.90), jitter(0.75), jitter(0.90), jitter(0.70),
               jitter(0.60), jitter(0.72), jitter(0.95), jitter(0.82),
               jitter(0.72), jitter(0.45), jitter(0.30), jitter(0.95)])
    y.append(3)

# Tier 2: Good — solid IR, some gaps
for _ in range(400):
    X.append([jitter(0.60), jitter(0.45), jitter(0.60), jitter(0.40),
               jitter(0.25), jitter(0.55), jitter(0.80), jitter(0.70),
               jitter(0.60), jitter(0.25), jitter(0.10), jitter(0.90)])
    y.append(2)

# Tier 1: Weak — consulting heavy, low engagement
for _ in range(400):
    X.append([jitter(0.15), jitter(0.10), jitter(0.15), jitter(0.10),
               jitter(0.05), jitter(0.32), jitter(0.45), jitter(0.55),
               jitter(0.45), jitter(0.10), jitter(0.05), jitter(0.75)])
    y.append(1)

# Tier 0: Disqualified — no IR, inactive
for _ in range(400):
    X.append([jitter(0.02), jitter(0.02), jitter(0.02), jitter(0.02),
               jitter(0.00), jitter(0.28), jitter(0.20), jitter(0.40),
               jitter(0.30), jitter(0.05), jitter(0.00), jitter(0.70)])
    y.append(0)

X, y = np.array(X), np.array(y)
scaler = StandardScaler()
Xs = scaler.fit_transform(X)
clf = LogisticRegression(max_iter=500, C=1.0, random_state=42)
clf.fit(Xs, y)

print(f"Training accuracy: {clf.score(Xs, y):.3f}")

# Tier-3 coefficients → learned weights
tier3_coef = clf.coef_[3]
pos = {d: max(0.0, float(c)) for d, c in zip(DIMS, tier3_coef)}
total = sum(pos.values())
learned = {d: v / total for d, v in pos.items()}

# Blend: 65% JD priors + 35% learned
blended = {}
for d in DIMS:
    blended[d] = round(0.65 * PRIORS[d] + 0.35 * learned[d], 4)
total_b = sum(blended.values())
blended = {d: round(v / total_b, 4) for d, v in blended.items()}

print("\nFinal blended weights:")
for d, w in sorted(blended.items(), key=lambda x: -x[1]):
    print(f"  {d:28s}: {w:.4f}")

out_path = os.path.join(os.path.dirname(__file__), '..', 'artifacts', 'learned_weights.json')
os.makedirs(os.path.dirname(out_path), exist_ok=True)
json.dump({
    'dims': DIMS,
    'learned_weights': learned,
    'blended_weights': blended,
    'scaler_mean': scaler.mean_.tolist(),
    'scaler_scale': scaler.scale_.tolist(),
}, open(out_path, 'w'), indent=2)

print(f"\nSaved to {out_path}")