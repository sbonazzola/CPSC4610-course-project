"""Experiment A (Table 1). Logistic regression on Levanon & Rosenfeld's test
split, before and after gaming.

    python -m experiments.exp_a_check
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from strategic import data
from strategic.game import game_linear_filter

# their test accuracies (results files in their repo)
THEIRS = {"no_gaming": 0.808, "gamed": 0.512}

X_train, y_train = data.load("train")
X_test, y_test = data.load("test")
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
X_gamed, max_cost = game_linear_filter(model, X_test, data.ALPHA)
ours = {"no_gaming": model.score(X_test, y_test), "gamed": model.score(X_gamed, y_test)}
share_legit = np.mean(y_test == 1)

table = "| Test accuracy | Mine | Levanon & Rosenfeld |\n|---|---:|---:|\n"
for key, label in [("no_gaming", "Logistic regression, no gaming"),
                   ("gamed", "Logistic regression, gamed")]:
    table += f"| {label} | {ours[key]:.1%} | {THEIRS[key]:.1%} |\n"

results = {"normal_filter": {**ours, "share_legit_in_test": share_legit,
                             "max_cost_paid_when_gaming": max_cost},
           "lr21_reported": THEIRS}
Path("results/exp_a.json").write_text(json.dumps(results, indent=2))
Path("results/exp_a_table.md").write_text(table)

print(table)
print(f"Share of legit reviews in test: {share_legit:.1%}")
print(f"Largest cost paid when gaming the filter: {max_cost:.1e}")
