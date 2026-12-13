"""Experiment B (Section 6, Figure 2, Table 2). Gap of Algorithm 1 vs both
bounds, sampling from all 7,076 reviews.

    python -m experiments.exp_b_sample_size   # ~35 s
"""

import json
from pathlib import Path

import numpy as np

from strategic import bound, data, figures
from strategic.algorithm1 import best_accuracy
from strategic.sample_size import simulate_reviews

M_GRID = [25, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
REPS, SEED = 1000, 0
DELTA = 0.05  # bounds hold w.p. 95%, so compare with the 95th percentile
TARGETS = [0.05, 0.02, 0.01]  # Table 2

z, y = data.population()
opt = best_accuracy(z, y)
print(f"OPT = {opt:.2%}, {REPS} runs per m")
_, gaps = simulate_reviews(z, y, M_GRID, REPS, np.random.default_rng(SEED))

rows = []
for m, gap in zip(M_GRID, gaps):
    q95 = np.quantile(gap, 1 - DELTA, method="inverted_cdf")  # the 950th smallest
    hardt, dkw = bound.epsilon_hardt(m, DELTA), bound.epsilon_dkw(m, DELTA)
    rows.append({"m": m, "mean_gap": gap.mean(), "q95_gap": q95,
                 "epsilon_hardt": hardt, "epsilon_dkw": dkw,
                 "hardt_over_q95": hardt / q95 if q95 > 0 else np.inf,
                 "dkw_over_q95": dkw / q95 if q95 > 0 else np.inf})

# samples each bound needs per target, and the first m on the grid that got there
needed = [{"target": target,
           "hardt_needs": bound.samples_needed(bound.epsilon_hardt, target, DELTA),
           "dkw_needs": bound.samples_needed(bound.epsilon_dkw, target, DELTA),
           "observed_grid_m": next((r["m"] for r in rows if r["q95_gap"] < target), None)}
          for target in TARGETS]

lines = ["| m | mean gap | 95th pct gap | DKW ε | Hardt et al. ε | DKW ÷ gap | Hardt ÷ gap |",
         "|---|---|---|---|---|---|---|"]
for r in rows:
    ratios = ["∞" if np.isinf(x) else f"{x:,.0f}"
              for x in (r["dkw_over_q95"], r["hardt_over_q95"])]
    lines.append(f"| {r['m']:,} | {r['mean_gap']:.4f} | {r['q95_gap']:.4f} | "
                 f"{r['epsilon_dkw']:.3f} | {r['epsilon_hardt']:.3f} | {ratios[0]} | {ratios[1]} |")
lines += ["", "| Gap target | Hardt et al. needs | DKW needs | Observed (first m on the grid) |",
          "|---|---|---|---|"]
for r in needed:
    observed = f"{r['observed_grid_m']:,}" if r["observed_grid_m"] else "beyond grid"
    lines.append(f"| {r['target']:.2f} | {r['hardt_needs']:,} | {r['dkw_needs']:,} | {observed} |")
table = "\n".join(lines) + "\n"

n = len(z)
results = {
    "settings": {"reps": REPS, "seed": SEED, "delta": DELTA, "population_size": n},
    "opt_accuracy": opt,
    "rows": rows,
    "data_needed": needed,
    "hardt_at_population_size": {"epsilon": bound.epsilon_hardt(n, DELTA),
                                 "log_term": 16 * np.sqrt(np.log(n + 1) / n)},
    "smallest_useful_m": {"hardt": bound.samples_needed(bound.epsilon_hardt, 1, DELTA),
                          "dkw": bound.samples_needed(bound.epsilon_dkw, 1, DELTA)},
}
Path("results/exp_b.json").write_text(json.dumps(results, indent=2))
Path("results/exp_b_table.md").write_text(table)
figures.figure2(rows, DELTA)
print(table)
