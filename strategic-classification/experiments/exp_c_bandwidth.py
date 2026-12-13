"""Experiment C check (Section 9). Halve and double the bandwidth h.

    python -m experiments.exp_c_bandwidth   # ~4 min
"""

import json
from pathlib import Path

import numpy as np

from strategic import data, landscape
from strategic.sample_size import simulate
from strategic.smooth import SmoothPopulation, silverman_bandwidth

SCALES = [0.5, 1.0, 2.0]
M_GRID = [1_000, 10_000, 100_000, 1_000_000]
REPS, SEED = 400, 0
DELTA = 0.05

z, y = data.population()
rng = np.random.default_rng(SEED)
z2_mean = np.mean(landscape.chernoff_sample(20_000, rng) ** 2)
h0 = silverman_bandwidth(z)

results = []
lines = ["| bandwidth h | OPT | D (points) | s | ruled out (5%) from | m "
         "| runner-up learned: sim / model | mean gap: sim / model (points) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
for scale in SCALES:
    print(f"h x {scale}")
    smooth = SmoothPopulation(z, y, scale * h0)
    grid, acc = smooth.curve()
    k_star, opt = smooth.best(grid, acc)
    race = landscape.race_model(grid, acc, smooth.mass_between)
    a, f = smooth.curvature(k_star), smooth.density(k_star)
    cutoffs, gaps = simulate(smooth.sample, smooth.accuracy, opt, M_GRID, REPS, rng)
    rows = landscape.race_rows(M_GRID, cutoffs, gaps, race)
    for row in rows:
        row["model_mean"] = landscape.model_mean_gap(race, row["m"], a, f, z2_mean)
    results.append({"scale": scale, "bandwidth": smooth.h, "opt": opt, "curvature_a": a,
                    "density_f": f, "race": race, "rows": rows})

    for i, r in enumerate(rows):
        if i == 0:
            head = (f"| {smooth.h:.3f} (×{scale:g}) | {opt:.2%} | {race['deficit'] * 100:.2f} "
                    f"| {race['sd']:.3f} | {landscape.samples_for(race, DELTA):,.0f} ")
        else:
            head = "| | | | | "
        lines.append(head + f"| {r['m']:,} | {r['p_wrong_observed']:.0%} / "
                     f"{r['p_wrong_predicted']:.0%} | {r['mean_gap'] * 100:.3g} / "
                     f"{r['model_mean'] * 100:.3g} |")
table = "\n".join(lines) + "\n"

results = {"settings": {"reps": REPS, "seed": SEED}, "chernoff": {"E_Z2": z2_mean},
           "results": results}
Path("results/exp_c_bandwidth.json").write_text(json.dumps(results, indent=2))
Path("results/exp_c_bandwidth_table.md").write_text(table)
print(table)
