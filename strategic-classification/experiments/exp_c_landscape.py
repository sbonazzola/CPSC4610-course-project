"""Experiment C (Sections 7 to 9, Figures 3 to 5). Race between the two best
cutoffs, and the cube-root law on the smoothed data.

    python -m experiments.exp_c_landscape   # ~5 min
"""

import json
from pathlib import Path

import numpy as np

from strategic import data, figures, landscape
from strategic.algorithm1 import accuracies_at
from strategic.sample_size import simulate, simulate_reviews
from strategic.smooth import SmoothPopulation, silverman_bandwidth

# same grid and seed as Experiment B, so same samples
M_GRID_REAL = [25, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
M_GRID_SMOOTH = M_GRID_REAL + [200_000, 500_000, 1_000_000]
REPS, SEED = 1000, 0
DELTA = 0.05
CHERNOFF_DRAWS = 20_000

z, y = data.population()

# review data
cutoffs = np.unique(z)
acc = accuracies_at(z, y, cutoffs)
real_race = landscape.race_model(cutoffs, acc, lambda lo, hi: np.mean((z > lo) & (z <= hi)))
print(f"Review data: D = {real_race['deficit'] * 100:.2f} points, s = {real_race['sd']:.3f}")
real_cutoffs, real_gaps = simulate_reviews(z, y, M_GRID_REAL, REPS, np.random.default_rng(SEED))
real_rows = landscape.race_rows(M_GRID_REAL, real_cutoffs, real_gaps, real_race)

# smoothed data
smooth = SmoothPopulation(z, y, silverman_bandwidth(z))
grid, grid_acc = smooth.curve()
k_star, smooth_opt = smooth.best(grid, grid_acc)
smooth_race = landscape.race_model(grid, grid_acc, smooth.mass_between)
a, f = smooth.curvature(k_star), smooth.density(k_star)
print(f"Smoothed data (h = {smooth.h:.3f}): OPT {smooth_opt:.2%}, "
      f"D = {smooth_race['deficit'] * 100:.2f} points, s = {smooth_race['sd']:.3f}, "
      f"a = {a:.4f}, f = {f:.4f}")

rng = np.random.default_rng(SEED + 1)
z2_mean = np.mean(landscape.chernoff_sample(CHERNOFF_DRAWS, rng) ** 2)
print(f"E[Z^2] = {z2_mean:.4f} from {CHERNOFF_DRAWS:,} draws of Chernoff's Z")

smooth_cutoffs, smooth_gaps = simulate(smooth.sample, smooth.accuracy, smooth_opt,
                                       M_GRID_SMOOTH, REPS, rng)
smooth_rows = landscape.race_rows(M_GRID_SMOOTH, smooth_cutoffs, smooth_gaps, smooth_race)
for row in smooth_rows:
    row["model_mean"] = landscape.model_mean_gap(smooth_race, row["m"], a, f, z2_mean)


def race_line(name, race):
    return (f"**{name}.** Best cutoff {race['best']['accuracy']:.2%}, runner-up "
            f"{race['runner_up']['accuracy']:.2%}: D = {race['deficit'] * 100:.2f} points, "
            f"s = {race['sd']:.3f}; the runner-up is ruled out (5%) from "
            f"m = {landscape.samples_for(race, DELTA):,.0f}.")


lines = [race_line("Review data", real_race), "",
         "| m | runner-up learned (simulation) | model Φ(−D√m/s) "
         "| share of the mean gap from runner-up picks |",
         "|---:|---:|---:|---:|"]
for r in real_rows:
    lines.append(f"| {r['m']:,} | {r['p_wrong_observed']:.1%} | {r['p_wrong_predicted']:.1%} | "
                 f"{r['share_of_mean_from_wrong_peak']:.1%} |")
lines += ["", race_line("Smoothed data", smooth_race), "",
          "| m | runner-up learned (simulation) | model Φ(−D√m/s) | mean gap (points) "
          "| model mean (points) |",
          "|---:|---:|---:|---:|---:|"]
for r in smooth_rows:
    lines.append(f"| {r['m']:,} | {r['p_wrong_observed']:.1%} | {r['p_wrong_predicted']:.1%} | "
                 f"{r['mean_gap'] * 100:.3g} | {r['model_mean'] * 100:.3g} |")
table = "\n".join(lines) + "\n"

results = {
    "settings": {"reps": REPS, "seed": SEED, "delta": DELTA, "population_size": len(z),
                 "chernoff_draws": CHERNOFF_DRAWS},
    "review_data": {"race": real_race,
                    "runner_up_ruled_out_m": landscape.samples_for(real_race, DELTA),
                    "rows": real_rows},
    "smoothed_data": {"bandwidth": smooth.h, "opt": smooth_opt, "best_cutoff": k_star,
                      "curvature_a": a, "density_f": f, "race": smooth_race,
                      "runner_up_ruled_out_m": landscape.samples_for(smooth_race, DELTA),
                      "rows": smooth_rows},
    "chernoff": {"E_Z2": z2_mean},
}
Path("results/exp_c.json").write_text(json.dumps(results, indent=2))
Path("results/exp_c_table.md").write_text(table)
figures.figure3(cutoffs, acc, z, real_race)
figures.figure4(real_rows, smooth_rows, real_race, smooth_race)
figures.figure5(smooth_rows, smooth_race, a, f, z2_mean)
print(table)
