"""Runs Algorithm 1 many times at each sample size and records the gaps."""

import numpy as np

from strategic.algorithm1 import accuracies_at, algorithm1, best_accuracy


def simulate(sample, accuracy, opt, m_grid, reps, rng):
    """Runs Algorithm 1 `reps` times for each m.

    sample(m, rng) draws a training set and accuracy(cutoffs) returns the true
    accuracies. Returns the learned cutoffs and their gaps, one row per m. No t
    since the cutoff doesn't depend on it.
    """
    cutoffs, gaps = [], []
    for m in m_grid:
        print(f"  m = {m:,}")
        k = np.array([algorithm1(*sample(m, rng)) for _ in range(reps)])
        gap = opt - accuracy(k)
        assert gap.min() > -1e-9  # smoothed OPT comes from an optimiser, allow rounding
        cutoffs.append(k)
        gaps.append(np.clip(gap, 0, None))
    return np.array(cutoffs), np.array(gaps)


def simulate_reviews(z, y, m_grid, reps, rng):
    """simulate() on the reviews, sampling with replacement (i.i.d.)."""
    def sample(m, rng):
        i = rng.integers(0, len(z), size=m)
        return z[i], y[i]

    return simulate(sample, lambda k: accuracies_at(z, y, k), best_accuracy(z, y),
                    m_grid, reps, rng)
