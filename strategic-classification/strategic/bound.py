"""Hardt et al.'s bound (Corollary 2.4) and the DKW bound."""

import numpy as np


def epsilon_hardt(m, delta=0.05):
    return 16 * np.sqrt(np.log(m + 1) / m) + 8 * np.sqrt(np.log(2 / delta) / (8 * m))


def epsilon_dkw(m, delta=0.05):
    return np.sqrt(8 * np.log(4 / delta) / m)


def samples_needed(bound, target, delta=0.05):
    """Smallest m with bound(m) < target, by doubling and then bisection."""
    hi = 1
    while bound(hi, delta) >= target:
        hi *= 2
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if bound(mid, delta) < target:
            hi = mid
        else:
            lo = mid
    return hi
