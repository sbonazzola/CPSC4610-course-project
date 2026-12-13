"""Peaks of the accuracy curve, the race model and the cube-root law
(Sections 7 to 9)."""

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import norm


def curve_peaks(acc, prominence):
    """Indices of the local maxima, best first. A peak is kept only if the curve
    drops by at least `prominence` between it and every higher peak."""
    # pad with -inf so the ends can be peaks, plateau_size=1 for flat tops
    candidates, _ = find_peaks(np.r_[-np.inf, acc, -np.inf], plateau_size=1)
    peaks = []
    for i in sorted(candidates - 1, key=lambda i: -acc[i]):
        if all(acc[i] - acc[min(i, j):max(i, j) + 1].min() >= prominence for j in peaks):
            peaks.append(i)
    return peaks


def race_model(cutoffs, acc, mass_between, prominence=0.001):
    """Race between the best peak and the runner-up. mass_between(lo, hi) is
    P(lo < z <= hi). The runner-up is the peak with the longest race, (s/D)^2,
    not the second highest one, which is often a small bump next to the best."""
    peaks = curve_peaks(acc, prominence)
    best = peaks[0]

    def deficit_and_sd(i):
        lo, hi = sorted([cutoffs[best], cutoffs[i]])
        deficit = acc[best] - acc[i]
        return deficit, np.sqrt(mass_between(lo, hi) - deficit**2)

    def race_length(i):
        deficit, sd = deficit_and_sd(i)
        return (sd / deficit) ** 2

    runner_up = max(peaks[1:], key=race_length)
    deficit, sd = deficit_and_sd(runner_up)
    lo, hi = sorted([cutoffs[best], cutoffs[runner_up]])
    between = (cutoffs > lo) & (cutoffs < hi)
    dip = cutoffs[between][np.argmin(acc[between])]  # cutoffs past the dip count as the runner-up
    return {"best": {"cutoff": cutoffs[best], "accuracy": acc[best]},
            "runner_up": {"cutoff": cutoffs[runner_up], "accuracy": acc[runner_up]},
            "dip": dip, "deficit": deficit, "sd": sd}


def p_wrong(race, m):
    """P(learn the runner-up) = Phi(-D sqrt(m) / s)."""
    return norm.cdf(-race["deficit"] * np.sqrt(m) / race["sd"])


def samples_for(race, p):
    """m where p_wrong = p."""
    return (race["sd"] * norm.ppf(1 - p) / race["deficit"]) ** 2


def on_runner_up_side(race, cutoffs):
    if race["runner_up"]["cutoff"] > race["best"]["cutoff"]:
        return cutoffs > race["dip"]
    return cutoffs < race["dip"]


def race_rows(m_grid, cutoffs, gaps, race):
    """Per m, the share of runs that learned the runner-up (simulated and
    predicted), and the share of the total gap from those runs."""
    rows = []
    for m, k, gap in zip(m_grid, cutoffs, gaps):
        wrong = on_runner_up_side(race, k)
        rows.append({"m": m, "mean_gap": gap.mean(), "p_wrong_observed": wrong.mean(),
                     "p_wrong_predicted": p_wrong(race, m),
                     "share_of_mean_from_wrong_peak":
                         gap[wrong].sum() / gap.sum() if gap.sum() > 0 else 0.0})
    return rows


def chernoff_sample(n, rng, half_width=2.5, step=1e-3):
    """n draws of Chernoff's Z = argmax_s [W(s) - s^2], W a two-sided Brownian
    motion, simulated on a grid. E[Z^2] is about 0.26."""
    s = np.arange(step, half_width + step / 2, step)
    draws = []
    for start in range(0, n, 1000):  # batches of 1000 to save memory
        size = min(1000, n - start)
        right = np.cumsum(rng.standard_normal((size, len(s))) * np.sqrt(step), 1) - s**2
        left = np.cumsum(rng.standard_normal((size, len(s))) * np.sqrt(step), 1) - s**2
        z = np.where(right.max(1) > left.max(1), s[right.argmax(1)], -s[left.argmax(1)])
        # both sides below 0 means the max is at s = 0
        draws.append(np.where(np.maximum(right.max(1), left.max(1)) < 0, 0, z))
    return np.concatenate(draws)


def cube_root_scale(m, a, f):
    """f^(2/3) a^(-1/3) m^(-2/3), with a = -acc''(k*)/2 and f the density at k*.
    The mean gap after the race is E[Z^2] times this."""
    return f ** (2 / 3) * a ** (-1 / 3) * m ** (-2 / 3)


def model_mean_gap(race, m, a, f, z2_mean):
    """Model of the mean gap, race term + cube-root term."""
    return p_wrong(race, m) * race["deficit"] + z2_mean * cube_root_scale(m, a, f)
