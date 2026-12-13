"""The game with cost c(x, y) = (2/t) <alpha, y - x>_+, simulated directly.
Used by the tests, algorithm1_bruteforce and Experiment A."""

import numpy as np


def best_response(z, bar, t):
    """Scores after gaming. Acceptance is worth 2 and moving up by d costs 2d/t,
    so anyone less than t below the bar moves up to it."""
    if t == 0:
        return z
    cost = 2 / t * (bar - z)
    return np.where((z < bar) & (cost < 2), bar, z)  # cost == 2 means they stay


def strategic_accuracy(z, y, bar, t):
    """Accuracy of the bar after gaming."""
    accepted = best_response(z, bar, t) >= bar
    return np.mean(np.where(accepted, 1, -1) == y)


def game_linear_filter(model, X, alpha, margin=1e-6):
    """Experiment A. Moves every point along d, the part of w orthogonal to
    alpha, until it is past the filter's boundary. Moving along d costs nothing.
    Returns the gamed X and the largest cost paid (0 up to rounding)."""
    w, b = model.coef_.ravel(), model.intercept_[0]
    d = w - (w @ alpha) / (alpha @ alpha) * alpha  # free direction
    steps = np.maximum(0, -(X @ w + b) / (w @ d)) + margin
    X_gamed = X + steps[:, None] * d
    return X_gamed, np.max(np.maximum(0, (X_gamed - X) @ alpha))
