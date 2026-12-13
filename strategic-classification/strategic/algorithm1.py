"""Algorithm 1 of Hardt et al. (2016) for a linear cost.

It tries the bars z_i + t and +inf and keeps the one with the best training
accuracy after gaming. After gaming, bar z_i + t accepts z > z_i, so the
accuracies can be counted without simulating the game, and the learned cutoff
does not depend on t.
"""

import numpy as np

from strategic.game import strategic_accuracy


def accuracies_at(z, y, cutoffs):
    """Accuracy of the rule z > k at each cutoff k, in O(n log n)."""
    order = np.argsort(z)
    z, y = z[order], y[order]
    spam_below = np.concatenate([[0], np.cumsum(y == -1)])  # spam among the j lowest scores
    legit_below = np.concatenate([[0], np.cumsum(y == 1)])
    j = np.searchsorted(z, cutoffs, side="right")  # number of scores <= k (rejected)
    # correct = spam rejected + legit accepted
    return (spam_below[j] + legit_below[-1] - legit_below[j]) / len(z)


def best_accuracy(z, y):
    """OPT. Also tries accepting everyone (k = -inf)."""
    return accuracies_at(z, y, np.append(-np.inf, np.unique(z))).max()


def algorithm1(z, y):
    """Returns the learned cutoff (the bar is cutoff + t). The +inf bar is
    covered by the cutoff max(z), which also rejects everyone."""
    cutoffs = np.unique(z)
    return cutoffs[np.argmax(accuracies_at(z, y, cutoffs))]  # ties go to the lowest bar


def algorithm1_bruteforce(z, y, t):
    """Slow O(m^2) version that simulates the game for every bar. Returns the
    bar. Only used in the tests."""
    bars = np.append(np.sort(z + t), np.inf)
    return bars[np.argmax([strategic_accuracy(z, y, s, t) for s in bars])]
