import numpy as np
import pytest

from strategic.algorithm1 import accuracies_at, algorithm1, algorithm1_bruteforce, best_accuracy
from strategic.game import strategic_accuracy


@pytest.mark.parametrize("t", [1, 2, 5])
def test_fast_version_matches_playing_the_game(t):
    """300 random samples per t. Integer scores give many ties and exact costs."""
    rng = np.random.default_rng(12345)
    for _ in range(300):
        m = rng.integers(1, 31)
        z = rng.integers(0, 21, size=m).astype(float)
        y = rng.choice([-1, 1], size=m)
        k = algorithm1(z, y)
        assert k + t == algorithm1_bruteforce(z, y, t)
        assert accuracies_at(z, y, k) == pytest.approx(strategic_accuracy(z, y, k + t, t))


def test_worked_example():
    """Six reviews, worked by hand. Best bar 18 (cutoff 8), 5 of 6 correct."""
    z = np.array([2.0, 8, 14, 17, 25, 30])
    y = np.array([-1, -1, 1, -1, 1, 1])
    assert algorithm1(z, y) == 8
    assert accuracies_at(z, y, 8) == pytest.approx(5 / 6)


def test_accuracies_match_a_direct_count():
    rng = np.random.default_rng(7)
    z = rng.integers(0, 15, size=80).astype(float)  # many ties
    y = rng.choice([-1, 1], size=80)
    cutoffs = np.unique(z)
    direct = [np.mean(np.where(z > k, 1, -1) == y) for k in cutoffs]
    assert accuracies_at(z, y, cutoffs) == pytest.approx(direct)


def test_best_accuracy_can_accept_everyone():
    assert best_accuracy(np.array([1.0, 2, 3]), np.array([1, 1, 1])) == 1
