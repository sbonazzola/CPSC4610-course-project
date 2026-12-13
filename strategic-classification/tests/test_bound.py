import numpy as np
import pytest

from strategic import bound
from strategic.algorithm1 import accuracies_at, algorithm1, best_accuracy


def test_numbers_in_the_report():
    assert bound.epsilon_hardt(1000) == pytest.approx(1.50, abs=0.005)
    assert bound.epsilon_hardt(7076) == pytest.approx(0.631, abs=0.0005)
    assert bound.epsilon_dkw(7076) == pytest.approx(0.0704, abs=0.00005)
    assert bound.samples_needed(bound.epsilon_hardt, 1) == 2522
    assert bound.samples_needed(bound.epsilon_dkw, 1) == 36
    assert bound.samples_needed(bound.epsilon_hardt, 0.01) == 53_166_718
    assert bound.samples_needed(bound.epsilon_dkw, 0.01) == 350_563


@pytest.mark.parametrize("eps", [bound.epsilon_hardt, bound.epsilon_dkw])
def test_samples_needed_is_the_smallest_m(eps):
    m = bound.samples_needed(eps, 0.1)
    assert eps(m) < 0.1 <= eps(m - 1)


def test_dkw_proof_in_simulation():
    """400 samples of size 150. Max deviation <= 2 eta and gap <= 4 eta in 95%
    of runs, and gap <= 2 * deviation in every run (proof steps 2 and 3)."""
    rng = np.random.default_rng(11)
    z = rng.normal(size=3000)
    y = np.where(z + rng.normal(size=3000) > 0, 1, -1)
    opt = best_accuracy(z, y)
    # all distinct cutoffs (the sample's scores are a subset)
    cutoffs = np.append(-np.inf, np.unique(z))
    true_acc = accuracies_at(z, y, cutoffs)

    m, delta = 150, 0.05
    eta = np.sqrt(np.log(4 / delta) / (2 * m))
    assert bound.epsilon_dkw(m, delta) == pytest.approx(4 * eta)
    devs, gaps = [], []
    for _ in range(400):
        i = rng.integers(0, len(z), size=m)
        dev = np.max(np.abs(accuracies_at(z[i], y[i], cutoffs) - true_acc))
        gap = opt - accuracies_at(z, y, algorithm1(z[i], y[i]))
        assert gap <= 2 * dev + 1e-12
        devs.append(dev)
        gaps.append(gap)
    assert np.mean(np.array(devs) <= 2 * eta) >= 1 - delta
    assert np.mean(np.array(gaps) <= 4 * eta) >= 1 - delta
