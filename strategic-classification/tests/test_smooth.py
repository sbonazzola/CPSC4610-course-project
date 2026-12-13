import numpy as np
import pytest

from strategic.smooth import SmoothPopulation


@pytest.fixture
def smooth():
    rng = np.random.default_rng(0)
    z = rng.normal(size=400)
    y = np.where(z + rng.normal(size=400) > 0, 1, -1)
    return SmoothPopulation(z, y, 0.3)


def test_exact_accuracy_matches_a_big_sample(smooth):
    z, y = smooth.sample(400_000, np.random.default_rng(1))
    for k in (-0.5, 0.0, 0.7):
        assert smooth.accuracy(k)[0] == pytest.approx(np.mean(np.where(z > k, 1, -1) == y),
                                                      abs=3e-3)
    assert smooth.mass_between(-0.5, 0.7) == pytest.approx(np.mean((z > -0.5) & (z <= 0.7)),
                                                           abs=3e-3)


def test_derivatives_match_finite_differences(smooth):
    k, h = 0.1, 1e-3
    below, at, above = smooth.accuracy([k - h, k, k + h])
    assert smooth.curvature(k) == pytest.approx(-(above - 2 * at + below) / h**2 / 2, rel=1e-3)
    assert smooth.density(k) == pytest.approx(smooth.mass_between(k - h, k + h) / (2 * h),
                                              rel=1e-4)


def test_best_beats_every_grid_point(smooth):
    grid, acc = smooth.curve()
    k_star, opt = smooth.best(grid, acc)
    assert opt >= acc.max() - 1e-12
