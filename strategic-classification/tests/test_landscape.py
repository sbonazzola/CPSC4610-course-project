import numpy as np
import pytest

from strategic import landscape
from strategic.algorithm1 import accuracies_at
from strategic.sample_size import simulate_reviews


def two_humps():
    """Best peak at k = 2 (0.70), runner-up at k = 7 (0.68), small wiggle at k = 2.5."""
    k = np.linspace(0, 10, 1001)
    acc = np.maximum(0.70 - 0.004 * (k - 2) ** 2, 0.68 - 0.004 * (k - 7) ** 2)
    acc[250] += 0.0004
    return k, acc


def test_peaks_ignore_the_wiggle():
    k, acc = two_humps()
    assert [k[i] for i in landscape.curve_peaks(acc, 0.002)] == pytest.approx([2, 7])


def test_race_model():
    k, acc = two_humps()
    race = landscape.race_model(k, acc, lambda lo, hi: (hi - lo) / 10)
    assert race["deficit"] == pytest.approx(0.02)
    assert race["sd"] == pytest.approx(np.sqrt(0.5 - 0.02**2))
    m = landscape.samples_for(race, 0.05)
    assert landscape.p_wrong(race, m) == pytest.approx(0.05)


def test_race_model_matches_a_simulation():
    """Peaks at 0.3 and 0.725, about 0.01 apart. At the m where the model
    predicts 25% runner-up picks, the simulation should give about 25%."""
    rng = np.random.default_rng(0)
    z = rng.uniform(size=20_000)
    # accuracy goes up where legit is rare and down where it's common
    p_legit = np.select([z < 0.3, z < 0.5, z < 0.725], [0.3, 0.7, 0.3], default=0.7)
    y = np.where(rng.uniform(size=20_000) < p_legit, 1, -1)
    cutoffs = np.unique(z)
    race = landscape.race_model(cutoffs, accuracies_at(z, y, cutoffs),
                                lambda lo, hi: np.mean((z > lo) & (z <= hi)), prominence=0.005)
    m = int(landscape.samples_for(race, 0.25))
    learned, _ = simulate_reviews(z, y, [m], 400, np.random.default_rng(1))
    assert landscape.on_runner_up_side(race, learned[0]).mean() == pytest.approx(0.25, abs=0.08)


def test_chernoff_second_moment():
    draws = landscape.chernoff_sample(4000, np.random.default_rng(0))
    assert np.mean(draws**2) == pytest.approx(0.264, abs=0.02)
