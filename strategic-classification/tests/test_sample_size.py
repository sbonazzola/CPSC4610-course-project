import numpy as np

from strategic.sample_size import simulate_reviews


def test_simulation_is_reproducible_and_more_data_helps():
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    y = np.where(z + rng.normal(size=500) > 0, 1, -1)
    _, gaps = simulate_reviews(z, y, [20, 200], 30, np.random.default_rng(1))
    _, again = simulate_reviews(z, y, [20, 200], 30, np.random.default_rng(1))
    assert np.array_equal(gaps, again)
    assert gaps.min() >= 0
    assert gaps[1].mean() < gaps[0].mean()
