import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from strategic import game


def test_best_response():
    # bar 5, t = 2. Scores above 3 move to 5, at 3 the cost is 2 so it stays.
    z = np.array([1.0, 3.0, 3.5, 4.9, 5.0, 7.0])
    assert game.best_response(z, bar=5, t=2).tolist() == [1, 3, 5, 5, 5, 7]
    assert game.best_response(z, bar=5, t=0).tolist() == z.tolist()


def test_worked_example():
    """Same six reviews as test_algorithm1. Bar 10 with t = 10 accepts everyone
    (3 of 6 correct). Raising it by t to 20 gives 5 of 6."""
    z = np.array([2.0, 8, 14, 17, 25, 30])
    y = np.array([-1, -1, 1, -1, 1, 1])
    assert game.strategic_accuracy(z, y, bar=10, t=10) == pytest.approx(3 / 6)
    assert game.strategic_accuracy(z, y, bar=20, t=10) == pytest.approx(5 / 6)


def test_gaming_a_linear_filter_is_free_and_gets_everyone_in():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 6))
    y = np.where(X[:, 0] - X[:, 1] + 0.3 * rng.normal(size=400) > 0, 1, -1)
    alpha = np.array([1.0, 0.5, -1.0, 0.0, 0.2, 1.0])
    model = LogisticRegression().fit(X, y)
    X_gamed, max_cost = game.game_linear_filter(model, X, alpha)
    assert max_cost < 1e-9
    assert np.all(model.predict(X_gamed) == 1)
