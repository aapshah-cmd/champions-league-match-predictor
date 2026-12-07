"""Model wrappers."""
import math

import numpy as np

from src.models import PoissonGoals


class _FixedLambdas(PoissonGoals):
    def lambdas(self, X):
        return np.array([1.3]), np.array([0.9])


def test_poisson_outcome_probabilities_match_direct_calculation():
    P = _FixedLambdas().predict_proba(None)
    assert P.shape == (1, 3) and abs(P.sum() - 1) < 1e-12

    def pmf(k, lam):
        return math.exp(-lam) * lam ** k / math.factorial(k)

    grid = [[pmf(i, 1.3) * pmf(j, 0.9) for j in range(11)] for i in range(11)]
    total = sum(map(sum, grid))
    home = sum(grid[i][j] for i in range(11) for j in range(11) if i > j) / total
    draw = sum(grid[i][i] for i in range(11)) / total
    np.testing.assert_allclose(P[0], [home, draw, 1 - home - draw], atol=1e-9)
