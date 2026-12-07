"""Probabilistic metrics."""
import numpy as np

from src import evaluate


def test_metrics_basic():
    y = np.array([0, 1, 2])
    assert evaluate.rps(y, np.eye(3)) == 0 and evaluate.brier(y, np.eye(3)) == 0
    assert abs(evaluate.log_loss(y, np.full((3, 3), 1 / 3)) - np.log(3)) < 1e-9
