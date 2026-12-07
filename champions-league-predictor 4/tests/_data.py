"""Shared synthetic data for the tests (built once per run)."""
from src.synthetic import make_synthetic

MATCHES, FIXTURES, EXT_NOW = make_synthetic(seed=1, n_seasons=4)
