"""The Monte Carlo simulator must obey the tournament format."""
import numpy as np
import pandas as pd

from src import config, tournament


def test_tournament_obeys_format():
    T = config.N_TEAMS
    teams = [f"T{i}" for i in range(T)]
    table = pd.DataFrame(0.0, index=teams, columns=["played", "points", "gd", "gf"])
    # identical teams: every outcome should be equally likely for every team
    LH, LA = np.full((T, T), 1.4), np.full((T, T), 1.1)
    # remaining matches: each team hosts the next four teams
    hi = np.array([i for i in range(T) for _ in range(4)])
    ai = np.array([(i + k) % T for i in range(T) for k in range(1, 5)])
    n = 20000
    sim = tournament.simulate(teams, table, hi, ai, LH, LA, LH, LA, n_sims=n, seed=3)
    assert abs(sim["top8_%"].sum() - 800) < 1e-6
    assert abs(sim["playoff_%"].sum() - 1600) < 1e-6
    assert abs(sim["r16_%"].sum() - 1600) < 1e-6
    assert abs(sim["qf_%"].sum() - 800) < 1e-6
    assert abs(sim["sf_%"].sum() - 400) < 1e-6
    assert abs(sim["final_%"].sum() - 200) < 1e-6
    assert abs(sim["winner_%"].sum() - 100) < 1e-6
    # identical teams -> each wins about 1/36 of the time
    assert sim["winner_%"].between(100 / T - 1.2, 100 / T + 1.2).all()
    # reaching the next round never gets easier
    assert (sim["qf_%"] <= sim["r16_%"] + 1e-9).all() and (sim["winner_%"] <= sim["final_%"] + 1e-9).all()


def test_stronger_team_wins_more_often():
    T = config.N_TEAMS
    teams = [f"T{i}" for i in range(T)]
    table = pd.DataFrame(0.0, index=teams, columns=["played", "points", "gd", "gf"])
    LH, LA = np.full((T, T), 1.4), np.full((T, T), 1.1)
    # LH[i, j] / LA[i, j] = goals by the home / away side when team i hosts team j
    LH[0, :], LA[0, :] = 2.6, 0.5          # team 0 at home: scores a lot, concedes little
    LA[:, 0], LH[:, 0] = 2.2, 0.6          # team 0 away: same
    hi = np.array([i for i in range(T) for _ in range(4)])
    ai = np.array([(i + k) % T for i in range(T) for k in range(1, 5)])
    sim = tournament.simulate(teams, table, hi, ai, LH, LA, LH, LA, n_sims=10000, seed=5)
    assert sim.index[0] == "T0" and sim.loc["T0", "winner_%"] > 15


def test_projected_bracket_shape():
    T = config.N_TEAMS
    teams = [f"T{i}" for i in range(T)]
    LH, LA = np.full((T, T), 1.4), np.full((T, T), 1.1)
    bracket, champ = tournament.projected_bracket(teams, list(range(T)), LH, LA, n=2000)
    assert bracket.groupby("round").size().to_dict() == {
        "Playoff": 8, "Round of 16": 8, "Quarter-final": 4, "Semi-final": 2, "Final": 1}
    assert champ in teams
