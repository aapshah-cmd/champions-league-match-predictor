"""Cleaning of the OpenLigaDB / ClubElo data."""
import pandas as pd

from src import config


def _fake_rows(n, uefa=True):
    real = ["Real Madrid", "FC Barcelona", "FC Bayern München", "Manchester City", "Juventus Turin",
            "Chelsea", "Liverpool", "Arsenal", "Paris Saint-Germain", "AC Mailand", "Dortmund",
            "Benfica", "Porto", "Ajax"]
    fake = [f"Hobby Team {i}" for i in range(14)]
    pool = real if uefa else fake
    return pd.DataFrame({"HomeTeam": [pool[i % 14] for i in range(n)],
                         "AwayTeam": [pool[(i + 3) % 14] for i in range(n)]})


def test_choose_competitions_on_real_opendata_listing():
    """The exact (season, shortcut, matches) list OpenLigaDB returned, incl. junk and duplicates."""
    from src.data_loader import choose_competitions
    listing = [
        (2008, "cl", 93, 1), (2009, "CL", 32, 1), (2010, "cl1011", 125, 1), (2010, "hcl1011", 148, 0),
        (2012, "hcl", 148, 0), (2012, "cl", 125, 1), (2014, "hcl", 148, 0), (2015, "hcl", 200, 0),
        (2015, "cl", 125, 1), (2015, "cl15", 43, 0), (2016, "cl1617", 96, 1), (2016, "mbchamp", 81, 0),
        (2016, "ucl2016", 125, 1), (2016, "hcl", 172, 0), (2017, "cl1718", 125, 1),
        (2017, "ucl2017", 125, 1), (2018, "cl1819", 68, 1), (2018, "cl2018", 125, 1),
        (2022, "uefacl22", 95, 1), (2023, "champion1", 125, 1), (2023, "cl1", 3, 1),
        (2024, "ucl2024", 187, 1), (2024, "ucl24", 189, 1), (2024, "cl24de", 52, 0),
        (2025, "ucl2025", 76, 1), (2025, "ucl", 189, 1),
        (config.CURRENT_SEASON, "ucl2026", 32, 1), (config.CURRENT_SEASON, "ucl", 144, 1),
    ]
    cands = [{"shortcut": sc, "season": se, "rows": _fake_rows(n, bool(u))}
             for se, sc, n, u in listing]
    chosen, report = choose_competitions(cands)
    picked = {c["season"]: c["shortcut"] for c in chosen}
    assert picked == {2010: "cl1011", 2012: "cl", 2015: "cl", 2016: "ucl2016", 2017: "cl1718",
                      2018: "cl2018", 2023: "champion1", 2024: "ucl24", 2025: "ucl",
                      config.CURRENT_SEASON: "ucl"}
    assert len(picked) == len(chosen)                      # exactly one per season


def test_stage_from_group_maps_german_and_english_round_names():
    from src.data_loader import stage_from_group
    expected = {
        "3. Spieltag": "league", "Gruppenphase": "league", "Qualifikation": "qualifying",
        "Playoffs": "playoff", "Zwischenrunde": "playoff", "Achtelfinale": "r16",
        "Round of 16": "r16", "Viertelfinale": "qf", "Quarter-finals": "qf",
        "Halbfinale": "sf", "Semi-finals": "sf", "Finale": "final", "Final": "final",
        "": "league", None: "league",
    }
    for name, stage in expected.items():
        assert stage_from_group(name) == stage, name


def test_finalize_cl_numbers_the_two_legs():
    from src.data_loader import finalize_cl
    raw = pd.DataFrame({
        "Date": pd.to_datetime(["2025-03-05", "2025-03-12", "2025-04-15"]),
        "season": 2024, "stage": ["r16", "r16", "final"],
        "HomeTeam": ["Alpha", "Beta", "Alpha"], "AwayTeam": ["Beta", "Alpha", "Beta"],
        "FTHG": [1, 2, 0], "FTAG": [0, 2, 1],
    })
    out = finalize_cl(raw)
    assert out["leg"].tolist() == [1, 2, 0]
    assert out["neutral"].tolist() == [0, 0, 1]
    assert out["FTR"].tolist() == ["H", "D", "A"]


def test_canonicalize_merges_spelling_variants():
    from src import team_names
    df = pd.DataFrame({"HomeTeam": ["FC Bayern München", "Bayern Munchen"],
                       "AwayTeam": ["Bayern München", "Real Madrid"]})
    out = team_names.canonicalize(df)
    assert out["HomeTeam"].nunique() == 1 and out.loc[0, "HomeTeam"] == out.loc[0, "AwayTeam"]
    assert team_names.norm("FC Bayern München") == "bayern munchen"


def test_clubelo_cache_reuse_and_refresh():
    import os
    import tempfile
    import time
    from pathlib import Path
    from unittest import mock

    from src import clubelo

    class FakeResponse:
        def __init__(self, text):
            self.text = text

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.text.encode("utf-8")

    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(clubelo.time, "sleep"):
        cache = Path(tmp) / "history_x.csv"
        with mock.patch.object(clubelo, "urlopen", return_value=FakeResponse("fresh")) as dl:
            assert clubelo._fetch("http://x", cache, max_age_days=1) == "fresh"   # downloads
            assert clubelo._fetch("http://x", cache, max_age_days=1) == "fresh"   # reuses cache
            assert dl.call_count == 1
            old = time.time() - 3 * 86400
            os.utime(cache, (old, old))
            clubelo._fetch("http://x", cache, max_age_days=1)                     # stale: refetch
            assert dl.call_count == 2
            os.utime(cache, (old, old))
            clubelo._fetch("http://x", cache)                                     # no limit: reuse
            assert dl.call_count == 2
        with mock.patch.object(clubelo, "urlopen", side_effect=OSError("offline")):
            os.utime(cache, (old, old))
            assert clubelo._fetch("http://x", cache, max_age_days=1) == "fresh"   # offline fallback
