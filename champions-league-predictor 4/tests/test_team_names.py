"""Official club spellings shown in the outputs."""
from src import team_names

# The 36 league-phase clubs of 2026/27 as listed on UEFA.com, with short forms spelled out.
LEAGUE_PHASE_2026_27 = [
    "LASK", "Sabah", "Club Brugge", "Slavia Praha", "Arsenal", "Aston Villa", "Liverpool",
    "Manchester City", "Manchester United", "Lens", "Lille", "Paris Saint-Germain",
    "Bayern München", "Borussia Dortmund", "RB Leipzig", "VfB Stuttgart", "AEK Athens", "Como",
    "Inter", "Napoli", "Roma", "Feyenoord", "PSV", "Bodø/Glimt", "Viking", "Porto", "Sporting CP",
    "Slovan Bratislava", "Atlético de Madrid", "Barcelona", "Real Betis", "Real Madrid",
    "Villarreal", "Fenerbahçe", "Galatasaray", "Shakhtar Donetsk",
]


def test_every_2026_27_club_has_an_official_name():
    assert len(LEAGUE_PHASE_2026_27) == 36
    for name in LEAGUE_PHASE_2026_27:
        assert team_names.display_name(name) == name, name


def test_german_and_english_spellings_map_to_one_official_name():
    expected = {
        "Inter Mailand": "Inter", "FC Kopenhagen": "Copenhagen", "Schachtar Donezk": "Shakhtar Donetsk",
        "Roter Stern Belgrad": "Crvena zvezda", "Bodö/Glimt": "Bodø/Glimt", "Bodo/Glimt": "Bodø/Glimt",
        "Atletico Madrid": "Atlético de Madrid", "Sporting Lissabon": "Sporting CP",
        "Olympiakos Piräus": "Olympiacos", "Slavia Prag": "Slavia Praha", "Dynamo Kiew": "Dynamo Kyiv",
        "Bayern Munich": "Bayern München", "Man City": "Manchester City", "PSG": "Paris Saint-Germain",
        "AS Rom": "Roma", "Real Betis Sevilla": "Real Betis", "Como 1907": "Como", "Fenerbahce Istanbul": "Fenerbahçe",
    }
    for raw, official in expected.items():
        assert team_names.display_name(raw) == official, raw


def test_no_two_clubs_share_a_spelling():
    for official, variants in team_names.OFFICIAL_NAMES.items():
        for v in (official, *variants):
            assert team_names.DISPLAY[team_names.norm(v)] == official, (official, v)


def test_unknown_clubs_are_left_alone_and_reported():
    assert team_names.display_name("Club06") == "Club06"
    assert team_names.without_official_name(["Arsenal", "Club06"]) == ["Club06"]


def test_letters_without_accent_decomposition_are_kept():
    assert team_names.norm("Bodø/Glimt") == "bodo glimt"
    assert team_names.norm("Malmö") == "malmo"
