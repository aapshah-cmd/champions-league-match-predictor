"""Team-name cleaning shared by the match data and the ClubElo ratings."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

import pandas as pd

STOP = {"fc", "afc", "cf", "sc", "ac", "as", "ss", "ssc", "us", "fk", "sk", "bk", "sv",
        "sl", "cd", "ud", "rcd", "gnk", "nk", "1", "04", "1899", "1909", "bsc", "ogc",
        "rc", "ca", "kv", "cp", "de", "the"}

# normalised team name -> ClubElo spelling (extend freely, or use data/team_aliases.csv)
DEFAULT_ALIASES = {
    "manchester city": "Man City", "manchester united": "Man United",
    "paris saint germain": "Paris SG", "paris sg": "Paris SG", "psg": "Paris SG",
    "bayern munchen": "Bayern", "bayern munich": "Bayern", "bayern": "Bayern",
    "borussia dortmund": "Dortmund", "bayer leverkusen": "Leverkusen",
    "bayer 04 leverkusen": "Leverkusen", "eintracht frankfurt": "Frankfurt",
    "atletico madrid": "Atletico", "atletico de madrid": "Atletico",
    "tottenham hotspur": "Tottenham", "newcastle united": "Newcastle",
    "sporting lissabon": "Sporting", "sporting": "Sporting", "benfica lissabon": "Benfica",
    "inter mailand": "Inter", "inter milan": "Inter", "mailand": "Milan",
    "milan": "Milan", "neapel": "Napoli", "rom": "Roma", "juventus turin": "Juventus",
    "marseille": "Marseille", "olympique marseille": "Marseille",
    "olympique lyon": "Lyon", "lyon": "Lyon", "nizza": "Nice",
    "club brugge": "Brugge", "fc brugge": "Brugge", "brugge": "Brugge",
    "slavia prag": "Slavia Praha", "sparta prag": "Sparta Praha",
    "schachtar donezk": "Shakhtar", "shakhtar donetsk": "Shakhtar",
    "roter stern belgrad": "Crvena Zvezda", "red star belgrade": "Crvena Zvezda",
    "dynamo kiew": "Dynamo Kyiv", "kopenhagen": "Kobenhavn", "copenhagen": "Kobenhavn",
    "salzburg": "Salzburg", "red bull salzburg": "Salzburg", "rb salzburg": "Salzburg",
    "olympiakos piraus": "Olympiakos", "olympiacos": "Olympiakos",
    "paok saloniki": "PAOK", "young boys bern": "Young Boys", "celtic glasgow": "Celtic",
    "glasgow rangers": "Rangers", "galatasaray istanbul": "Galatasaray",
    "fenerbahce istanbul": "Fenerbahce", "besiktas istanbul": "Besiktas",
    "bodo glimt": "Bodo/Glimt", "real betis": "Betis", "betis sevilla": "Betis",
    "slovan bratislava": "Slovan Bratislava", "rb leipzig": "RB Leipzig",
    "leipzig": "RB Leipzig", "stuttgart": "Stuttgart", "vfb stuttgart": "Stuttgart",
}


# Letters that have no accent-decomposition and would otherwise be dropped ("Bodø" -> "bod")
_TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss",
                           "ł": "l", "Ł": "L", "đ": "d", "Đ": "D"})


def norm(name: str) -> str:
    """lower-case, accent-free, punctuation-free, without 'FC'/'AC'-style tokens."""
    s = unicodedata.normalize("NFKD", str(name).translate(_TRANSLIT))
    s = s.encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(t for t in s.split() if t not in STOP)


def canonicalize(df: pd.DataFrame, cols=("HomeTeam", "AwayTeam")) -> pd.DataFrame:
    """Give every club ONE display name even if the source spells it differently by season."""
    df = df.copy()
    counts: dict[str, Counter] = {}
    for col in cols:
        for raw in df[col]:
            counts.setdefault(norm(raw), Counter())[raw] += 1
    display = {k: c.most_common(1)[0][0] for k, c in counts.items()}
    for col in cols:
        df[col] = df[col].map(lambda r: display[norm(r)])
    return df


# Official spelling shown in outputs. Follows UEFA.com's club names (checked against its 2025/26
# and 2026/27 league-phase lists), with UEFA's short forms spelled out ("Man City" ->
# "Manchester City"). Each entry lists other spellings the data may use, mostly German.
# Add a line here if `python -m src.predict` reports a club without an official name.
OFFICIAL_NAMES: dict[str, list[str]] = {
    # England
    "Arsenal": ["FC Arsenal"],
    "Aston Villa": [],
    "Chelsea": ["FC Chelsea"],
    "Liverpool": ["FC Liverpool"],
    "Manchester City": ["Man City"],
    "Manchester United": ["Man United", "Man Utd"],
    "Newcastle United": ["Newcastle"],
    "Tottenham Hotspur": ["Tottenham"],
    # France
    "Paris Saint-Germain": ["Paris SG", "PSG", "Paris Saint Germain", "Paris St. Germain"],
    "Lens": ["RC Lens"],
    "Lille": ["OSC Lille", "LOSC Lille"],
    "Monaco": ["AS Monaco"],
    "Marseille": ["Olympique Marseille", "Olympique de Marseille"],
    "Lyon": ["Olympique Lyon", "Olympique Lyonnais"],
    "Nice": ["OGC Nizza", "OGC Nice", "Nizza"],
    "Brest": ["Stade Brestois"],
    # Germany
    "Bayern München": ["FC Bayern München", "Bayern Munich", "Bayern"],
    "Borussia Dortmund": ["Dortmund", "BVB"],
    "RB Leipzig": ["Leipzig"],
    "VfB Stuttgart": ["Stuttgart"],
    "Bayer Leverkusen": ["Bayer 04 Leverkusen", "Leverkusen"],
    "Eintracht Frankfurt": ["Frankfurt"],
    "Schalke 04": ["FC Schalke 04", "Schalke"],
    "VfL Wolfsburg": ["Wolfsburg"],
    "Borussia Mönchengladbach": ["Gladbach", "Mönchengladbach"],
    "Werder Bremen": ["SV Werder Bremen"],
    # Greece
    "AEK Athens": ["AEK Athen"],
    "Olympiacos": ["Olympiakos Piräus", "Olympiakos"],
    "Panathinaikos": ["Panathinaikos Athen"],
    "PAOK": ["PAOK Saloniki", "PAOK Thessaloniki"],
    # Italy
    "Como": ["Como 1907"],
    "Inter": ["Inter Mailand", "Inter Milan", "Internazionale"],
    "Napoli": ["SSC Neapel", "SSC Napoli", "Neapel"],
    "Roma": ["AS Rom", "AS Roma", "Rom"],
    "Milan": ["AC Mailand", "AC Milan", "Mailand"],
    "Juventus": ["Juventus Turin", "Juve"],
    "Atalanta": ["Atalanta Bergamo"],
    "Lazio": ["Lazio Rom", "SS Lazio"],
    "Bologna": ["FC Bologna"],
    # Netherlands
    "Feyenoord": ["Feyenoord Rotterdam"],
    "PSV": ["PSV Eindhoven"],
    "Ajax": ["Ajax Amsterdam"],
    # Norway
    "Bodø/Glimt": ["Bodo/Glimt", "Bodö/Glimt", "FK Bodø/Glimt"],
    "Viking": ["Viking FK", "Viking Stavanger"],
    "Molde": ["Molde FK"],
    # Portugal
    "Porto": ["FC Porto"],
    "Sporting CP": ["Sporting Lissabon", "Sporting", "Sporting Clube de Portugal"],
    "Benfica": ["Benfica Lissabon", "SL Benfica"],
    "Braga": ["SC Braga", "Sporting Braga"],
    # Slovakia
    "Slovan Bratislava": ["Slovan Preßburg", "ŠK Slovan Bratislava"],
    # Spain
    "Atlético de Madrid": ["Atletico Madrid", "Atlético Madrid"],
    "Barcelona": ["FC Barcelona"],
    "Real Betis": ["Real Betis Sevilla", "Betis Sevilla", "Real Betis Balompié", "Betis"],
    "Real Madrid": [],
    "Villarreal": ["FC Villarreal", "Villarreal CF"],
    "Sevilla": ["FC Sevilla"],
    "Valencia": ["FC Valencia"],
    "Athletic Club": ["Athletic Bilbao"],
    "Girona": ["FC Girona"],
    "Real Sociedad": ["Real Sociedad San Sebastián"],
    # Türkiye
    "Fenerbahçe": ["Fenerbahce Istanbul", "Fenerbahçe Istanbul", "Fenerbahce"],
    "Galatasaray": ["Galatasaray Istanbul"],
    "Beşiktaş": ["Besiktas Istanbul", "Besiktas", "Beşiktaş Istanbul"],
    # Ukraine
    "Shakhtar Donetsk": ["Schachtar Donezk", "Shakhtar"],
    "Dynamo Kyiv": ["Dynamo Kiew", "Dinamo Kiew"],
    # Other associations
    "LASK": ["LASK Linz"],
    "Red Bull Salzburg": ["Salzburg", "RB Salzburg", "FC Salzburg"],
    "Sturm Graz": ["SK Sturm Graz"],
    "Sabah": ["Sabah FC"],
    "Qarabağ": ["Qarabag", "Karabach Agdam", "Qarabağ Agdam"],
    "Club Brugge": ["Club Brügge", "FC Brügge", "FC Brugge"],
    "Union Saint-Gilloise": ["Union St. Gilles", "Royale Union Saint-Gilloise"],
    "Anderlecht": ["RSC Anderlecht"],
    "Genk": ["KRC Genk"],
    "Slavia Praha": ["Slavia Prag"],
    "Sparta Praha": ["Sparta Prag"],
    "Viktoria Plzeň": ["Viktoria Pilsen", "Viktoria Plzen"],
    "Copenhagen": ["FC Kopenhagen", "FC Copenhagen", "FC København", "Kobenhavn"],
    "Midtjylland": ["FC Midtjylland"],
    "Pafos": ["Paphos", "Pafos FC"],
    "Kairat Almaty": ["Kairat"],
    "Celtic": ["Celtic Glasgow"],
    "Rangers": ["Glasgow Rangers"],
    "Crvena zvezda": ["Roter Stern Belgrad", "Red Star Belgrade"],
    "Dinamo Zagreb": ["GNK Dinamo Zagreb", "Dynamo Zagreb"],
    "Young Boys": ["BSC Young Boys", "Young Boys Bern"],
    "Basel": ["FC Basel"],
    "Malmö": ["Malmö FF", "Malmo"],
}

DISPLAY: dict[str, str] = {}
for _official, _variants in OFFICIAL_NAMES.items():
    for _variant in (_official, *_variants):
        DISPLAY[norm(_variant)] = _official


def display_name(name: str) -> str:
    """Official spelling of a club for output; unknown clubs are returned unchanged."""
    return DISPLAY.get(norm(name), name)


def without_official_name(names) -> list[str]:
    """Clubs in `names` that have no entry in OFFICIAL_NAMES."""
    return sorted(n for n in names if norm(n) not in DISPLAY)
