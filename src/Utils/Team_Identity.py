"""Resolve matchup names to the NBA TEAM_ID carried by a stats snapshot."""

from numbers import Integral, Real

TEAM_IDS = {
    "Atlanta Hawks": 1610612737,
    "Boston Celtics": 1610612738,
    "Brooklyn Nets": 1610612751,
    "Charlotte Hornets": 1610612766,
    "Chicago Bulls": 1610612741,
    "Cleveland Cavaliers": 1610612739,
    "Dallas Mavericks": 1610612742,
    "Denver Nuggets": 1610612743,
    "Detroit Pistons": 1610612765,
    "Golden State Warriors": 1610612744,
    "Houston Rockets": 1610612745,
    "Indiana Pacers": 1610612754,
    "LA Clippers": 1610612746,
    "Los Angeles Clippers": 1610612746,
    "Los Angeles Lakers": 1610612747,
    "Memphis Grizzlies": 1610612763,
    "Miami Heat": 1610612748,
    "Milwaukee Bucks": 1610612749,
    "Minnesota Timberwolves": 1610612750,
    "New Orleans Pelicans": 1610612740,
    "New York Knicks": 1610612752,
    "Oklahoma City Thunder": 1610612760,
    "Orlando Magic": 1610612753,
    "Philadelphia 76ers": 1610612755,
    "Phoenix Suns": 1610612756,
    "Portland Trail Blazers": 1610612757,
    "Sacramento Kings": 1610612758,
    "San Antonio Spurs": 1610612759,
    "Toronto Raptors": 1610612761,
    "Utah Jazz": 1610612762,
    "Washington Wizards": 1610612764,
}

# Inclusive season start years. Legacy odds use Bobcats through 2021-22.
SEASON_ALIASES = {
    "Charlotte Bobcats": (2004, 2021, TEAM_IDS["Charlotte Hornets"]),
    "New Jersey Nets": (1977, 2011, TEAM_IDS["Brooklyn Nets"]),
    "New Orleans Hornets": (2002, 2012, TEAM_IDS["New Orleans Pelicans"]),
    "New Orleans/Oklahoma City Hornets": (2005, 2006, TEAM_IDS["New Orleans Pelicans"]),
    "Seattle SuperSonics": (1967, 2007, TEAM_IDS["Oklahoma City Thunder"]),
}


def team_id(name, season=None):
    if name in TEAM_IDS:
        return TEAM_IDS[name]
    alias = SEASON_ALIASES.get(name)
    if alias is not None and season is not None:
        try:
            year = int(season.split("-", 1)[0])
        except ValueError:
            return None
        first, last, identity = alias
        if first <= year <= last:
            return identity
    return None


def _snapshot_id(value):
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) == 10:
        return int(value)
    if isinstance(value, Integral) or (isinstance(value, Real) and value % 1 == 0):
        return int(value)
    return None


class TeamSnapshot:
    """Look up unique IDs without relying on row labels, order, or display names."""

    def __init__(self, frame):
        self._frame = frame
        self._positions = {}
        if not {"TEAM_ID", "TEAM_NAME"}.issubset(frame.columns):
            return
        for position, value in enumerate(frame["TEAM_ID"]):
            identity = _snapshot_id(value)
            if identity is not None:
                # Any repeated ID is ambiguous, including two otherwise identical rows.
                self._positions[identity] = None if identity in self._positions else position

    def matchup(self, home, away, season=None):
        home_id = team_id(home, season)
        away_id = team_id(away, season)
        if home_id == away_id:
            return None
        home_position = self._positions.get(home_id)
        away_position = self._positions.get(away_id)
        if home_position is None or away_position is None:
            return None
        return self._frame.iloc[home_position], self._frame.iloc[away_position]
