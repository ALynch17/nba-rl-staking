import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

# Columns every processed games CSV must have
FIELDS = ['game_id', 'season', 'home_team', 'away_team', 'decision_time',
          'start_time', 'settlement_time', 'home_odds', 'away_odds',
          'home_win', 'bookmaker']

# Defining function to parse ISO time string into a UTC datetime
def timestamp(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('Timestamps must include a timezone')
    return dt.astimezone(timezone.utc)

@dataclass(frozen=True)
class Game:
    game_id: str
    season: str
    home_team: str
    away_team: str
    decision_time: datetime
    start_time: datetime
    settlement_time: datetime
    home_odds: float
    away_odds: float
    home_win: bool
    bookmaker: str

    @property
    # Defining function for market's implied home win probability with the bookmaker's margin removed
    def market_home_probability(self):
        h, a = 1 / self.home_odds, 1 / self.away_odds
        return h / (h + a)

    @property
    # Defining function to return bookmaker margin
    def overround(self):
        return 1 / self.home_odds + 1 / self.away_odds - 1


# Defining function to read a games CSV, check every row, and return games sorted by decision time
def load_games(path):
    games, seen = [], set()
    with open(path, newline='') as f:
        reader = csv.DictReader(f)

        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing columns: {sorted(missing)}')

        for row in reader:
            # row level checks
            if row['game_id'] in seen:
                raise ValueError(f"Duplicate game_id: {row['game_id']}")
            seen.add(row['game_id'])
            if row['home_win'] not in {'0', '1'}:
                raise ValueError('home_win must be 0 or 1; exclude ties/void games')
            if not all(str(row[k]).strip() for k in FIELDS):
                raise ValueError('Empty fields are not allowed')

            # Converting strings to proper types
            game = Game(**{**{k: row[k] for k in FIELDS},
                           **{k: timestamp(row[k]) for k in ['decision_time', 'start_time', 'settlement_time']},
                           'home_odds': float(row['home_odds']), 'away_odds': float(row['away_odds']),
                           'home_win': row['home_win'] == '1'})

            # Logical checks
            if not game.decision_time < game.start_time < game.settlement_time:
                raise ValueError('Require decision_time < start_time < settlement_time')
            if not all(math.isfinite(o) and o > 1 for o in (game.home_odds, game.away_odds)):
                raise ValueError('Decimal odds must be finite and > 1')
            games.append(game)

    if not games:
        raise ValueError('Dataset is empty')
    return sorted(games, key=lambda g: (g.decision_time, g.game_id))


# Defining function to group games into {season: [games in decision order]}
def by_season(games):
    out = defaultdict(list)
    for g in sorted(games, key=lambda g: (g.decision_time, g.game_id)):
        out[g.season].append(g)
    return dict(out)
