from collections import defaultdict, deque
import csv
from datetime import datetime, timedelta, time
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

from .data import load_games, timestamp

# Per-team features
CONTEXT_COLUMNS = ['elo', 'season_games', 'season_win_pct', 'season_avg_margin', 
                   'last5_avg_margin', 'last10_avg_margin', 'rest_days', 'back_to_back']
CONTEXT_FEATURE_NAMES = [f'{side}_{column}' for side in ('home', 'away') for column in CONTEXT_COLUMNS]

# Defining function to build context
def build_context(data_path, logs_path, output_path):
    games = load_games(data_path)
    with open(logs_path, newline='') as f:
        logs = list(csv.DictReader(f))
    eastern = ZoneInfo('America/New_York')

    # Turning each team-game log into an "event" dated when it becomes known
    events = defaultdict(list)
    seen = set()
    for row in logs:
        if row['season_type'] != 'Regular Season':
            continue
        key = (row['game_id'], row['team_abbr'])
        if key in seen:
            raise ValueError(f'Duplicate team-game record: {key}')
        seen.add(key)
        date = datetime.strptime(row['game_date'], '%Y-%m-%d').date()
        available = datetime.combine(date + timedelta(days=1), time(12), tzinfo=eastern)
        row['_date'] = date
        row['_season'] = int(row['season_start'])
        row['_points'] = float(row['points'])
        row['_against'] = float(row['opponent_points'])
        row['_won'] = float(row['won'])
        if row['_won'] != float(row['_points'] > row['_against']):
            raise ValueError(f'Result disagrees with score: {key}')
        events[(available, row['game_id'])].append(row)
    ordered = sorted(events)

    # Running state, updated as results become known
    ratings, rating_seasons = {}, {}
    history = defaultdict(lambda: deque(maxlen=10)) # last 10 margins per (team, season)
    totals = defaultdict(lambda: [0, 0., 0.]) # [games, wins, total margin] per (team, season)
    last_played = {}
    pos = 0

    # Defining function for current elo
    def rating(team, season):
        prior = rating_seasons.get(team)
        if prior is not None and season < prior:
            raise ValueError('Nonchronological team seasons')
        if prior is not None and season > prior:
            ratings[team] = 1500 + (ratings.get(team, 1500) - 1500) * .75 ** (season - prior)
        rating_seasons[team] = season
        return ratings.setdefault(team, 1500.)

    # Defining function to fold one finished game into the running state
    def apply(event_rows):
        if len(event_rows) != 2 or {r['is_home'] for r in event_rows} != {'0', '1'}:
            raise ValueError('Each result requires one home and one away team record')
        home = next(r for r in event_rows if r['is_home'] == '1')
        away = next(r for r in event_rows if r['is_home'] == '0')
        if (home['opponent_abbr'] != away['team_abbr'] or away['opponent_abbr'] != home['team_abbr']
            or home['_points'] != away['_against'] or away['_points'] != home['_against']):
            raise ValueError('Paired team records disagree')

        # Elo update
        year = home['_season']
        hr, ar = rating(home['team_abbr'], year), rating(away['team_abbr'], year)
        probability = 1 / (1 + 10 ** (-(hr - ar + 65) / 400))
        change = 20 * (home['_won'] - probability)
        ratings[home['team_abbr']] += change
        ratings[away['team_abbr']] -= change
        # Form and rest updates
        for row in event_rows:
            team = row['team_abbr']
            key = (team, row['_season'])
            margin = row['_points'] - row['_against']
            history[key].append(margin)
            totals[key][0] += 1
            totals[key][1] += row['_won']
            totals[key][2] += margin
            last_played[team] = row['_date'] 

    # Applying everything known by its decision time for each bettable game
    output = []
    for game in games:
        while pos < len(ordered) and ordered[pos][0] <= game.decision_time:
            apply(events[ordered[pos]])
            pos += 1
        year = int(game.season[:4])
        today = game.start_time.astimezone(eastern).date()
        record = dict(game_id=game.game_id, season=game.season, decision_time=game.decision_time.isoformat(),
                        home_team=game.home_team, away_team=game.away_team)
        for side, team in [('home', game.home_team), ('away', game.away_team)]:
            key = (team, year)
            count, wins, margin = totals[key]
            recent = list(history[key])
            rest = max(0, (today - last_played[team]).days - 1) if team in last_played else 14
            values = [rating(team, year),
                        count,
                        wins / count if count else .5,
                        margin / count if count else 0., 
                        sum(recent[-5:]) / len(recent[-5:]) if recent else 0.,
                        sum(recent) / len(recent) if recent else 0.,
                        min(rest, 14),
                        int(rest == 0 and team in last_played)]
            record.update({f'{side}_{name}': value for name, value in zip(CONTEXT_COLUMNS, values)})
        record['elo_home_probability'] = 1 / (1 + 10 ** (-(record['home_elo'] - record['away_elo'] + 65) / 400))
        output.append(record)

    # Writing the CSV plus an aduit file thta ties it to the exact games file
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    report = dict(rows=len(output), columns=list(output[0]),
                    pregame_only=True, history_source='regular-season team logs, including earlier seasons',
                    current_season_statistics_reset=True, elo_offseason_retention=.75,
                    rest_days_capped_at=14, no_history_defaults={'win_pct': .5, 'margin': 0, 'elo': 1500, 'rest_days': 14},
                    availability_assumption='next day noon America/New_York; logs lack observed publication times',
                    feature_schema="pregame-context-v1",
                    data_sha256=hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
                    logs_sha256=hashlib.sha256(Path(logs_path).read_bytes()).hexdigest())
    path.with_suffix('.audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


# Defining function to load context
def load_context(path, games, data_path=None):
    required = ({'game_id', 'season', 'home_team', 'away_team', 'decision_time', 'elo_home_probability'}
                | set(CONTEXT_FEATURE_NAMES))
    result = {}
    expected = {g.game_id: g for g in games}
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing context columns: {sorted(missing)}')

        for row in reader:
            gid = row['game_id']
            if gid not in expected:
                continue
            if gid in result:
                raise ValueError(f'Duplicate context game_id: {gid}')

            # identity check: same season, teams and decision time as the game
            game = expected[gid]
            if (row['season'] != game.season or row['home_team'] != game.home_team
                or row['away_team'] != game.away_team or timestamp(row['decision_time']) != game.decision_time):
                raise ValueError(f'Context identity or decision time mismatch: {gid}')

            # Value checks: every feature finite and in a sensible range
            values = {name: float(row[name]) for name in CONTEXT_FEATURE_NAMES}
            if not all(math.isfinite(x) for x in values.values()):
                raise ValueError(f'Nonfinite context: {gid}')
            for side in ('home', 'away'):
                for name in CONTEXT_COLUMNS:
                    value = values[f'{side}_{name}']
                    if name == 'elo':
                        valid = 0 < value < 4000
                    elif name == 'season_games':
                        valid = 0 <= value <= 82 and value.is_integer()
                    elif name == 'season_win_pct':
                        valid = 0 <= value <= 1
                    elif name == 'rest_days':
                        valid = 0 <= value <= 14 and value.is_integer()
                    elif name == 'back_to_back':
                        valid = value in (0, 1)
                    else:
                        valid = abs(value) <= 200
                    if not valid:
                        raise ValueError(f'Invalid context value {gid}: {side}_{name}')

            # The stored elo probability must match the stored ratings
            probability = float(row['elo_home_probability'])
            derived = 1 / (1 + 10 ** (-(values['home_elo'] - values['away_elo'] + 65) / 400))
            if not math.isfinite(probability) or abs(probability - derived) > 1e-7:
                raise ValueError(f'Context Elo probability mismatch: {gid}')
            result[gid] = {**values, 'elo_home_probability': probability}

        # every requested game must have context
        if set(result) != set(expected):
            raise ValueError(f'Missing context for {len(set(expected) - set(result))} games')

        # the context must have been built from this exact games file
        audit_path = Path(path).with_suffix('.audit.json')
        if data_path is not None and audit_path.exists():
            audit = json.loads(audit_path.read_text())
            if audit.get('data_sha256') != hashlib.sha256(Path(data_path).read_bytes()).hexdigest():
                raise ValueError('Context audit checksum does not match betting dataset; rebuild context')
        return result

# Defining function to scale for the agent's observation
def context_vector(row):
    values = []
    for side in ('home', 'away'):
        for name in CONTEXT_COLUMNS:
            value = row[f'{side}_{name}']
            if name == 'elo':
                value = (value - 1500) / 400
            elif name == 'season_games':
                value /= 82
            elif name == 'season_win_pct':
                value = 2 * (value - .5)
            elif name.endswith('margin'):
                value /= 20
            elif name == 'rest_days':
                value /= 14
            values.append(value)
    return values
