# Downloading the raw odds/results and build the processed dataset
import csv, gzip, hashlib, io, json, math, os, tempfile, zipfile
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from . import config
from .context import build_context
from .data import FIELDS, load_games, timestamp

# Listing sources
ESPN_REPO = 'johnson-lee-v0/NBA-Games-Outcome'
ESPN_COMMIT = '4e6d2ab76302339d1d6880cce217713877eec3d8'
ESPN_FILES = {
    'data/processed/odds_moneyline.csv.gz': '78c710c6897dd137ffe947b2fc314e2697e34d885964ee9f9159e69d08929572',
    'data/processed/odds_event_crosswalk.csv.gz': '1dfce11243063afd7103399e6f0cbfcafa7ed5b47bf48011c3d5b37c0643e379',
    'data/processed/team_games.csv.gz': '9679c086899a89b3c3006cfa930a224c86cc6dbf84e22a839fe681c55b4204a7',
    'data/odds_source_manifest.json': 'e280be1db01aa055eafec644908c9c46e54e49419f3f1161985ea74abec97eeb',
    'docs/odds-sources.md': '46b0ba21683359291bc40616fbea1b291cf7f915a39081400dfcd167e1c20e95',
    'DATA_SOURCES.md': '85d553f9f63632a4eae65059dcbece1d8cec20c23938375ae963e87c19443fa6',
    'LICENSE': '308974c784ee992ea2049eeb8c83f5227b014942cd10c27573094b859956f1d8',
}

# Kaggle archive
KAGGLE_SLUG = 'cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024'
KAGGLE_PAGE = f'https://www.kaggle.com/datasets/{KAGGLE_SLUG}'
KAGGLE_URL = f'https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_SLUG}?datasetVersionNumber=4'
KAGGLE_ZIP = 'kaggle_nba_2007_2024.zip'
KAGGLE_CSV_NAME = 'nba_2008-2026.csv'
KAGGLE_CSV_SHA256 = '729eb2ead85c14affbb81ae9a4c611fee9790b8dd3d1d7824e1ddba14410a8c4'

# Provider Order for DraftKings, historical DraftKings, ESPN BET (first available wins)
PROVIDER_ORDER = ['100', '40', '58']
EXTRA = ['source_event_id', 'home_score', 'away_score', 'home_moneyline', 'away_moneyline', 
         'provider_id', 'snapshot', 'quote_timestamp_utc', 'timestamp_precision', 
         'benchmark_only', 'decision_time_assumption', 'settlement_time_assumption', 'source_url']
TEAM_ALIASES = {'gs': 'GSW', 'no': 'NOP', 'ny': 'NYK', 'sa': 'SAS', 'utah': 'UTA', 'wsh': 'WAS'}
EASTERN = ZoneInfo('America/New_York')

# Downloads
# Defining function to download once
def _download(url, path, expected=None):
    path = Path(path)
    if path.exists():
        payload = path.read_bytes()
    else:
        request = urllib.request.Request(url, headers={'User-Agent': 'nba-rl-staking-academic/0.1'})
        payload = urllib.request.urlopen(request, timeout=60).read()
        # Only cache the file if it is the exact pinned version
        if not expected or hashlib.sha256(payload).hexdigest() == expected:
            path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    if expected and digest != expected:
        raise ValueError(f'Checksum mismatch: {path.name}')
    return dict(file=str(path), url=url, sha256=digest, bytes=len(payload))

# Defining function to retrieve scoreboard every month (Oct-Jun) of 2023-24, 2024-25, and 2025-26 seasons
def scoreboard_months():
    months = []
    for start in (2023, 2024, 2025):
        months += [f'{start}{m:02}' for m in (10, 11, 12)]
        months += [f'{start + 1}{m:02}' for m in range(1, 7)]
    return months

# Defining function to fetch pinned odds/crosswalk/team-game files and monthly ESPN scoreboards for independent score checks
def fetch_espn_archive(raw_dir=config.ESPN_RAW_DIR):
    root = Path(raw_dir)
    root.mkdir(parents=True, exist_ok=True)

    # pinned archive files
    records = [_download(f'https://raw.githubusercontent.com/{ESPN_REPO}/{ESPN_COMMIT}/{name}',
                         root / Path(name).name, expected)
                for name, expected in ESPN_FILES.items()]

    # Defining function for ESPN scoreboards
    def scoreboard(month): 
        url = f'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={month}&limit=1000'
        return _download(url , root / f'espn_scoreboard_{month}.json')

    with ThreadPoolExecutor(max_workers=3) as pool:
        records += list(pool.map(scoreboard, scoreboard_months()))

    manifest = dict(repository=ESPN_REPO, commit=ESPN_COMMIT,
                    checked_at_utc=datetime.now(timezone.utc).isoformat(), files=records)
    (root / 'download_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest

# Defining function to check the zip contains the exact version-4 kaggle CSV
def _check_kaggle_zip(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        if z.getinfo(KAGGLE_CSV_NAME).file_size > 20_000_000:
            raise ValueError('Unexpected decompressed size')
        if hashlib.sha256(z.read(KAGGLE_CSV_NAME)).hexdigest() != KAGGLE_CSV_SHA256:
            raise ValueError('Unexpected Kaggle dataset version/content')

# Defining function to download the kaggle archive
def fetch_kaggle(raw_dir=config.KAGGLE_RAW_DIR):
    root = Path(raw_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / KAGGLE_ZIP

    if not path.exists():
        try:
            with urllib.request.urlopen(KAGGLE_URL, timeout=60) as response:
                payload = response.read(50_000_001)
        except Exception as exc:
            raise RuntimeError(
                f'Kaggle download failed ({exc}).\n'
                f'Download VERSION 4 manually from {KAGGLE_PAGE} (Download button), '
                f'rename the zip to {KAGGLE_ZIP}, put it in {root}, then rerun this cell.') from exc
        if len(payload) > 50_000_000:
            raise ValueError('Download exceeds inspection size limit')
        _check_kaggle_zip(payload)
        path.write_bytes(payload)

    _check_kaggle_zip(path.read_bytes())
    manifest = dict(dataset_page=KAGGLE_PAGE, download_url=KAGGLE_URL, dataset_version=4,
                    csv=KAGGLE_CSV_NAME, csv_sha256=KAGGLE_CSV_SHA256,
                    zip_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    checked_at_utc=datetime.now(timezone.utc).isoformat(),
                    note='Paired moneyline coverage ends partway through the 2022-23; bookmaker and quote time unspecified.')
    (root / 'download_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest

# Modern seasons (ESPN-era closing prices)
# Defining function to convert american moneyline to decimal odds
def american_to_decimal(value):
    value = float(value)
    if not math.isfinite(value) or abs(value) < 100:
        raise ValueError('American moneyline must be finite and <= -100 or >= 100')
    return 1 + (value / 100 if value > 0 else 100 / abs(value))

# Defining function to read a gzipped CSV into a list of row dicts
def read_gzip(path):
    with gzip.open(path, 'rt', newline='') as f:
        return list(csv.DictReader(f))

# Defining function to index completed ESPN games: start time, team ids, and final scores
def scoreboard_index(root):
    result = {}
    for path in sorted(Path(root).glob('espn_scoreboard_*.json')):
        for event in json.loads(path.read_text())['events']:
            comp = event['competitions'][0]
            sides = {t['homeAway']: t for t in comp['competitors']}
            if not comp['status']['type']['completed']:
                continue
            result[str(event['id'])] = dict(start=timestamp(comp['date']),
                                            home_id=str(sides['home']['id']), away_id=str(sides['away']['id']),
                                            home_score=int(sides['home']['score']), away_score=int(sides['away']['score']))
    return result

# Defining function to build modern-season closing prices, keeping only games verified by three sources
def build_archive(raw_dir=config.ESPN_RAW_DIR, out_dir=config.PROCESSED_DIR):
    root, output = Path(raw_dir), Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    quotes = read_gzip(root / 'odds_moneyline.csv.gz')
    crosswalk = read_gzip(root / 'odds_event_crosswalk.csv.gz')
    teams = read_gzip(root / 'team_games.csv.gz')
    checks = scoreboard_index(root)
    if not checks:
        raise ValueError('No ESPN scoreboards found: run fetch_espn_archive() first')
    home_rows = {r['game_id']: r for r in teams if r['is_home'] == '1'}
    if len(home_rows) * 2 != len(teams):
        raise ValueError('Team-game archive has duplicate or missing home perspectives')

    # keeping only plausible, source-verified regular-season closing quotes
    by_game = defaultdict(list)
    rejected_quotes, excluded_games, rows = [], [], []
    for q in quotes:
        if q['season_type'] != 'Regular Season' or q['snapshot'] != 'close':
            continue
        if q['provider_id'] not in PROVIDER_ORDER:
            continue
        try:
            h, a = american_to_decimal(q['home_moneyline']), american_to_decimal(q['away_moneyline'])
            margin = 1 / h + 1 / a - 1
            if not -.02 <= margin <= .20 or q['quote_quality'] != 'ok':
                raise ValueError('Implausible two-way overround or flagged source quality')
            if q['score_verified'] != 'True' or q['benchmark_eligible'] != 'True':
                raise ValueError('Source did not verify/accept quote')
        except ValueError as exc:
            rejected_quotes.append({'game_id': q['game_id'], 'reason': str(exc), 'provider_id': q['provider_id']})
            continue
        by_game[q['game_id']].append(q)

    # cross-checking every game against the scoreboard and team logs, then pick one quote
    for g in crosswalk:
        if g['season_type'] != 'Regular Season':
            continue
        gid = g['game_id']
        if g['join_status'] != 'verified' or g['score_verified'] != 'True':
            excluded_games.append({'game_id': gid, 'reason': 'Unverified source crosswalk'})
            continue
        direct = checks.get(g['source_event_id'])
        source = home_rows.get(gid)
        if direct is None:
            excluded_games.append({'game_id': gid, 'reason': 'Missing independent ESPN scoreboard'})
            continue
        if source is None:
            raise ValueError(f'Missing team-game record: {gid}')
        if not (g['home_espn_id'] == direct['home_id'] and g['away_espn_id'] == direct['away_id']
                and int(g['home_score']) == direct['home_score'] == int(source['points'])
                and int(g['away_score']) == direct['away_score'] == int(source['opponent_points'])
                and g['home_abbr'] == source['team_abbr'] and g['away_abbr'] == source['opponent_abbr']
                and g['season_start'] == source['season_start']
                and g['season_type'] == source['season_type']):
            raise ValueError(f'Teams, scores or season disagree across sources: {gid}')
        available = by_game.get(gid, [])
        if not available:
            excluded_games.append({'game_id': gid, 'reason': 'No eligible closing price in fixed provider order'})
            continue
        selected = min(available, key=lambda q: PROVIDER_ORDER.index(q['provider_id']))
        if sum(q['provider_id'] == selected['provider_id'] for q in available) != 1:
            raise ValueError(f'Duplicate selected quote: {gid}')
        if not (selected['source_event_id'] == g['source_event_id'] and selected['home_abbr'] == g['home_abbr']
                and selected['away_abbr'] == g['away_abbr']
                and timestamp(selected['scheduled_start_utc']) == direct['start']):
            raise ValueError(f'Quote identity/start mismatch: {gid}')

        # timing proxies: decide one minute before tip-off; settle next day at noon
        start = direct['start']
        decision = start - timedelta(minutes=1)
        local = start.astimezone(EASTERN)
        settle = datetime.combine(local.date() + timedelta(days=1), time(12), tzinfo=local.tzinfo).astimezone(timezone.utc)
        settle = max(settle, start + timedelta(hours=6))
        if direct['home_score'] == direct['away_score']:
            raise ValueError(f'Tied completed NBA game: {gid}')
        year = int(g['season_start'])
        rows.append(dict(game_id=gid, season=f'{year}-{str(year + 1)[-2:]}',
                         home_team=g['home_abbr'], away_team=g['away_abbr'],
                         decision_time=decision.isoformat(), start_time=start.isoformat(), settlement_time=settle.isoformat(),
                         home_odds=american_to_decimal(selected['home_moneyline']),
                         away_odds=american_to_decimal(selected['away_moneyline']),
                         home_win=int(direct['home_score'] > direct['away_score']), bookmaker=selected['bookmaker'],
                         source_event_id=g['source_event_id'], home_score=direct['home_score'], away_score=direct['away_score'],
                         home_moneyline=selected['home_moneyline'], away_moneyline=selected['away_moneyline'], provider_id=selected['provider_id'], snapshot='close', quote_timestamp_utc='',
                         timestamp_precision='opening/closing label only; publication timestamp unavailable', benchmark_only=True,
                         decision_time_assumption='scheduled_start_minus_1_minute_proxy_not_observed_quote_time',
                         settlement_time_assumption='next_calendar_day_noon_America_New_York_minimum_6_hours_after_start',
                         source_url=selected['source_url']))

    # writing the modern games csv and validating it by loading it back
    rows.sort(key=lambda r: (r['decision_time'], r['game_id']))
    target = output / 'nba_closing_benchmark.csv'
    with target.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + EXTRA)
        w.writeheader()
        w.writerows(rows)
    load_games(target)

    # team-game logs 
    stat_fields = ['game_id', 'season_start', 'season_type', 'game_date', 'team_id', 'team_abbr',
                   'opponent_id', 'opponent_abbr', 'is_home', 'points', 'opponent_points', 'fga', 'fgm',
                   'fg3a', 'fg3m', 'fta', 'ftm', 'turnovers', 'rebounds', 'assists', 'steals', 'won', 'data_quality']
    regular = [r for r in teams if r['season_type'] == 'Regular Season']
    with (output / 'nba_team_game_logs.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=stat_fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(regular)

    # creating audit report
    seasons = {}
    for season in sorted({r['season'] for r in rows}):
        cohort = [r for r in rows if r['season'] == season]
        seasons[season] = dict(games=len(cohort), bookmakers=dict(Counter(r['bookmaker'] for r in cohort)),
                               first_start=cohort[0]['start_time'], last_start=cohort[-1]['start_time'])
    report = dict(dataset=str(target), games=len(rows), seasons=seasons,
                  excluded_games=len(excluded_games), rejected_quotes=len(rejected_quotes),
                  independent_scoreboard_events=len(checks), provider_order=PROVIDER_ORDER,
                  team_log_rows=len(regular), team_log_seasons=sorted({r['season_start'] for r in regular}),
                  input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()
                                if p.name.endswith('.csv.gz')},
                                limitations=['Prices have no verifiable publication timestamps; not an execution-grade backtest.',
                                             'Settlement delays are assumptions, not observed completion times.',
                                             'Provider varies using a fixed precedence'])
    (output / 'nba_data_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

# Older seasons matched to team logs
# Defining function to convert Kaggle team codes to the standard abbreviations
def team(value):
    return TEAM_ALIASES.get(value.lower(), value.upper())

# Defining function to validate one older game against the team log
def historical_row(row, home_log):
    if (team(row['home']) != home_log['team_abbr'] or team(row['away']) != home_log['opponent_abbr']
        or row['date'] != home_log['game_date'] or int(row['season']) - 1 != int(home_log['season_start'])):
        raise ValueError('Date/team/season mismatch')
    if (float(row['score_home']), float(row['score_away'])) != (float(home_log['points']), float(home_log['opponent_points'])):
        raise ValueError('Final score disagreement with team-game archive')
    h, a = american_to_decimal(row['moneyline_home']), american_to_decimal(row['moneyline_away'])
    if not -.02 <= 1 / h + 1 / a - 1 <= .20:
        raise ValueError('Implausible two-way overround')
    home_score, away_score = int(row['score_home']), int(row['score_away'])
    if home_score == away_score:
        raise ValueError('Tied completed NBA game')

    # Older data has dates only: decide at noon, "start" at 1pm, settle next day at noon
    date = datetime.strptime(row['date'], '%Y-%m-%d').date()
    decision = datetime.combine(date, time(12), tzinfo=EASTERN)
    start = datetime.combine(date, time(13), tzinfo=EASTERN)
    settle = datetime.combine(date + timedelta(days=1), time(12), tzinfo=EASTERN)
    year = int(row['season']) - 1
    return dict(game_id=home_log['game_id'], season=f'{year}-{str(year + 1)[-2:]}',
                home_team=team(row['home']), away_team=team(row['away']), decision_time=decision.isoformat(),
                start_time=start.isoformat(), settlement_time=settle.isoformat(), home_odds=h, away_odds=a,
                home_win=int(home_score > away_score), bookmaker='SBR archive (bookmaker unspecified)',
                source_event_id='', home_score=home_score, away_score=away_score,
                home_moneyline=row['moneyline_home'], away_moneyline=row['moneyline_away'],
                provider_id='', snapshot='unspecified_historical_quote', quote_timestamp_utc='',
                timestamp_precision='game date only; quote/start times unavailable', benchmark_only=True,
                decision_time_assumption='game_date_noon_US_Eastern_daily_batch_proxy',
                start_time_assumption='game_date_13h_US_Eastern_proxy_not_observed_tipoff',
                settlement_time_assumption='next_calendar_day_noon_US_Eastern', source_url=KAGGLE_PAGE,
                data_source='kaggle_v4_SportsbookReviewsOnline', observed_start_time=False)

# Defining function to add older seasons
def build_historical(archive_path=config.KAGGLE_RAW_DIR / KAGGLE_ZIP, logs_path=config.LOGS_CSV,
                     modern_path=config.MODERN_CSV, output_dir=config.PROCESSED_DIR):
    # reading and verifying inputs
    with zipfile.ZipFile(archive_path) as z:
        raw = z.read(KAGGLE_CSV_NAME)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != KAGGLE_CSV_SHA256:
        raise ValueError('Historical archive checksum mismatch; inspect changed source before import')
    source = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    with open(logs_path, newline='') as f:
        logs = list(csv.DictReader(f))
    with open(modern_path, newline='') as f:
        modern = list(csv.DictReader(f))
    load_games(modern_path)

    # indexing home-team log rows by (date, home, away) for exact matching
    lookup = {}
    for row in logs:
        if row['is_home'] == '1' and row['season_type'] == 'Regular Season':
            key = (row['game_date'], row['team_abbr'], row['opponent_abbr'])
            if key in lookup:
                raise ValueError(f'Duplicate team-game key: {key}')
            lookup[key] = row
    first_modern = min(int(row['season'][:4]) for row in modern)
    earliest = min(int(row['season_start']) for row in logs)

    # Converting each older regular seasn game that has both moneylines and matches a log
    rows, excluded, missing_odds, seen = [], [], Counter(), set()
    for row in source:
        if row['regular'] != 'True' or row['playoffs'] != 'False':
            continue
        year = int(row['season']) - 1
        if not earliest <= year < first_modern:
            continue
        key = (row['date'], team(row['home']), team(row['away']))
        if key in seen:
            raise ValueError(f'Duplicate historical matchup: {key}')
        seen.add(key)
        if not row['moneyline_home'] or not row['moneyline_away']:
            missing_odds[str(year)] += 1
            continue
        match = lookup.get(key)
        try:
            if match is None:
                raise ValueError('No exact date/home/away team-log match')
            rows.append(historical_row(row, match))
        except ValueError as exc:
            excluded.append(dict(date=row['date'], home=team(row['home']), away=team(row['away']),
                                 reason=str(exc), game_id=match['game_id'] if match else None))


    # Appending the modern rows, taggedd with their source
    for row in modern:
        row['data_source'] = 'ESPN_historical_closing'
        row['observed_start_time'] = True
        row['start_time_assumption'] = 'ESPN_observed_scheduled_start'
        rows.append(row)
    rows.sort(key=lambda r: (datetime.fromisoformat(r['decision_time']), r['game_id']))

    # Writing via a temp file
    fields = FIELDS + sorted(set().union(*(r.keys() for r in rows)) - set(FIELDS))
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / 'nba_expanded_benchmark.csv'
    with tempfile.NamedTemporaryFile(mode='w', newline='', suffix='.csv', dir=root, delete=False) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    try:
        load_games(tmp)
        os.replace(tmp, target)
    finally: 
        tmp.unlink(missing_ok=True)

    # Creating coverage report per season
    coverage = {}
    for season in sorted({r['season'] for r in rows}):
        cohort = [r for r in rows if r['season'] == season]
        full = sum(1 for r in logs if r['is_home'] == '1' and r['season_start'] == season[:4]
                   and r['season_type'] == 'Regular Season')
        coverage[season] = dict(games=len(cohort), team_log_games=full,
                                sources=dict(Counter(r['data_source'] for r in cohort)), complete=len(cohort) == full)
    report = dict(dataset=str(target), total_games=len(rows), older_games_added=len(rows) - len(modern),
                  seasons=coverage, missing_older_odds_by_start_year=dict(missing_odds),
                  excluded_older_games=len(excluded), source_page=KAGGLE_PAGE, csv_sha256=digest,
                  limitations=['Older bookmaker and quote time are unspecified; not verified closing odds.',
                               'Older decision/start/settlement times are date-based proxies.',
                               '2022-23 moneylines stop partway through the season; missing prices are not imputed.'])
    (root / 'nba_expanded_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

# Defining function to fetch and rebuild every processed file
def build_all():
    fetch_espn_archive()
    fetch_kaggle()
    archive = build_archive()
    historical = build_historical()
    ctx = build_context(config.GAMES_CSV, config.LOGS_CSV, config.CONTEXT_CSV)
    return dict(modern_games=archive['games'], total_games=historical['total_games'],
                seasons=historical['seasons'], context_rows=ctx['rows'])
