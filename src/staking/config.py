import os
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[2]

# Using the environment variable if set (Colab -> Drive), otherwise the repo folders
DATA_DIR = Path(os.environ.get("STAKING_DATA", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("STAKING_RESULTS", ROOT / "results"))

# Raw downloads
RAW_DIR = DATA_DIR / "raw"
ESPN_RAW_DIR = RAW_DIR / "espn_archive" # ESPN-era odds and scoreboards
KAGGLE_RAW_DIR = RAW_DIR / "historical_odds" # Kaggle 2007-2024

# Processed files
PROCESSED_DIR = DATA_DIR / "processed"
MODERN_CSV = PROCESSED_DIR / "nba_closing_benchmark.csv" # ESPN-era closing prices
LOGS_CSV = PROCESSED_DIR / "nba_team_game_logs.csv" # team-game results
GAMES_CSV = PROCESSED_DIR / "nba_expanded_benchmark.csv" # modern and older prices
CONTEXT_CSV = PROCESSED_DIR / "nba_expanded_context.csv" # lagged pregame team features

# Season splits
TRAIN_SEASONS = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22"]
EXCLUDED_SEASONS = ["2022-23"]
SELECT_SEASON = "2023-24"
EVAL_SEASON = "2024-25"
FINAL_SEASON = "2025-26"

# Environment settings
INITIAL_BANKROLL = 1000.0 # simulated dollars at the start of every season
STAKE_CAP = 0.05 # max fraction of equity on one game
EXPOSURE_LIMIT = 0.20 # max fraction of equity locked in unsettled bets
BANKROLL_FLOOR = 0.20 # season ends early if equity <= 20% of the start
ELO_WEIGHT = 0.20 # forecast = 0.8 * market probability + 0.2 * Elo
MIN_STAKE_FRACTION = 1e-4 # any smaller stake is treated as a skip

# Kelly multipliers the agent can choose
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)

# Baselines
KELLY_FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.0) # fixed multipliers: the Kelly frontier
FLAT_STAKE = 0.02 # flat 2% of equity whenever there is an edge
DRAWDOWN_KELLY_BASE = 0.5 # drawdown-Kelly: starting at half-Kelly
DRAWDOWN_KELLY_ZERO_AT = 0.30 # shrink linearly to 0 at a 30% drawdown

# Training
EPOCHS = 10 # passes over the training seasons
SEEDS = tuple(range(5)) # default seeds per setting
HEADLINE_SEEDS = tuple(range(10)) # more seeds for the two head-to-head comparisons

# Experiment grids
BETAS = (0.0, 0.5, 1.0, 2.0, 4.0) # drawdown penalty in the reward
NOISE_BETAS = (0.5, 2.0) # betas used in noise sweep
SIGMAS = (0.0, 0.1, 0.2, 0.4) # forecast noise on the logit scale
SYNTH_TAU = 0.30 # how far true probabilities stray from the market
SYNTH_EVAL_DRAWS = 20 # simulated outcome draws per synthetic evaluation
OBS_SETS = ("full", "per_game") # state ablation

# Evaluation
BOOTSTRAP_SAMPLES = 500
BOOTSTRAP_SEED = 17
