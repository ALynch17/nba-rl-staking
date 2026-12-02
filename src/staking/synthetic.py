# Synthetic seasons with a known true probability, for the noise sweep
from dataclasses import replace
import numpy as np
from . import config

EPS = 1e-6

# Defining helper functions for calculations
def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1-p))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# One synthetic season
# Defining function to return (games with simulated outcomes, {game_id: agent forecast}, {game_id: true probability})
def synthetic_season(games, sigma, seed, tau=config.SYNTH_TAU):
    if sigma < 0 or tau < 0:
        raise ValueError("sigma and tau must be >= 0")
    games = sorted(games, key=lambda g: (g.decision_time, g.game_id))
    n = len(games)

    # all randomness drawn first in a fixed order
    rng = np.random.default_rng(seed)
    z_true = rng.standard_normal(n) # how far the truth is from the market
    z_forecast = rng.standard_normal(n) # forecast error (scaled by sigma)
    u = rng.random(n) # coin flips for the outcomes

    # probabilities
    market = np.array([g.market_home_probability for g in games])
    p_true = sigmoid(logit(market) + tau * z_true)
    p_hat = np.clip(sigmoid(logit(p_true) + sigma * z_forecast), EPS, 1 - EPS)

    # new games: same schedule and odds, simulated results
    new_games = [replace(g, home_win=bool(u[k] < p_true[k])) for k, g in enumerate(games)]
    forecasts = {g.game_id: float(p_hat[k]) for k, g in enumerate(games)}
    truths = {g.game_id: float(p_true[k]) for k, g in enumerate(games)}
    return new_games, forecasts, truths