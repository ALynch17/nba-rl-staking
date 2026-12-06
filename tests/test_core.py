import math
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from staking import config, policies, synthetic
from staking.data import Game
from staking.env import PATH_FEATURES, StakingEnv, kelly_fraction


# Testing with fake data
# Defining function to create fake season
def fake_season(n=240, seed=0, season="2024-25"):
    rng = random.Random(seed)
    games, elo = [], {}
    t0 = datetime(2024, 10, 22, 23, tzinfo=timezone.utc)
    for i in range(n):
        start = t0 + timedelta(days=i // 6, minutes=30 * (i % 6))
        true = min(.9, max(.1, rng.gauss(.58, .15)))
        market = min(.92, max(.08, true + rng.gauss(0, .05)))
        g = Game(f"g{i}", season, f"H{i % 15}", f"A{i % 15}", start - timedelta(minutes=1), start,
                 start + timedelta(hours=13), round(1 / (market * 1.045), 3), 
                 round(1 / ((1 - market) * 1.045), 3), rng.random() < true, "fake")

        games.append(g)
        elo[g.game_id] = min(.95, max(.05, true + rng.gauss(0, .03)))
    return games, elo

@pytest.fixture
def season():
    return fake_season()


# Kelly and the environment
def test_kelly_formula():
    assert kelly_fraction(0.6, 2.0) == pytest.approx(0.2)
    assert kelly_fraction(0.5, 2.0) == 0.0
    assert kelly_fraction(0.4, 2.0) == 0.0

def test_half_kelly_matches_independent_replay(season):
    games, elo = season
    env = StakingEnv(games, elo_probs=elo)
    metrics, _ = policies.rollout(env, policies.constant(0.5))

    # Independent replay
    cash, pending = config.INITIAL_BANKROLL, []
    for k, g in enumerate(games):
        p = (1 - config.ELO_WEIGHT) * g.market_home_probability + config.ELO_WEIGHT * elo[g.game_id]
        side, q, odds = max([("home", p, g.home_odds), ("away", 1 - p, g.away_odds)], key=lambda x: x[1] * x[2])
        f = max(0.0, (q * odds - 1) / (odds - 1))
        locked = sum(s for _, s, _ in pending)
        equity = cash + locked
        room = min(config.STAKE_CAP, cash / equity, config.EXPOSURE_LIMIT - locked / equity)
        fraction = min(0.5 * f, max(0.0, room))
        if f > 0 and fraction >= config.MIN_STAKE_FRACTION:
            stake = fraction * equity
            won = g.home_win if side == "home" else not g.home_win
            cash -= stake
            pending.append((g.settlement_time, stake, stake * odds if won else 0.0))
        nxt = games[k + 1].decision_time if k + 1 < len(games) else None
        cash += sum(pay for t, _, pay in pending if nxt is None or t <= nxt)
        pending = [x for x in pending if not (nxt is None or x[0] <= nxt)]
    assert metrics["final_bankroll"] == pytest.approx(cash, rel=1e-12)

def test_mask_is_skip_only_without_edge(season):
    games, elo = season
    market_only = StakingEnv(games, elo_weight=0.0)
    assert market_only.done and market_only.metrics()["bets"] == 0
    env = StakingEnv(games, elo_probs=elo)
    assert env.action_mask().all()

def test_stakes_respect_caps(season):
    games, elo = season
    env = StakingEnv(games, elo_probs=elo, record=True)
    policies.rollout(env, policies.constant(max(config.LAMBDAS)))
    assert max(t["fraction"] for t in env.trades) <= config.STAKE_CAP + 1e-12

def test_open_bets_never_exceed_exposure_limit(season):
    games, elo = season
    env = StakingEnv(games, elo_probs=elo, elo_weight=1.0, stake_cap=0.05, exposure_limit=0.08)
    while not env.done:
        env.step_lambda(max(config.LAMBDAS))
        if not env.done:
            assert env.locked <= env.exposure_limit * env.equity + 1e-9

def test_reward_identity_and_ledger(season):
    games, elo = season
    env = StakingEnv(games, elo_probs=elo, risk_penalty=2.0, record=True)
    rng = np.random.default_rng(0)
    obs, total = env.reset(), 0.0
    while not env.done:
        _, r, _, _ = env.step(int(rng.choice(np.flatnonzero(env.action_mask()))))
        total += r
    m = env.metrics()
    assert total == pytest.approx(m["log_growth"] - 2.0 * m["max_drawdown"], abs=1e-9)
    assert sum(t["net_profit"] for t in env.trades) == pytest.approx(env.equity - env.initial, abs=1e-6)

def test_per_game_observation_drops_path_features(season):
    games, elo = season
    full = StakingEnv(games, elo_probs=elo)
    per_game = StakingEnv(games, elo_probs=elo, obs_set="per_game")
    assert not set(PATH_FEATURES) & set(per_game.feature_names)
    assert per_game.observation_size == full.observation_size - len(PATH_FEATURES)
    assert np.allclose(full.observation()[len(PATH_FEATURES):], per_game.observation())

# Baselines
def test_drawdown_kelly_shrinks_to_zero():
    rule = policies.drawdown_kelly()

    class FakeEnv:
        drawdown = 0.0
    env = FakeEnv()
    for dd, expected in [(0.0, 0.5), (0.15, 0.25), (0.30, 0.0), (0.5, 0.0)]:
        env.drawdown = dd
        assert rule(env) == pytest.approx(expected)

def test_risk_constrained_kelly_within_bounds(season):
    games, elo = season
    env = StakingEnv(games, elo_probs=elo)
    rule = policies.risk_constrained_kelly()
    r = math.log(0.1) / math.log(0.7)
    while not env.done:
        lam = rule(env)
        _, q, odds, f = env.kelly_bet()
        stake = lam * f
        assert 0.0 <= lam <= 1.0
        assert q * (1 + stake * (odds - 1)) ** (-r) + (1 - q) * (1 - stake) ** (-r) <= 1 + 1e-9
        env.step_lambda(lam)

def test_every_baseline_runs(season):
    games, elo = season
    for name, rule in policies.baseline_suite().items():
        m, _ = policies.rollout(StakingEnv(games, elo_probs=elo, risk_penalty=1.0), rule)
        assert m["final_bankroll"] > 0, name

# Synthetic seasons
def test_synthetic_zero_noise_means_forecast_is_truth(season):
    games, _ = season
    _, forecasts, truths = synthetic.synthetic_season(games, sigma=0.0, seed=1)
    assert all(abs(forecasts[k] - truths[k]) < 1e-9 for k in truths)

def test_synthetic_outcomes_paired_across_sigma(season):
    games, _ = season
    g0, _, t0 = synthetic.synthetic_season(games, sigma=0.0, seed=1)
    g1, _, t1 = synthetic.synthetic_season(games, sigma=0.4, seed=1)
    assert t0 == t1 and [g.home_win for g in g0] == [g.home_win for g in g1]


def test_synthetic_market_truth_gives_no_bets(season):
    games, _ = season
    sim, forecasts, _ = synthetic.synthetic_season(games, sigma=0.0, seed=1, tau=0.0)
    assert StakingEnv(sim, home_probabilities=forecasts).metrics()["bets"] == 0

# Real data
@pytest.mark.skipif(not config.GAMES_CSV.exists() or not config.CONTEXT_CSV.exists(),
                    reason="real data not built yet")
def test_real_data_splits_are_clean():
    from staking import experiments
    seasons, context = experiments.load_real()
    assert config.FINAL_SEASON not in seasons
    order = config.TRAIN_SEASONS + [config.SELECT_SEASON, config.EVAL_SEASON]
    for earlier, later in zip(order, order[1:]):
        assert max(g.settlement_time for g in seasons[earlier]) < min(g.decision_time for g in seasons[later])
    for games in seasons.values():
        assert all(g.game_id in context for g in games)
