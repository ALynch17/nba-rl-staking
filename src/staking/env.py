# Season long betting environment where the agent chooses a Kelly multiplier
import math
import numpy as np
from . import config
from .context import CONTEXT_FEATURE_NAMES, context_vector

# Observation layout
# Bankroll-path features: what Kelly ignores
PATH_FEATURES = ["cash_share", "log_equity", "log_peak", "locked_share",
                 "drawdown", "max_drawdown", "season_progress"]
# Features of the current game only
GAME_FEATURES = ["home_inv_odds", "away_inv_odds", "market_home_prob", "elo_home_prob",
                 "forecast_home_prob", "bet_side", "edge", "kelly_fraction", "bet_inv_odds"]
SIDE_CODE = {"home": 1.0, "away": -1.0, None: 0.0}


# Kelly
# Defining function to compute full-kelly fraction of wealth for a bet at decimal odds (0 when there is no edge)
def kelly_fraction(probability, odds):
    return max(0.0, (probability * odds - 1) / (odds - 1))

# Environment
class StakingEnv:
    def __init__(self, games, context=None, elo_probs=None, home_probabilities=None,
                 risk_penalty=0.0, obs_set="full", lambdas=config.LAMBDAS,
                 stake_cap=config.STAKE_CAP, exposure_limit=config.EXPOSURE_LIMIT,
                 bankroll_floor=config.BANKROLL_FLOOR, initial_bankroll=config.INITIAL_BANKROLL,
                 elo_weight=config.ELO_WEIGHT, auto_skip=True, record=False):

        # input checks
        if not games or len ({g.season for g in games}) != 1:
            raise ValueError("An episode must contain exactly one nonempty season")
        if obs_set not in ("full", "per_game"):
            raise ValueError("obs_set must be 'full' or 'per_game'")
        if risk_penalty < 0 or initial_bankroll <= 0:
            raise ValueError("Invalid risk penalty or bankroll")
        if not 0 < stake_cap <= exposure_limit <= 1 or not 0 < bankroll_floor < 1:
            raise ValueError("Need 0 < stake_cap <= exposure_limit <= 1 and 0 < floor < 1")
        lambdas = tuple(float(x) for x in lambdas)
        if lambdas[0] != 0 or list(lambdas) != sorted(set(lambdas)) or lambdas[-1] <= 0:
            raise ValueError("lambdas must start at 0, be increasing and distinct")
        if home_probabilities is None and context is None and elo_probs is None and elo_weight > 0:
            raise ValueError("Elo blend needs context or elo_probs (or set elo_weight=0)")
        if context is not None and any(g.game_id not in context for g in games):
            raise ValueError("Missing pregame context for an episode game")
        if home_probabilities is not None and any(
            not 0 < home_probabilities.get(g.game_id, -1) < 1 for g in games):
            raise ValueError("Missing or invalid supplied probability")

        # Store settings
        self.games = sorted(games, key=lambda g: (g.decision_time, g.game_id))
        self.season = self.games[0].season
        self.context, self.elo_probs = context, elo_probs
        self.home_probabilities = home_probabilities
        self.risk_penalty, self.obs_set, self.lambdas = risk_penalty, obs_set, lambdas
        self.stake_cap, self.exposure_limit = stake_cap, exposure_limit
        self.floor, self.initial, self.elo_weight = bankroll_floor, initial_bankroll, elo_weight
        self.auto_skip, self.record = auto_skip, record

        # Observation layout
        self.feature_names = ((PATH_FEATURES if obs_set == "full" else []) + GAME_FEATURES
                              + (CONTEXT_FEATURE_NAMES if context is not None else []))
        self.observation_size = len(self.feature_names)
        self.n_actions = len(lambdas)
        self._context_vectors = ({g.game_id: context_vector(context[g.game_id]) for g in self.games}
                                 if context is not None else {})
        self.reset()

    # Bankroll bookkeeping
    @property
    # Defining function to compute money tied up in bets that havent settled yet
    def locked(self):
        return sum(stake for _, stake, _ in self.pending)

    @property
    # Defining function to compute cash + open stakes valued at cost
    def equity(self):
        return self.cash + self.locked

    @property
    # Defining function to compute the current fall from the highest equity so far
    def drawdown(self):
        return 1 - self.equity / self.peak

    # Defining function to update the peak, the worst drawdown so far and the babnkrooll-floor flag
    def _observe_peak(self):
        self.peak = max(self.peak, self.equity)
        self.max_drawdown = max(self.max_drawdown, 1 - self.equity / self.peak)
        self.floor_hit |= self.equity <= self.initial * self.floor

    # Defining function to pay out every bet settled by 'until' (all bets if None)
    def _settle(self, until=None):
        due = [x for x in self.pending if until is None or x[0] <= until]
        for when in sorted({x[0] for x in due}):
            batch = [x for x in self.pending if x[0] == when]
            self.pending = [x for x in self.pending if x[0] != when]
            self.cash += sum(payout for _, _, payout in batch)
            self._observe_peak()
            self.curve.append(self.equity)

    # Forecast and the Kelly bet
    # Defining function to return Elo home win probability 
    def elo_probability(self, game):
        if self.context is not None:
            return self.context[game.game_id]["elo_home_probability"]
        if self.elo_probs is not None:
            return self.elo_probs.get(game.game_id, 0.5)
        return 0.5

    # Defining function to forecast home win probability for a game
    def probability(self, game=None):
        g = game or self.games[self.i]
        if self.home_probabilities is not None:
            return self.home_probabilities[g.game_id]
        return (1 - self.elo_weight) * g.market_home_probability + self.elo_weight * self.elo_probability(g)

    # Defining function to return (side, win probability of that side, decimal odds, full-Kelly fraction); 
    def kelly_bet(self, game=None):
        g = game or self.games[self.i]
        p = self.probability(g)
        side, q, odds = max([("home", p, g.home_odds), ("away", 1 - p, g.away_odds)],
                            key=lambda x: x[1] * x[2])
        f = kelly_fraction(q, odds)
        return (side, q, odds, f) if f > 0 else (None, q, odds, 0.0)

    # Defining function to return the largest stake allowed by the cap, cash, and exposure limit
    def available_fraction(self):
        equity = self.equity
        return max(0.0, min(self.stake_cap, self.cash / equity, self.exposure_limit - self.locked / equity))

    # Defining function to return the (side, fraction of equity) that multiplier lam produces right now
    def stake_for(self, lam):
        side, _, _, f = self.kelly_bet()
        if side is None or lam <= 0:
            return None, 0.0
        fraction = min(lam * f, self.available_fraction())
        if fraction < config.MIN_STAKE_FRACTION:
            return None, 0.0
        return side, fraction

    # Defining function to return True if the current game offers a real choice
    def has_decision(self):
        if self.done:
            return False
        side, _, _, _ = self.kelly_bet()
        return side is not None and self.available_fraction() >= config.MIN_STAKE_FRACTION

    # Gym-style interface
    # Defining function to start a fresh season with the initial bankroll and return the first observation
    def reset(self):
        self.cash = self.peak = self.initial
        self.pending = []
        self.i = self.bets = self.decisions = 0
        self.staked = self.max_drawdown = 0.0
        self.done = self.floor_hit = False
        self.curve = [self.initial]
        self.trades, self.trace = [], []
        self._observe_peak()
        if self.auto_skip:
            self._skip_to_decision()
        return self.observation()

    # Defining function to choose which discrete lambdas are allowed
    def action_mask(self):
        if self.has_decision():
            return np.ones(self.n_actions, dtype=bool)
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[0] = True
        return mask

    # Defining function for the discrete step: action is an index into self.lambdas
    def step(self, action):
        if not isinstance(action, (int, np.integer)) or not 0 <= action < self.n_actions:
            raise ValueError("Action must be an index into lambdas")
        if not self.action_mask()[action]:
            raise ValueError("Action not allowed: no edge or no room to bet")
        return self.step_lambda(self.lambdas[action])

    # Defining function for the continuous step: any multiplier lam >= 0
    def step_lambda(self, lam):
        if self.done:
            raise RuntimeError("Episode has ended")
        lam = float(lam)
        if not math.isfinite(lam) or lam < 0:
            raise ValueError("lambda must be finite and >= 0")
        if self.has_decision():
            self.decisions += 1
            if self.record:
                _, _, _, f = self.kelly_bet()
                self.trace.append(dict(game_index=self.i, drawdown=self.drawdown,
                                       season_progress=self.i / len(self.games), lam=lam, kelly_fraction=f))
        side, fraction = self.stake_for(lam)
        reward = self._advance(side, fraction, lam)
        if self.auto_skip:
            reward += self._skip_to_decision()
        return self.observation(), reward, self.done, {}

    # Defining function to advance through games with no decision, collecting their settlement rewards
    def _skip_to_decision(self):
        reward = 0.0
        while not self.done and not self.has_decision():
            reward += self._advance(None, 0.0, 0.0)
        return reward

    # Defining function to place or skip the current game's bet, move to the next game and settle what's due
    def _advance(self, side, fraction, lam):
        before, old_dd = self.equity, self.max_drawdown
        game = self.games[self.i]
        if side is not None:
            stake = fraction * self.equity
            odds = game.home_odds if side == "home" else game.away_odds
            won = game.home_win if side == "home" else not game.home_win
            if self.record:
                self.trades.append(dict(game_id=game.game_id, season=game.season, side=side, lam=lam,
                                        fraction=fraction, stake=stake, decimal_odds=odds, won=won, 
                                        net_profit=stake * (odds - 1) if won else -stake,
                                        equity_before=self.equity, drawdown_before=self.drawdown))
            self.cash -= stake
            self.pending.append((game.settlement_time, stake, stake * odds if won else 0.0))
            self.bets += 1
            self.staked += stake
        self.i += 1
        if self.i == len(self.games):
            self._settle()
        else:
            self._settle(self.games[self.i].decision_time)
        if self.i == len(self.games) or self.floor_hit:
            self._settle()
            self.done = True
        reward = math.log(max(self.equity, 1e-12) / before)
        return reward - self.risk_penalty * (self.max_drawdown - old_dd)

    # Observation and metrics
    # Defining function to return feature vector for the current game
    def observation(self):
        if self.done:
            return np.zeros(self.observation_size, dtype=np.float32)
        g = self.games[self.i]
        side, q, odds, f = self.kelly_bet(g)
        equity = self.equity
        path = [self.cash / equity, math.log(equity / self.initial), math.log(self.peak / self.initial),
                self.locked / equity, self.drawdown, self.max_drawdown, self.i / len(self.games)]
        game = [1 / g.home_odds, 1 / g.away_odds, g.market_home_probability, self.elo_probability(g),
                self.probability(g), SIDE_CODE[side], q * odds - 1, f, 1 / odds]
        values = (path if self.obs_set == "full" else []) + game + self._context_vectors.get(g.game_id, [])
        return np.asarray(values, dtype=np.float32)

    # Defining function to return season summary: growth, worst drawdown, activity
    def metrics(self):
        return dict(final_bankroll=self.equity,
                    log_growth=math.log(max(self.equity, 1e-12) / self.initial),
                    max_drawdown=self.max_drawdown, floor_hit=self.floor_hit,
                    bets=self.bets, decisions=self.decisions, total_staked=self.staked,
                    roi_on_stakes=(self.equity - self.initial) / self.staked if self.staked else 0.0)
