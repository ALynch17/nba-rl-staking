# Hand-made staking rules (the baselines) and a helper to run any rule over a season
import math
from . import config

# Baseline rules
def constant(lam):
    def policy(env):
        return lam
    policy.__name__ = f"kelly_{lam:g}"
    return policy

# Defining function to bet a flat fraction of equity whenever there is an edge
def flat(stake=config.FLAT_STAKE):
    def policy(env):
        _, _, _, f = env.kelly_bet()
        return stake / f if f > 0 else 0.0
    policy.__name__ = f"flat_{stake:g}"
    return policy

# Defining function to start at 'base' x kelly and shrink linearly to 0 as the drawdown reaches 'zero_at'
def drawdown_kelly(base=config.DRAWDOWN_KELLY_BASE, zero_at=config.DRAWDOWN_KELLY_ZERO_AT):
    def policy(env):
        return base * max(0.0, 1 - env.drawdown / zero_at)
    policy.__name__ = "drawdown_kelly"
    return policy

# Defining function for risk-constrained kelly for a single bet
def risk_constrained_kelly(alpha=0.7, beta=0.1):
    r = math.log(beta) / math.log(alpha)

    def excess(f, q, b):
        return q * (1 + f * b) ** (-r) + (1 - q) * (1 - f) ** (-r) - 1

    def policy(env):
        side, q, odds, f_star = env.kelly_bet()
        if side is None:
            return 0.0
        b = odds - 1
        if excess(f_star, q, b) <= 0:
            return 1.0
        lo, hi = f_star * 1e-6, f_star
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if excess(mid, q, b) <= 0 else (lo, mid)
        return lo / f_star
    policy.__name__ = "risk_constrained_kelly"
    return policy

# Defining function for every baseline used in the experiments
def baseline_suite():
    rules = {f"kelly_{lam:g}": constant(lam) for lam in config.KELLY_FRACTIONS}
    rules["flat_2pct"] = flat()
    rules["drawdown_kelly"] = drawdown_kelly()
    rules["risk_constrained_kelly"] = risk_constrained_kelly()
    rules["skip"] = constant(0.0)
    return rules

# Running a rule over a season
# Defining function to play one season with 'policy' 
def rollout(env, policy):
    env.reset()
    total = 0.0
    while not env.done:
        _, reward, _, _ = env.step_lambda(policy(env)) 
        total += reward
    m = env.metrics()
    # Safety check: summed rewards must equal log growth - beta * max_drawdown
    expected = m["log_growth"] - env.risk_penalty * m["max_drawdown"]
    if not math.isclose(total, expected, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError("Reward accounting mismatch")
    return dict(m, reward=total), list(env.curve)
