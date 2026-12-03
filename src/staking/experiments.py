# Training, evaluation, the three experiment grids, bootstrap and the final test
import math, multiprocessing, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import config, io, policies, synthetic
from .context import load_context
from .data import by_season, load_games
from .env import StakingEnv

RUNS_DIR = config.RESULTS_DIR / "runs" # every training run lives here
SYNTH_SELECT_DRAWS = 3 # simulated selection-season draws averaged to pick the best epoch
EASTERN = ZoneInfo("America/New_York")
_DATA_CACHE = {} # each worker process loads the real data once


# Data
# Defining function to load games and context for the train/select/eval seasons
def load_real(include_final=False):
    key = bool(include_final)
    if key not in _DATA_CACHE:
        seasons = by_season(load_games(config.GAMES_CSV))
        wanted = config.TRAIN_SEASONS + [config.SELECT_SEASON, config.EVAL_SEASON]
        if include_final:
            wanted.append(config.FINAL_SEASON)
        missing = [s for s in wanted if s not in seasons]
        if missing:
            raise ValueError(f"Missing seasons in {config.GAMES_CSV}: {missing}")
        subset = {s: seasons[s] for s in wanted}
        games = [g for s in wanted for g in subset[s]]
        context = load_context(config.CONTEXT_CSV, games, data_path=config.GAMES_CSV)
        _DATA_CACHE[key] = (subset, context)
    return _DATA_CACHE[key]

# Defining function to make real seasons use the market+Elo forecast
def make_env(games, context=None, forecasts=None, beta=0.0, obs_set="full", record=False):
    if forecasts is not None:
        return StakingEnv(games, home_probabilities=forecasts, risk_penalty=beta,
                          obs_set=obs_set, record=record)
    return StakingEnv(games, context=context, risk_penalty=beta, obs_set=obs_set, record=record)

# Defining function to return a synthetic version of a real season (same schedule and odds, simulated outcomes)
def synthetic_env(games, sigma, seed, beta=0.0, obs_set="full", record=False):
    sim_games, forecasts, _ = synthetic.synthetic_season(games, sigma, seed)
    return make_env(sim_games, forecasts=forecasts, beta=beta, obs_set=obs_set, record=record)

# Seed ranges never overlap, so training never sees a selection/evaluation draw
def train_draw_seed(run_seed, epoch, season_index):
    return 10_000_000 + 100_000 * run_seed + 100 * epoch + season_index

def select_draw_seeds():
    return [900_000 + k for k in range(SYNTH_SELECT_DRAWS)]

def eval_draw_seeds():
    return [800_000 + k for k in range(config.SYNTH_EVAL_DRAWS)]

# Run specifications
# Defining function to make one training run
def make_spec(setting, beta, seed, sigma=None, obs_set="full", epochs=config.EPOCHS):
    if setting not in ("real", "synthetic"):
        raise ValueError("setting must be 'real' or 'synthetic'")
    if (setting == "synthetic") != (sigma is not None):
        raise ValueError("sigma is required for synthetic runs and not allowed for real ones")
    return dict(setting=setting, sigma=sigma, beta=float(beta), obs_set=obs_set,
                seed=int(seed), epochs=int(epochs))

# Defining function to create folder name
def spec_name(spec):
    sigma = f"_s{spec['sigma']:g}" if spec["setting"] == "synthetic" else ""
    return f"{spec['setting']}{sigma}_b{spec['beta']:g}_{spec['obs_set']}_seed{spec['seed']}"

# Defining function for creating specs for experiment 1: real data, one run per (beta, seed)
def frontier_specs(betas=config.BETAS, seeds=config.SEEDS):
    return [make_spec("real", b, s) for b in betas for s in seeds]

# Defining function for creating specs for experiment 2: synthetic seasons
def noise_specs(sigmas=config.SIGMAS, betas=config.NOISE_BETAS, seeds=config.SEEDS):
    return [make_spec("synthetic", b, s, sigma=sig) for sig in sigmas for b in betas for s in seeds]

# Defining function for creating specs for experiment 3: full vs per-game state, on real data and on one synthetic setting
def ablation_specs(real_beta, synth_sigma, synth_beta, seeds=config.HEADLINE_SEEDS):
    specs = []
    for obs in config.OBS_SETS:
        for s in seeds:
            specs.append(make_spec("real", real_beta, s, obs_set=obs))
            specs.append(make_spec("synthetic", synth_beta, s, sigma=synth_sigma, obs_set=obs))
    return specs

# Playing a season with an agent
# Defining function for one season with the DQN agent
def play(env, agent, epsilon=0.0, learn=False):
    obs = env.reset()
    total = 0.0
    while not env.done:
        action = agent.act(obs, env.action_mask(), epsilon)
        next_obs, reward, done, _ = env.step(action)
        if learn:
            agent.learn(obs, action, reward, next_obs, done, env.action_mask())
        obs, total = next_obs, total + reward
    m = env.metrics()
    expected = m["log_growth"] - env.risk_penalty * m["max_drawdown"]
    if not math.isclose(total, expected, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError("Reward accounting mismatch")
    return dict(m, reward=total)

# Defining function to wrap a trained agent as a policy(env) -> lambda, so it runs through policies.rollout
def agent_policy(agent):
    def policy(env):
        return env.lambdas[agent.act(env.observation(), env.action_mask(), 0.0)]
    return policy

# Defining function to average a list of metric dicts
def mean_metrics(rows):
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float, bool, np.number))]
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}

# One training run
# Defining function to build (reference env, train-env builder, selection envs, evaluation envs) for a spec
def _envs_for(spec):
    seasons, context = load_real()
    beta, obs, setting = spec["beta"], spec["obs_set"], spec["setting"]
    train_games = [seasons[s] for s in config.TRAIN_SEASONS]

    if setting == "real":
        fixed = [make_env(g, context, beta=beta, obs_set=obs) for g in train_games]
        train_envs = lambda epoch: fixed
        select_envs = [make_env(seasons[config.SELECT_SEASON], context, beta=beta, obs_set=obs)]
        eval_envs = [make_env(seasons[config.EVAL_SEASON], context, beta=beta, obs_set=obs, record=True)]
    else:
        sigma = spec["sigma"]
        train_envs = lambda epoch: [synthetic_env(g, sigma, train_draw_seed(spec["seed"], epoch, j),
                                                  beta=beta, obs_set=obs)
                                    for j, g in enumerate(train_games)]
        select_envs = [synthetic_env(seasons[config.SELECT_SEASON], sigma, s, beta=beta, obs_set=obs)
                       for s in select_draw_seeds()]
        eval_envs = [synthetic_env(seasons[config.EVAL_SEASON], sigma, s, beta=beta, obs_set=obs, record=True)
                     for s in eval_draw_seeds()]

    return select_envs[0], train_envs, select_envs, eval_envs

# Defining function to train one agent, keep its best epoch, evaluate it and save everything
def run_one(spec, out_root=RUNS_DIR):
    out = Path(out_root) / spec_name(spec)
    if (out / "result.json").exists():
        return io.load_json(out / "result.json")
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from .agent import DoubleDQN, epsilon_schedule
    torch.set_num_threads(1)

    start = time.time()
    reference, train_envs, select_envs, eval_envs = _envs_for(spec)
    agent = DoubleDQN(reference.observation_size, reference.n_actions, seed=spec["seed"])
    order_rng = np.random.default_rng(spec["seed"])

    # training; after each epoch score the greedy policy on the selection season
    history, best_score, best_weights, best_epoch = [], -math.inf, None, None
    for epoch in range(spec["epochs"]):
        eps = epsilon_schedule(epoch, spec["epochs"])
        envs = train_envs(epoch)
        train = [play(envs[k], agent, eps, learn=True) for k in order_rng.permutation(len(envs))]
        select = mean_metrics([play(env, agent) for env in select_envs])
        history.append(dict(epoch=epoch+1, epsilon=eps, updates=agent.updates, loss=agent.last_loss,
                            train_log_growth=float(np.mean([m["log_growth"] for m in train])),
                            select_reward=select["reward"], select_log_growth=select["log_growth"],
                            select_max_drawdown=select["max_drawdown"]))
        io.save_json(history, out / "history.json")
        if select["reward"] > best_score:
            best_score, best_weights, best_epoch = select["reward"], agent.get_weights(), epoch + 1

    # Evaluating the selected checkpoint on the evaluation season
    agent.set_weights(best_weights)
    torch.save(best_weights, out / "selected.pt")
    draws = [play(env, agent) for env in eval_envs]
    pd.DataFrame(eval_envs[0].trace).to_csv(out / "trace.csv", index=False)
    io.save_json(list(eval_envs[0].curve), out / "curve.json")

    result = dict(spec, name=spec_name(spec), selected_epoch=best_epoch,
                   eval_season=config.EVAL_SEASON, seconds=round(time.time() - start, 1),
                   **{f"eval_{k}": v for k, v in mean_metrics(draws).items()})
    if spec["setting"] == "synthetic":
        result["eval_draws"] = [dict(seed=s, log_growth=d["log_growth"], max_drawdown=d["max_drawdown"],
                                     floor_hit=d["floor_hit"]) for s, d in zip(eval_draw_seeds(), draws)]
    io.save_json(result, out / "result.json")
    return result 

# Defining function to run_one but return the error instead of crashing the whole grid
def _safe_run(spec, out_root):
    try:
        return run_one(spec, out_root)
    except Exception:
        return dict(spec, name=spec_name(spec), failed=True, error=traceback.format_exc())

# Running a whole grid
# Defining function to run every spec
def run_grid(specs, out_root=RUNS_DIR, workers=1):
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    results, todo = [], []
    for spec in specs:
        done = out_root / spec_name(spec) / "result.json"
        if done.exists():
            results.append(io.load_json(done))
        else:
            todo.append(spec)
    print(f"{len(results)} finished, {len(todo)} to run, {workers} worker(s)", flush=True)

    def report(r, k):
        status = "FAILED" if r.get("failed") else f"eval log growth {r['eval_log_growth']:+.3f}, MDD {r['eval_max_drawdown']:.3f}"
        print(f"[{k}/{len(todo)}] {r['name']}: {status}", flush=True)

    if workers <= 1:
        for k, spec in enumerate(todo, 1):
            r = _safe_run(spec, out_root)
            results.append(r)
            report(r,k)
    else:
        methods = multiprocessing.get_all_start_methods()
        ctx = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = [pool.submit(_safe_run, spec, out_root) for spec in todo]
            for k, future in enumerate(as_completed(futures), 1):
                r = future.result()
                results.append(r)
                report(r, k)

    failed = [r for r in results if r.get("failed")]
    if failed:
        print(f"{len(failed)} run(s) failed; first error:\n{failed[0]['error']}")
    return results

# Defining function to return one row per finished run
def results_table(results):
    rows = [{k: v for k, v in r.items() if k != "eval_draws"} for r in results if not r.get("failed")]
    return pd.DataFrame(rows)

# Defining function to plot learning curves for a list of specs
def load_histories(specs, out_root=RUNS_DIR):
    frames = []
    for spec in specs:
        path = Path(out_root) / spec_name(spec) / "history.json"
        if path.exists():
            frames.append(pd.DataFrame(io.load_json(path)).assign(**spec, name=spec_name(spec)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# Defining function to return folder of a finished run
def run_path(spec, out_root=RUNS_DIR):
    return Path(out_root) / spec_name(spec)

# Defining function to load a trained agent restored from <run_dir>/selected.pt
def load_agent(run_dir, observation_size, n_actions):
    from .agent import DoubleDQN
    agent = DoubleDQN(observation_size, n_actions)
    agent.load(Path(run_dir) / "selected.pt")
    return agent

# Baselines
# Defining function for create a table for every baseline rule on one season (real) or on every evaluation draw (synthetic)
def baseline_table(setting="real", sigma=None, beta=0.0, season=config.EVAL_SEASON, include_final=False):
    seasons, context = load_real(include_final=include_final)
    if setting == "real":
        envs = [(None, make_env(seasons[season], context, beta=beta))]
    else:
        envs = [(s, synthetic_env(seasons[season], sigma, s, beta=beta)) for s in eval_draw_seeds()]
    rows = []
    for draw, env in envs:
        for name, rule in policies.baseline_suite().items():
            m, _ = policies.rollout(env, rule)
            rows.append(dict(policy=name, setting=setting, sigma=sigma, beta=beta, season=season, draw=draw, **m))
    return pd.DataFrame(rows)

# Defining function to tune fractional kelly the same way as the agent
def tuned_kelly(beta, setting="real", sigma=None, fractions=config.KELLY_FRACTIONS):
    seasons, context = load_real()
    if setting == "real":
        envs = [make_env(seasons[config.SELECT_SEASON], context, beta=beta)]
    else:
        envs = [synthetic_env(seasons[config.SELECT_SEASON], sigma, s, beta=beta) for s in select_draw_seeds()]
    scores = {lam: float(np.mean([policies.rollout(env, policies.constant(lam))[0]["reward"] for env in envs]))
              for lam in fractions}
    return max(scores, key=scores.get), scores

# Bootstrapping over game nights
# Defining a function for a new season made of game nights drawn with replacement
def resample_season(games, context, rng):
    nights = {}
    for g in games:
        nights.setdefault(g.decision_time.astimezone(EASTERN).date(), []).append(g)
    keys = sorted(nights)
    origin = min(g.decision_time for g in games)
    new_games, new_context = [], {}
    for k, pick in enumerate(rng.integers(0, len(keys), len(keys))):
        night = keys[pick]
        shift = origin + timedelta(days=k) - min(g.decision_time for g in nights[night])
        for g in nights[night]:
            gid = f"{g.game_id}#b{k}"
            new_games.append(replace(g, game_id=gid, decision_time=g.decision_time + shift,
                                     start_time=g.start_time + shift, settlement_time=g.settlement_time + shift))
            new_context[gid] = context[g.game_id]
    return new_games, new_context


# Defining function to replay each policy on n resampled seasons
def bootstrap(policy_dict, season=config.EVAL_SEASON, n=config.BOOTSTRAP_SAMPLES,
              seed=config.BOOTSTRAP_SEED, include_final=False):
    seasons, context = load_real(include_final=include_final)
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n):
        games, ctx = resample_season(seasons[season], context, rng)
        env = make_env(games, ctx)
        for name, policy in policy_dict.items():
            m, _ = policies.rollout(env, policy)
            rows.append(dict(sample=b, policy=name, log_growth=m["log_growth"],
                             max_drawdown=m["max_drawdown"], final_bankroll=m["final_bankroll"]))
    return pd.DataFrame(rows)

# Statistics Helpers
# Defining function for median and a bootstrap confidence interval for it
def median_ci(values, n=10_000, seed=config.BOOTSTRAP_SEED, level=0.95):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    medians = np.median(values[rng.integers(0, len(values), (n, len(values)))], axis=1)
    lo, hi = np.quantile(medians, [(1 - level) / 2, (1 + level) / 2])
    return dict(median=float(np.median(values)), ci_low=float(lo), ci_high=float(hi))

# Defining function to pair differences
def paired_differences(table, left, right, key, value="eval_log_growth"):
    pick = lambda f: table.loc[(table[list(f)] == pd.Series(f)).all(axis=1)].set_index(key)[value]
    a, b = pick(left), pick(right)
    common = a.index.intersection(b.index)
    diffs = (a[common] - b[common]).to_numpy()
    return dict(n=len(diffs), positive=int((diffs > 0).sum()), **median_ci(diffs))

# Defining function to compute pareto front
def pareto_front(table, growth="log_growth", drawdown="max_drawdown"):
    keep = []
    for i, row in table.iterrows():
        beaten = ((table[growth] >= row[growth]) & (table[drawdown] <= row[drawdown]) &
                  ((table[growth] > row[growth]) | (table[drawdown] < row[drawdown]))).any()
        keep.append(not beaten)
    return table[keep]

# Final test (2025-26 to run once)
# Defining function to evaluate frozen checkpoints and every baseline once on the final season
def run_final_test(run_dirs, out, force=False):
    out = Path(out)
    if (out / "final_test.csv").exists() and not force:
        raise RuntimeError(f"Final test already run: {out / 'final_test.csv'} (the final season is used once)")
    seasons, context = load_real(include_final=True)
    games = seasons[config.FINAL_SEASON]
    rows, curves = [], {}

    # baselines (reward penalty doesn't change their decisions, only the reward value)
    for name, rule in policies.baseline_suite().items():
        m, curve = policies.rollout(make_env(games, context), rule)
        rows.append(dict(label=name, kind="baseline", **m))
        curves[name] = curve

    # frozen agents
    for label, run_dir in run_dirs.items():
        spec = io.load_json(Path(run_dir) / "result.json")
        if spec["setting"] != "real":
            raise ValueError(f"{label}: only agents trained on real data can be tested on the real final season")
        env = make_env(games, context, beta=spec["beta"], obs_set=spec["obs_set"])
        agent = load_agent(run_dir, env.observation_size, env.n_actions)
        m, curve = policies.rollout(env, agent_policy(agent))
        rows.append(dict(label=label, kind="agent", beta=spec["beta"], obs_set=spec["obs_set"], 
                         seed=spec["seed"], **m))
        curves[label] = curve

    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    io.save_table(table, out / "final_test.csv")
    io.save_json(curves, out / "final_curves.json")
    return table


