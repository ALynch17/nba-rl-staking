# NBA RL Staking

A reinforcement learning project studying **how much to bet**, using simulated funds and historical NBA regular-season moneylines. A Double DQN agent chooses a multiplier for a Kelly-recommended stake. We compare the learned policy with fixed fractional Kelly, tuned Kelly, flat staking, drawdown-adjusted Kelly, a risk-constrained Kelly adaptation, and skipping.

The research question is whether access to bankroll history helps an agent balance growth and drawdown, and how that behavior changes when forecasts become less accurate. This is an empirical allocation study, not a new RL algorithm or a demonstrated profitable betting system.

## Current results

The headline uses **v2, full observations, drawdown penalty β = 1, and ten seeds**. Each season starts with $1,000.

| Metric | 2024–25 development evaluation | 2025–26 final assessment |
|---|---:|---:|
| Median final bankroll | $1,091.83 | $972.83 |
| Profitable seeds | 8/10 | 3/10 |
| Median maximum drawdown | 11.9% | 21.9% |
| Median bets | 85 | 123.5 |

The **same frozen headline checkpoints** were used for both seasons. On the final season, per-game agents without bankroll-path observations finished at a median of $381.78, with 0/10 profitable seeds and 76.8% median maximum drawdown. Tuned Kelly selected zero staking on the selection season and retained $1,000 during final evaluation.

Full observations substantially improved capital preservation relative to the per-game agents, but the positive development median did not carry through to the final season. Development bootstrap intervals also included zero advantage over skipping. These findings do not establish a dependable betting edge.

- [Final assessment: all 20 agents and nine baselines](results/rerun_20261207_30epochs/04_final/final_test.csv)
- [Final summary](results/rerun_20261207_30epochs/04_final/final_summary.csv)
- [Final bankroll curves](report/figures/final_equity_curves.png)
- [Ablation summary](results/05_ablation/ablation_summary.csv)
- [Ablation learning curves](results/05_ablation/ablation_curves.png)
- [Execution and interpretation notes](results/05_ablation/interpretation_notes.txt)

## What the agent learns

The forecast selects a betting side and calculates the full-Kelly equity fraction:

```text
Kelly fraction = max(0, (estimated win probability × decimal odds − 1)
                        / (decimal odds − 1))
```

The agent chooses **0, 0.25, 0.5, 0.75, 1, 1.5, or 2 times Kelly**. Zero means skip. The resulting bet is capped by 5% of current equity, available cash, and a 20% total outstanding-exposure limit. Stakes below 0.01% of equity are skipped. The environment automatically advances past games without an estimated positive edge or capacity to bet.

For example, if Kelly recommends 4% of a $1,000 bankroll, half Kelly stakes $20 and full Kelly stakes $40. Twice Kelly would recommend $80, but the 5% per-game cap limits the actual stake to $50.

Bankroll changes as bets settle. Equity is cash plus unsettled stakes valued at cost; committed funds cannot be reused until settlement. Each new season episode resets to $1,000. At the 20%-of-initial bankroll floor, the agent stops opening bets and pending bets settle. **That floor is approximately an 80% initial-capital loss stop, not a 20% drawdown cap.**

The unscaled transition reward is log-equity growth minus β times the increase in maximum drawdown. Its undiscounted season sum is:

```text
log(final bankroll / initial bankroll) − β × maximum drawdown
```

A penalty discourages risk but does not guarantee a drawdown bound.

## Inputs and forecasting

The real-data forecast is fixed at **80% normalized market probability + 20% historical Elo probability**. It is shared across the staking rules and is not assumed to beat the market.

The agent observes:

- Odds, market and forecast probabilities, selected side, estimated edge, and Kelly fraction.
- Lagged team context: Elo, games played, season win percentage, season scoring margin, last-five/last-ten scoring margins, rest days, and back-to-back status.
- In the full-state version: cash share, log equity, log peak equity, locked-capital share, current drawdown, maximum drawdown, and season progress.

Real full/per-game observations have 32/25 inputs. Synthetic full/per-game observations have 16/9 inputs and omit the real team-context table. The per-game ablation removes seven bankroll-path features, while the environment still enforces the same cash and exposure rules.

Wins and losses determine settlement and rewards. Features use previously available results under the replay's availability conventions. **Injuries, confirmed lineups, and individual player statistics are not inputs to this setup.** The agent learns sizing, not a separately fitted game-winner predictor.

## Season roles

| Season(s) | Role |
|---|---|
| 2017–18 through 2021–22 | Training: update network weights; 5,828 priced games |
| 2022–23 | Excluded because price coverage is partial |
| 2023–24 | Checkpoint selection: choose the epoch with highest selection reward |
| 2024–25 | Development evaluation: compare selected models and investigate settings |
| 2025–26 | Completed final assessment of the original frozen v2 agents |

**The network does not learn during either evaluation season.** Odds, team statistics and bankroll observations evolve game by game, so the fixed policy can make different decisions. Network parameters remain frozen.

Because 2024–25 informed development, it is not a final untouched test. The 2025–26 agent assessment was executed once on December 14, 2026, after freezing all 20 headline agents. An initial data-pipeline market-baseline artifact had already included that season, so it should not be called globally pristine.

## Experiments

### Notebook 3: main comparisons

The current full suite has **95 unique training runs**, 30 epochs per run:

1. **Real-data frontier:** β ∈ {0, 0.5, 1, 2, 4}, five seeds per setting and ten for the predefined β = 1 headline.
2. **Synthetic forecast noise:** σ ∈ {0, 0.1, 0.2, 0.4}, β ∈ {0.5, 2}, five seeds per setting. Real schedules and prices are retained, while outcomes are simulated from known probabilities and forecasts receive controlled logit-scale noise. Each model is evaluated on 20 shared outcome draws.
3. **State ablation:** full versus per-game observations, ten paired seeds, on real data and synthetic σ = 0.2, β = 0.5. Matching full-state runs are reused rather than counted as additional independent trials.

The real-data headline also uses 500 game-night bootstrap resamples. These retain each game's original context and are a sensitivity analysis, not fully regenerated NBA seasons. Seed intervals condition on the available evaluation data and do not measure uncertainty across new seasons.

### Notebook 5: training ablations

The current notebook has **42 runs**: seven variants × two settings × three seeds. The settings are real β = 1 and synthetic σ = 0.2, β = 0.5.

| Variant | Epochs | Discount γ | Reward scale |
|---|---:|---:|---:|
| `v2` | 30 | 0.99 | 100 |
| `no_scale` | 30 | 0.99 | 1 |
| `gamma1` | 30 | 1 | 100 |
| `e10` | 10 | 0.99 | 100 |
| `v1` | 10 | 1 | 1 |
| `bandit` | 30 | 0 | 100 |
| `e50` | 50 | 0.99 | 100 |

All six v2 reproduction cases matched the saved overnight evaluation metrics and selected epochs. Other variants proceeded only after that check. No `src` files were changed for execution.

Reward scaling and training duration matter in some comparisons; γ = 1 and longer training improve some synthetic results. These finite ablations do **not** establish that any remaining performance gap must be intrinsic to the task.

The entropy diagnostic measures the empirical distribution of **greedy action choices across a season**, not conditional stochastic-policy entropy at one state. Training loss is the last minibatch loss and changes numerical scale with reward scaling. Changing epochs also changes the epsilon-decay clock. The γ = 0 variant removes future-value bootstrapping within a delayed-settlement environment; it is not a fully independent contextual-bandit formulation.

## Setup

Python 3.10 or newer is required; Python 3.11/3.12 is a practical choice for PyTorch compatibility.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
```

On Windows, activate with `.venv\Scripts\activate`.

Before data is built, one real-data test may be skipped. After building, the recorded verification was **14 passed**. Tests check accounting, staking limits, reward identities, observation ablation, synthetic pairing and data splits; passing tests does not establish profitability.

## Notebook workflow

| Notebook | Purpose |
|---|---|
| [01_data](notebooks/01_data.ipynb) | Fetch/check pinned archives, build prices and lagged team context |
| [02_env_baselines](notebooks/02_env_baselines.ipynb) | Independent half-Kelly parity check and baseline diagnostics |
| [03_experiments](notebooks/03_experiments.ipynb) | Main training, development comparisons, bootstrap, figures |
| [05_ablation](notebooks/05_ablation.ipynb) | Training ablations, action-frequency entropy, v2 reproduction check |
| [04_final_and_figures](notebooks/04_final_and_figures.ipynb) | Frozen-agent checks, final assessment and figure collection |

Run from the repository root or `notebooks/`, selecting the project Python environment. Data and heavy model files are not included in Git; a fresh clone must build its data and train its own checkpoints. Notebook 4 requires those saved checkpoints. Do not infer their availability from the committed CSVs.

For Notebook 3, `QUICK=True` is a small engineering check; use `QUICK=False` for the full experiment. On macOS, the fork-based worker pool previously crashed; `WORKERS=1` avoids that problem. The recorded main rerun used two spawn workers through an execution wrapper. These are execution choices, not different scientific settings.

### Data and result paths

`STAKING_DATA` and `STAKING_RESULTS` override their default repository directories. Set them **before importing `staking`**, in a fresh kernel. For the recorded main run, Notebook 4 uses:

```python
import os
from pathlib import Path

# REPO is established by the notebook setup cell.
os.environ["STAKING_RESULTS"] = str(REPO / "results" / "rerun_20261207_30epochs")
# Only now import config, experiments, etc. from staking.
```

The current trained-run directory is `results/rerun_20261207_30epochs/runs/v2/`. Notebook 5's `RERUN_RUNS` must point there for the reproduction check. Its own outputs use the standard `results/05_ablation/` directory.

Completed training cases are cached by run name. A changed training budget or source version can otherwise reuse stale results: use a distinct results root for a fresh experiment and preserve the previous output. Changing an environment variable after importing the package does not refresh cached path settings.

### Final assessment is already complete

Keep `RUN_FINAL_TEST=False` when inspecting Notebook 4. **Do not rerun the final assessment, delete its output, or bypass its guard by choosing another output directory.** The executed notebook records the authorized one-time pass; re-executing all cells with its saved `RUN_FINAL_TEST=True` will be refused by the output guard.

Both `final_test.csv` and `final_test_started_once.json` are preserved under `results/rerun_20261207_30epochs/04_final/`. Future experiments informed by those outcomes must treat 2025–26 as observed data, not a fresh unseen assessment.

## Data and limitations

The joined historical benchmark contains 10,181 priced games. The modern archive is pinned to commit `4e6d2ab76302339d1d6880cce217713877eec3d8` of [NBA-Games-Outcome](https://github.com/johnson-lee-v0/NBA-Games-Outcome). Older prices use version 4 of [NBA Betting Data on Kaggle](https://www.kaggle.com/datasets/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024). The build verifies source hashes and matches game identities/results; no missing odds are imputed.

Modern closing prices lack reliable quote-publication timestamps. Older prices additionally have unspecified bookmakers and intraday times. Conservative next-day settlement and older daily-batch ordering are research conventions, not verified executable historical trading conditions. A local single-bet risk-constrained Kelly adaptation does not guarantee season-level drawdown under overlapping wagers and estimated probabilities.

The completed final assessment confirms stronger capital preservation with full state than with per-game state, but does not establish profitable generalization or a guaranteed risk bound.

## Repository layout

```text
src/staking/                 Data builders, context, simulator, policies, agent, experiments
notebooks/                   Data, baseline, experiment, ablation and final workflows
tests/                       Core tests
data/                        Local raw/processed data (ignored)
results/05_ablation/         Committed ablation tables, figures and verification records
results/rerun_20261207_30epochs/04_final/
                             Committed one-time final-assessment outputs
report/figures/              Figures collected for the paper
```

Per-run training folders and weights remain local/ignored. Summary results, figures, source/input hashes and frozen-agent checks are committed. See the [ablation verification](results/05_ablation/verification.json), [v2 reproduction record](results/05_ablation/v2_reproduction.json), and [final verification](results/05_ablation/final_test_verification.json) for their exact scope.
