# VN Cross-Sectional Ranking: Backtest Toolkit

A modular Python toolkit for building and backtesting **Top-K cross-sectional ranking strategies** on Vietnamese stocks. Plug in a ranking model and an optional market-level entry filter, run a walk-forward evaluation, simulate the portfolio with Vietnam-specific trading rules, and test whether differences are statistically meaningful. The same pipeline can publish a daily paper-trading signal.

[![Live App](https://img.shields.io/badge/Live%20App-Cloudflare%20Pages-F38020?style=for-the-badge&logo=cloudflare&logoColor=white)](https://cross-sectional-rank-vn.pages.dev/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: GPL v3.0](https://img.shields.io/badge/License-GPLv3-blue.svg?style=for-the-badge)](https://www.gnu.org/licenses/gpl-3.0)

> **Disclaimer.** For research and education only, not financial advice. Backtests are historical simulations and do not guarantee future results.

> **Public code snapshot.** This repository contains the code only. The raw market data and the live daily pipeline (data collection, retraining, signal generation) run from a private companion repository. GitHub Actions here are disabled, and the notebooks read datasets hosted on Kaggle that are not included. To run the toolkit, collect your own data with `src/data_collect.py` (step 1 below).

## What it does

```
 data ─► features ─► walk-forward ranking ─► entry filter ─► portfolio simulation ─► evaluation & tests
```

| Stage | What you get | Module |
|---|---|---|
| Data | OHLCV and VNINDEX download via `vnstock` (v6, FHSC source), with data-quality flags instead of dropping or filling rows | `src/data_collect.py` |
| Features | 53 candidate features (27 of them WorldQuant-style alphas), market regime columns, forward-return targets, masking of rows near flagged data. All look-ahead-safe | `src/features.py`, `src/alpha_mining.py` |
| Ranking | Walk-forward CV (rolling or expanding) with swappable models: XGBoost LambdaRank, XGBoost MSE, Lasso, LSTM, AlphaForge combiner | `src/models.py` |
| Entry filter | Composable exposure filters evaluated on market columns | `src/simulation.py` |
| Simulation | Day-by-day Top-K portfolio with fees, tax, settlement lag, lot sizes, retried exits and delisting write-offs | `src/simulation.py` |
| Evaluation | IC, NDCG, precision@k, CAGR, Sharpe, Sortino, Calmar, drawdown, equity curves | `src/evaluation.py` |
| Significance | Block bootstrap and permutation tests, Holm correction, Sharpe-difference test | `src/significance_test.py` |
| Tuning | Seed-ensembled selection of the LambdaRank pair count, with a statistical "plateau" rule | `src/tuning.py` |
| Live signal | Daily Top-20 ranking from a Kaggle run, shown on a small website | `src/inference.py`, `kaggle_kernel/` |

Every feature at date *T* uses only data up to the close of *T-1*, and all feature selection inside a fold is fitted on that fold's training window only.

> **Not recommended: gplearn factor mining.** The repo still contains gplearn code (`walk_forward_cv(use_gp=True)`, `mine_gp_factors`, `add_and_filter_alphas`, `rank_ic_fitness`). It is kept for reference only. Neither production (`kernel.py`) nor any default path uses it. Please do not use it for results you intend to trust:
>
> - **Selection bias.** `SymbolicTransformer` searches ~20,000 candidate expressions (20 generations × 1,000 programs) and keeps the best few by *in-sample* fitness. That is a massive multiple-testing search, and the survivors are the ones that happened to fit the initial window best.
> - **Fitted once.** Factors are mined a single time on the initial training window and never refit. Later folds therefore use an increasingly stale factor set, and the strategy as live-run (no GP step) cannot reproduce backtests that used it.
> - **Optimistic early folds.** Inside the window GP was fitted on, the GP factors look far better than they ever will out of sample. XGBoost (and the AlphaForge rolling IC) learns to over-trust them in fold 1 and the folds right after.
> - **Mismatched objective.** GP maximises *pooled Pearson* correlation on raw, unnormalised features, while the models are scored on per-date rank ordering. Overlapping 21-day labels and row-level `max_samples` subsampling also make any "out-of-bag" fitness not truly out-of-sample.
> - **Pruning does not see them.** `GP_Alpha_*` columns belong to no `FEATURE_GROUPS` group, so `corr_prune` treats each as a singleton and never prunes them against each other, even though they are typically highly correlated.
>
> Details and the remaining gplearn issues are in [MODULES.md](MODULES.md#gplearn-factor-mining-not-recommended).

## Installation

> **You need your own data-provider credentials.** The data module no longer reads a public endpoint. `src/data_collect.py` fetches through `vnstock` v6 and needs an API key and secret issued to you by the provider: `FHSC_API_KEY` and `FHSC_API_SECRET` for the main source, and `DNSE_API_KEY` and `DNSE_API_SECRET` only for the optional DNSE cross-check. Set them as environment variables when you run it locally, and as GitHub Actions secrets for `daily_update.yml`. Reading the private Hugging Face dataset also needs `HF_TOKEN`.
>
> **A missing or invalid key does not stop the run.** The collector logs `✗ <symbol> error` for each symbol, skips it, leaves the file unchanged and ends with `changed=false`, so the workflow can finish green having fetched nothing. Check the log for `✓` lines, not just the run status.
>
> Everything downstream of the data (features, models, simulation, evaluation) needs no credentials. To use the toolkit without a vendor account, supply your own parquet with the columns `Symbol`, `date`, `open`, `high`, `low`, `close`, `volume`; `close_raw`, `source` and the `f_*` flags are optional.

```bash
git clone https://github.com/phamhuyphong-quant/Top-K-21-Day-Rebalance.git
cd Top-K-21-Day-Rebalance
pip install -r requirements-dev.txt     # full toolkit (torch, gplearn, statsmodels, ...)
```

`vnstock` (v6) comes from the `https://vnstocks.com/api/packages` index (set in `requirements-dev.txt`; the daily workflow runs `pip install -U --extra-index-url https://vnstocks.com/api/packages vnstock`). Fetching needs the FHSC credentials in the environment (`FHSC_API_KEY`, `FHSC_API_SECRET`). `BASE_MODEL_PARAMS` sets no `device`, so XGBoost trains on CPU, which is what the daily Kaggle kernel uses (GPU off); add `'device': 'cuda'` only for GPU experiments. `gplearn` is only *used* by the discouraged GP path, but `src/models.py` imports it (and `torch`) at module level, and `src/inference.py` imports from `src/models.py`. So the production signal path still needs `gplearn` and `torch` installed, even though it never runs GP (the Kaggle kernel installs `gplearn` itself and takes `torch` from the Kaggle image).

## Pipeline walkthrough

### 1. Data: `src/data_collect.py`

```python
from src.data_collect import get_tags, update_market_data, fetch_indicator_data

update_market_data("market_data.parquet", get_tags(), start_date="2016-01-01", source="fhsc")
fetch_indicator_data("VNINDEX", "2016-01-01", "vnindex_data.parquet", source="fhsc")
```

This step needs your vendor API credentials (see [Installation](#installation)).

`get_tags()` returns a built-in ticker list (about 300 names); `get_tags(fetching=True)` pulls the live `VNALL` members. Up-to-date symbols are skipped; the others are fully re-fetched and merged by `(date, Symbol)`. Always pass `source` explicitly when calling from code (the function default is `"dnse"`; the script's default is `fhsc`).

- **FHSC is the primary source.** It owns `market_data.parquet`; other sources write `market_data_<source>.parquet`.
- **Nothing is dropped or forward-filled.** Suspicious rows get flags (`f_nan`, `f_bad_ohlc`, `f_zero_vol`, `f_big_move`, `f_dup`, `f_any`), and `build_features` masks rows near them.
- **Prices are back-adjusted, volume is raw.** `close_raw` keeps the unadjusted close as first seen, and `build_features` uses it to rescale volume so that `close * volume` is the real traded value.
- **History starts in January 2017.** The 2016 rows of the old unadjusted vnstock5 file were removed in a one-time migration (`migrate_hf.py`); the collector refuses to run on a file without `close_raw`.
- **Cross-check against DNSE (optional, local).** DNSE timed out from GitHub runners, so it is not collected in CI. Run `VNSTOCK_SOURCE=dnse python src/data_collect.py`, then `python src/check_sources.py`, which fails when the two sources disagree on more than 10% of symbols on the latest common date.

Details and caveats: [MODULES.md](MODULES.md#data_collectpy).

### 2. Features and targets: `src/features.py`

```python
from src.features import build_features

df_train  = build_features(df_raw, adtv_limit=2_500_000)                         # with targets
df_latest = build_features(df_raw, adtv_limit=2_500_000, generate_target=False)  # keeps today
```

- Feature families (all in `config.candidate_features`): returns (5), volatility (6), SMA/EMA distance (10), volume (4), RSI, and 27 `WQ_Alpha_*` columns.
- Computed but disabled in `config.py`: structural features (`turnover_12m`, `limit_bias_60d`, `amihud_illiquidity`), `WQ_Alpha_201/202`, and `dist_52w_high` / `log_ret_skip1m` (`price_structure` is not called at all).
- Market columns: `regime_bucket_monthly` (dispersion quartile, `Q1` lowest), `market1m_ema21`, `market3m_ema63`, breadth.
- Label: `target_magnitude`, the next 21-day log return over trailing volatility, min-max scaled to 0–100 per date.
- `adtv_limit` flags illiquid rows: excluded from cross-sectional statistics, removed once at the end. ADTV is `close * volume` after the volume rescale, i.e. the real traded value.
- Data-quality mask: a row is dropped if a flagged bar lies in the previous 22 rows of its symbol (and the next 21 when targets are built). A symbol with a flagged bar in its last 22 rows is therefore left out of the live ranking.

### 3. Walk-forward ranking: `src/models.py`

```python
from src.models import walk_forward_cv
from config import candidate_features, BASE_MODEL_PARAMS

df_pred, fold_ndcg = walk_forward_cv(
    df_train, candidate_features,
    model="xgboost_ndcg",        # xgboost_mse | linear | lstm_mse | alphaforge
    model_params=BASE_MODEL_PARAMS,
    window_mode="rolling",       # or "expanding"
    initial_train_dates=756, train_percent=0.8, gap_dates=21,
    corr_prune=True,             # optional: icir_filter=True
)
```

- Window lengths are counts of trading dates. `RollingWindow` and `ExpandingWindow` are `WindowPolicy` classes, so new window schemes are one subclass.
- `gap_dates` separates train and test to avoid target overlap.
- Optional per-fold feature selection: `icir_filter` (|IC IR| threshold) and `corr_prune` (drop correlated features inside a `FEATURE_GROUPS` group).
- `model="alphaforge"` ignores `features`, `icir_filter` and `corr_prune`. It combines every `WQ_Alpha_*` column found in the frame, using rolling RankIC/ICIR gating and a Ridge fit (tunable via `alphaforge_kwargs`).
- Leave `use_gp=False` (the default); see the gplearn note above.
- Output `df_pred` holds every test row with `pred_score`; `fold_ndcg` has one NDCG per fold.
- To add a model: write `predict_<name>(fold, features, params)` returning the test frame with `pred_score`, and register it in `MODEL_REGISTRY`.

### 4. Simulation and entry filters: `src/simulation.py`

```python
from src.simulation import build_data_engines, OrderManager, FilterGroup, StepFilter

raw_e, pred_e, cond_e = build_data_engines(df_prices, df_pred, df_pred)

p1 = FilterGroup(
    condition="market1m_ema21-market3m_ema63<0 and regime_bucket_monthly=='Q1'",
    transformations=[StepFilter(0)],          # 0 = no new buys while the condition holds
)
om = OrderManager(initial=500_000, topk=20, df_raw=raw_e, df_predict=pred_e,
                  df_condition=cond_e, regime_filter=p1,
                  price_unit=1.0)                 # 1000.0 if `close` is in thousand VND
om.run_strategy(allocation_strategy="equal")  # or "rank_weighted"
history = pd.DataFrame(om.portfolio.history, columns=["date", "total_value"])
```

| Component | Role |
|---|---|
| `DataEngine`, `build_data_engines` | Aligned, cursor-based data access with date-set checks (no look-ahead) |
| `Portfolio` | Cash and positions, 0.1% fee per side, 0.1% sell tax, 3-day settlement lag; a position whose symbol has no more price data is written off at zero |
| `OrderManager` | Rebalances into the top-`topk` by `pred_score` in 100-share lots. Sell day: trim overweights and sell names that dropped out, retrying exits daily. Buy day: once the sale cash has settled (at least 3 days later), re-score and buy, with orders sized from the previous close, capped by cash reserved at the ceiling price and filled at that day's close. The next sell day is 21 days after the buy |
| `StepFilter`, `RampFilter`, `FilterGroup` | Exposure multipliers; a `FilterGroup` applies its transformations when its condition string is true |
| `NullHypothesisTest` | Same engine with random picks, for Monte Carlo baselines |

The filter multiplier scales the buy shortfall on the buy day. Buy orders mimic an evening order filled at the next ATC close: shares are sized from the T-1 close and NAV, buying power is checked at the ceiling price, and cash is debited at the T close (details in [MODULES.md](MODULES.md)). Set `price_unit=1000.0` if `close` is in thousand VND, since the ceiling price depends on it. A full cycle therefore lasts at least 24 trading days, and each basket is held 21 days, matching the 21-day label. The ceiling price is only used to reserve cash and is not validated. No slippage is modelled and ATC orders are assumed to fill in full.

### 5. Evaluation: `src/evaluation.py`

```python
import src.evaluation as ev

ev.print_performance_report(history, rf_annual=0.045)   # return, CAGR, Sharpe, Sortino, MDD, Calmar
ev.compute_model_ic(df_pred)                            # per-date Spearman IC
ev.plot_equity_curves(history_a, history_b, labels=["A", "B"])
```

Also available: feature IC/IR plots, win rate of top quantile, return by predicted quintile, feature importances.

### 6. Significance tests: `src/significance_test.py`

```python
from src.significance_test import run_analysis, sharpe_diff_block_bootstrap

dfs = {"ndcg": df_a, "mse": df_b}          # each needs date, pred_score, target_magnitude
run_analysis(dfs, base_model="ndcg", mode="both", k=20, block=21)
sharpe_diff_block_bootstrap(history_a, history_b, block=21)
```

Compares a base model against others and each model against its universe, using block resampling (forward returns overlap across days), Holm correction, autocorrelation diagnostics and offset-sensitivity checks.

### 7. Hyperparameter selection: `src/tuning.py`

```python
from src.tuning import select_lambda
from config import candidate_features, BASE_MODEL_PARAMS

res = select_lambda(
    df_train, candidate_features, BASE_MODEL_PARAMS,
    lambda_pairs=[10, 25, 40, 50, 75, 100], seeds=range(8), k=10,
    initial_capital=50_000_000, price_unit=1.0, save_prefix="lambda_select",
)
res["plateau"], res["choice"]
```

Tunes `lambdarank_num_pair_per_sample` (the "lambda" in the names is the LambdaRank pair count, not a regularisation strength). For each candidate value it trains one XGBoost LambdaRank per seed in an expanding walk-forward, rank-averages the seeds into a single ensemble, and measures top-k average target, IC, ICIR, top-k excess return and a simulated portfolio. Candidates are ranked by their average rank across `rank_metrics`; each is then tested against the best one on the daily top-k `target_magnitude` (block permutation, Holm correction). Every value that is not significantly worse than the best forms the **plateau**, and the suggested choice is the middle of it, which favours a stable region over a lucky peak.

- Cost is `len(lambda_pairs) × len(seeds)` full walk-forward runs (48 in the example), so run it offline.
- `lambda_pairs` must be integers. The walk-forward setup (expanding window, 756-date initial train, 80% ratio, `corr_prune=True`) is fixed inside the function.
- The result is not written back anywhere: update `BASE_MODEL_PARAMS` in `config.py` by hand if you adopt a new value.
- Research tooling only: neither `inference.py` nor `kernel.py` imports it.

### 8. Live signal: `src/inference.py`

```python
from src.inference import generate_paper_trade_signals

buy, hold, sell, gone, ranked = generate_paper_trade_signals(
    df=train_plus_latest_row, current_portfolio=[], features=candidate_features,
    buy_n=20, trend_filter_col=None, target_col="target_magnitude", corr_prune=True,
)
```

Retrains an XGBoost ranker on the latest 735 labelled trading dates and ranks today's stocks. `kaggle_kernel/kernel.py` wraps this daily with the entry-filter check and uploads `today_signals.parquet` to Hugging Face; a small website (section 9) displays it. The live path does not use gplearn.

### 9. Website

The daily signal is shown on a small public page hosted on Cloudflare Pages: [cross-sectional-rank-vn.pages.dev](https://cross-sectional-rank-vn.pages.dev/). Its source is deployed from the private companion repository and is not part of this snapshot. In short, a serverless function reads `today_signals.parquet` from a private Hugging Face dataset (the access token is stored as a Cloudflare secret, never in the browser), caches it for about an hour, and renders either a "hold all cash" notice or the Top-20 table.

To run your own, any static or serverless host works. The page needs only the columns `Symbol`, `rank`, `signal_date` and `filter_active` from `today_signals.parquet`.

## Configuration: `config.py`

`candidate_features` (53 names), `FEATURE_GROUPS` (pruning groups), `BASE_MODEL_PARAMS` (XGBoost LambdaRank defaults), `usedSymbols` (280-ticker universe for live runs), `groups_to_features()`.

## Repository layout

```
config.py
src/            data_collect · features · alpha_mining · models · simulation
                evaluation · significance_test · tuning · inference · deep_combiner
kaggle_kernel/  daily production run
notebooks/      significance-test notebook; research notebooks and paper in "NTH RESEARCH/"
.github/workflows/  daily_update · precompute_model
MODULES.md      per-module function reference
```

## Automation (disabled in this repo)

The workflows are kept for documentation. They reference a `data-storage` branch and secrets that exist only in the private companion repo, and `kaggle_kernel/kernel.py` clones that private repo, so none of this runs from the public snapshot.

| Workflow | Trigger | What it does in the private repo |
|---|---|---|
| `daily_update.yml` | Manual | Install `vnstock` v6, collect FHSC data into the Hugging Face dataset (pull, update, push), then trigger the next workflow only if something changed. DNSE is not collected here |
| `precompute_model.yml` | Manual or after data update | Push `kernel.py` to Kaggle (CPU only, internet on) and wait for it to finish |

GitHub Actions secrets: `KAGGLE_USERNAME`, `KAGGLE_KEY`, `HF_TOKEN` (write-scoped), `GH_PAT` (used by the kernel to clone the repo), `FHSC_API_KEY`, `FHSC_API_SECRET` (your data-vendor credentials, required: without them the collection step fetches nothing, yet can still finish green). Market data is stored in the Hugging Face dataset `PhongHPham/vn_cross_sectional_ranking_data_storage`, not in the repo. `precompute_model.yml` replaces the `__HF_TOKEN__` and `__GH_PAT__` placeholders in `kaggle_kernel/kernel.py` with these secrets before pushing it to Kaggle; the kernel aborts with "Secrets were not injected" if a placeholder is still present. Never commit `kernel.py` with real tokens filled in. The workflow pins the Kaggle CLI (`kaggle==1.7.4.5`) and installs `six` explicitly, because newer unpinned releases failed at import on the GitHub runner.

## Data and simulation notes

Results produced before the FHSC migration used the old vnstock5 data, which was unadjusted for corporate actions (for example, one-day drops of 15-33% on stock-dividend ex-dates) and included 2016. They are not comparable with the current dataset; rerun backtests before quoting numbers.

The same applies to results from the earlier simulator, which rebalanced on a fixed 21-day calendar, reused the sell-day basket for buying, tried each exit once and kept delisted positions at their last price. Backtests, tuning runs and Monte Carlo baselines from that version should be rerun.

## Research background

The project grew out of a research paper (Vietnamese) in `notebooks/NTH RESEARCH/`, which evaluates this pipeline's models and entry filters. Details live there; this repo is the tooling.

## Author and license

**Phong Phạm Huy**: [LinkedIn](https://www.linkedin.com/in/phong-ph%E1%BA%A1m-huy-b64331377) · [GitHub](https://github.com/phamhuyphong-quant)

GPL v3.0, see [LICENSE](LICENSE). Built on `vnstock`, XGBoost, scikit-learn, PyTorch, AlphaForge (arXiv:2406.18394) and Kakushadze's *101 Formulaic Alphas*. `gplearn` (GPL v3) is only used by the discouraged GP path.