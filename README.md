# Predicting MLB Game Outcomes — September 2026

A machine-learning project that predicts the winner of MLB regular-season games
in the last month of the 2026 season (September 1–27, 2026; postseason excluded),
compares those probabilities to Kalshi prediction-market prices at first pitch,
and backtests a hypothetical $30/day betting strategy. **No real money is used
anywhere — the betting is entirely hypothetical.**

## What it does

1. **Fetches game data** from the free MLB Stats API (no key): schedules, scores,
   probable starting pitchers, ballparks, each starter's game logs, plus
   hitter-level data — per-game batting lines, starting lineups, player
   handedness, and batter-vs-pitcher history.
2. **Builds point-in-time features** — team form (last-10 win %, run differential,
   bullpen proxy), starting-pitcher trailing stats (ERA/WHIP/K-9 over last 5 starts),
   ballpark factor, weather at first pitch (temperature, wind, precipitation
   from the Open-Meteo archive), and hitter features: team trailing batting,
   lineup aggregates (last-10, last-30-day, season-to-date, top/bottom of order),
   platoon splits, home/away splits, and lineup-vs-starting-pitcher history.
3. **Trains a gradient-boosting classifier** (XGBoost) to output the home team's
   win probability. Trained on 2024–2025 plus April–August 2026; September 2026 is
   a pure out-of-sample holdout.
4. **Pulls Kalshi market prices** at first pitch from the public Kalshi API
   (`KXMLBGAME` series, 1-minute historical candlesticks) and converts them to
   market-implied probabilities.
5. **Backtests a $30/day strategy**: each day's pool is split across positive-edge
   bets (model probability minus market-implied probability) in proportion to edge
   size. A YES contract costs the market price and pays $1 if the team wins.
   The v3 tightening (§5 of `REPORT.md`) tests edge thresholds, Kelly sizing,
   Kalshi's actual taker fees, and cross-fitted calibration — the recommended
   rule is proportional allocation with a 3-point edge threshold, net of fees.
6. **Reports** the hypothetical profit/loss in [`REPORT.md`](REPORT.md), with the
   per-game predictions, market prices and bets in [`predictions_v2.csv`](predictions_v2.csv)
   (`predictions.csv` is the earlier v1 record, without hitter data).

The whole pipeline exists in **Python and in R** (see `RUN_R.md`); the R port
reproduces the v2 results within modeling randomness.

## Leakage discipline

This is the part that matters most for honest results:

- **No September 2026 data anywhere in training or in September features.**
  For September games, every trailing/state feature is **frozen at the state
  after the last game of August 31, 2026**. September games never update the
  feature state, so a September game's prediction cannot see any September result.
- **No full-season 2026 aggregates as features.** Season-to-date features are
  computed only from games strictly before the target game (training games) or
  on/before August 31, 2026 (September games).
- Training-game features are point-in-time: the chronological pass snapshots a
  game's features from state built only from earlier games, then updates state.
- Park factors use 2024–2025 data only.
- Rest-days features were dropped entirely: for a September game they would
  require September dates, and frozen values would be stale and misleading.
- Batter-vs-pitcher history uses only seasons strictly before the target game's
  season (the vsPlayer career-total split is never stored — it would leak).
- Weather at first pitch and day/night are properties of the game itself, so
  they are used as-is.

## How to run

**Python:**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python fetch_mlb.py      # schedules + pitcher game logs  -> data/games.csv, data/pitcher_starts.csv
python fetch_hitters.py  # boxscores/people/BvP          -> data/hitter_logs.csv, data/lineups.csv, data/people.csv, data/bvp.csv
python fetch_weather.py  # Open-Meteo archive per ballpark -> data/weather/*.csv
python fetch_kalshi.py   # Kalshi first-pitch prices      -> data/kalshi_prices.csv
python build_features.py # point-in-time features         -> data/features_train.csv, data/features_sept.csv
python model.py          # train + predict September      -> data/sept_predictions.csv, model/
python backtest.py       # $30/day hypothetical strategy  -> data/bets.csv, data/daily_pnl.csv
python backtest_v3.py    # strategy variants (thresholds, Kelly, fees, calibration)
                         # -> data/strategy_comparison_py.csv, data/bets_v3.csv, data/daily_pnl_v3.csv
```

**R** (see [`RUN_R.md`](RUN_R.md) for details; needs R ≥ 4.0 plus
httr, jsonlite, dplyr, lubridate, xgboost — see `requirements_R.txt`):

```bash
Rscript fetch_mlb_data.R  # MLB + hitter data (modes: all | mlb | boxscores | people | bvp)
Rscript fetch_weather.R
Rscript fetch_kalshi.R
Rscript build_features.R  # -> data/features_train_r.csv, data/features_sept_r.csv
Rscript model.R           # -> data/sept_predictions_r.csv, model/*_r.*
Rscript backtest.R        # -> data/bets_r.csv, data/daily_pnl_r.csv
Rscript backtest_v3.R     # strategy variants -> data/strategy_comparison_r.csv,
                          #   data/bets_v3_r.csv, data/daily_pnl_v3_r.csv
```

The fetch scripts cache raw API responses under `data/` (`pitcher_logs/`,
`kalshi_candles/`), so re-runs resume instead of re-fetching everything.

## Repo layout

| Path | What it is |
|---|---|
| `fetch_mlb.py` / `fetch_mlb_data.R` | MLB Stats API fetch (schedules, pitcher game logs; the R script also pulls hitter data) |
| `fetch_hitters.py` | MLB boxscores, people, batter-vs-pitcher history |
| `fetch_weather.py` / `fetch_weather.R` | Open-Meteo archive fetch (hourly weather per ballpark) |
| `fetch_kalshi.py` / `fetch_kalshi.R` | Kalshi API fetch (events, markets, first-pitch prices) |
| `build_features.py` / `build_features.R` | Point-in-time feature builder, 115 columns (leakage discipline lives here) |
| `model.py` / `model.R` | XGBoost training, August validation, September holdout |
| `backtest.py` / `backtest.R` | Hypothetical $30/day betting simulation |
| `backtest_v3.py` / `backtest_v3.R` | Strategy testing: edge thresholds, Kelly sizing, Kalshi taker fees, calibration (`strategy_comparison_*.csv`, `bets_v3*.csv`) |
| `RUN_R.md` | How to run the R pipeline and how it was verified against Python |
| `requirements.txt` / `requirements_R.txt` | Python / R dependencies |
| `REPORT.md` | Full write-up: methodology, results, P&L, caveats |
| `predictions.csv` / `predictions_v2.csv` | Per-game predictions, Kalshi prices, bets and P&L (v1 / v2 — v2 is current) |
| `model/` | Trained models, metrics, feature importances (`*_r.*` are the R run's) |
| `data/` | Fetched/cached data (generated by the fetch scripts; not committed) |

## Results (September 2026 holdout, 360 games)

| | v1 (no hitter data) | **v2 (hitter data)** | Kalshi first-pitch |
|---|---|---|---|
| Log loss | 0.6740 | **0.6623** | 0.6628 |
| Brier | 0.2406 | **0.2351** | 0.2353 |
| Accuracy | 0.5806 | **0.5861** | 0.5850 |
| Backtest P&L | +$12.04 (+1.5% ROI) | **+$94.70 (+11.7% ROI)** | — |

See [`REPORT.md`](REPORT.md) for the full numbers. Headline: hitter features
moved the model from clearly trailing the market to essentially tying it, and the
hypothetical strategy went from +1.5% to +11.7% ROI — but at ~1.4 standard
errors from zero, that is encouraging rather than proven. The R port reproduces
v2 within modeling randomness (log loss 0.6656, backtest +$105.23).

The v3 tightening (§5 of `REPORT.md`) adds Kalshi's actual taker fees
(~$30–34/month, the single biggest drag) and tests 49 Python + 38 R rule
variants. The recommended rule — proportional allocation, 3-point edge threshold,
net of fees — nets **+$77.97 (Python) / +$106.21 (R)** after fees, vs a
fee-adjusted v2 baseline of +$61.04 / +$71.14. The per-harness optima (Python
calibrated t3, +$106.97; R raw t5, +$126.83) do not replicate across
implementations, and nothing clears z = 2 net of fees — so the gain is plausibly
noise.
