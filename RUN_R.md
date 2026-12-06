# Running the MLB prediction pipeline in R

This is the R port of the Python pipeline (`fetch_mlb.py`,
`fetch_hitters.py`, `fetch_weather.py`, `fetch_kalshi.py`,
`build_features.py`, `model.py`, `backtest.py`). It reproduces the v2
results: 115 columns / 106 model features (46 original team/pitcher/park/
weather + 60 hitter features), same September 2026 holdout and $30/day
backtest. No real money is used anywhere; the betting is hypothetical.

## Requirements

R (>= 4.0) plus only these packages — nothing else:

```r
install.packages(c("httr", "jsonlite", "dplyr", "lubridate", "xgboost"))
```

On Ubuntu/Debian:

```bash
sudo apt-get update && sudo apt-get install -y r-base
Rscript -e 'install.packages(c("httr","jsonlite","dplyr","lubridate","xgboost"),
  repos="https://cloud.r-project.org")'
```

`xgboost` needs a C++ toolchain; `r-base-dev` (or your platform's
equivalent) provides it. If the CRAN binary install of `xgboost` fails,
install from source with the toolchain present.

## Run order

```bash
cd ~/workspace/mlb-prediction   # repo root; all scripts resolve paths
                                # relative to their own file location

Rscript fetch_mlb_data.R        # MLB schedules + pitcher logs + hitter data
                                #   -> data/games.csv, data/pitcher_starts.csv
                                #   -> data/hitter_logs.csv, data/lineups.csv,
                                #      data/people.csv, data/bvp.csv
                                # Modes: all (default) | mlb | boxscores |
                                #        people | bvp
                                # (e.g. Rscript fetch_mlb_data.R bvp)
Rscript fetch_weather.R         # Open-Meteo archive -> data/weather/*.csv
Rscript fetch_kalshi.R          # Kalshi first-pitch prices
                                #   -> data/kalshi_prices.csv
Rscript build_features.R        # point-in-time features
                                #   -> data/features_train_r.csv,
                                #      data/features_sept_r.csv
Rscript model.R                 # train + predict September
                                #   -> data/sept_predictions_r.csv, model/*_r.*
Rscript backtest.R              # $30/day hypothetical strategy
                                #   -> data/bets_r.csv, data/daily_pnl_r.csv
```

Every fetch script caches raw responses under `data/` (`pitcher_logs/`,
`kalshi_markets/`, `kalshi_candles/`) and resumes instead of re-fetching.
The boxscore fetch checkpoints every 500 games and the BvP fetch every
2000 pairs, so an interrupted run resumes where it left off.

## Outputs and the `_r` suffix

The R feature/model/backtest scripts write `*_r.csv` / `*_r.json` files
(`features_train_r.csv`, `sept_predictions_r.csv`, `bets_r.csv`,
`xgb_model_r.json`, …) so the Python outputs are preserved for
comparison. Each script prints a `COMPARE` block against the Python
output when it is present (feature max-abs-diff, September metrics,
prediction correlation, backtest P&L difference).

The R fetch scripts write the canonical `data/` filenames
(`games.csv`, `hitter_logs.csv`, `kalshi_prices.csv`, …) — they
regenerate the same files the Python fetch scripts produce, so either
language's fetcher can feed either language's builder.

## Verification shortcut (no fetching)

The `data/` files are already fetched. To verify the R port end to end
without touching the network:

```bash
Rscript build_features.R   # reads data/*.csv, writes features_*_r.csv
Rscript model.R            # reads features_*_r.csv, writes sept_predictions_r.csv
Rscript backtest.R         # reads sept_predictions_r.csv + kalshi_prices.csv
```

## Leakage discipline (enforced in build_features.R)

- No September 2026 data anywhere in training or in September features:
  every trailing/state feature for September games is **frozen at the
  state after the last game of August 31, 2026**. September games never
  update state (the freeze is a recursive deep copy — R environments are
  reference objects, so a plain assignment would alias live state).
- No full-season 2026 aggregates. Season-to-date features use only games
  strictly before the target game (training) or on/before Aug 31, 2026
  (September).
- BvP history uses only seasons strictly before the target game's season
  (the vsPlayer career-total split is never stored — it would leak).
- Park factors use 2024–2025 data only.
- Rest-days features are dropped entirely (as in Python).

## Known deviations from the Python pipeline

1. **Random seed.** The Python run sets no seed, so its XGBoost
   subsample/colsample draws are unseeded. `model.R` sets seed 42 so the
   R run is reproducible. Expect small metric differences from RNG alone.
2. **Duplicated gamePks.** `games.csv` contains 8 duplicated gamePks
   (pre-existing). Both pipelines iterate them as separate rows in the
   build loop. The R boxscore fetcher dedupes them (`unique()`) when
   deciding what to fetch — the Python version would submit each duplicate
   twice on a fresh run — but the fetched files are identical and deduped
   either way.
3. **Unused pitcher cumulative sums.** `build_features.py` computes
   per-pitcher cumulative-sum columns that are never read downstream;
   `build_features.R` does not build them (identical outputs).
4. **PlayerBatState vs_hand/loc deques.** Written by the updater but never
   read by the snapshot (which derives splits from last-10 instead) — kept
   in the R port exactly as in Python.
5. **Parallelism.** Python uses thread pools; the R hitter fetches use
   `parallel::mclapply` (fork-based, base R) with a sequential fallback.
   Fetch order and outputs are unchanged.
6. **CSV quoting.** R writes `quote = FALSE, na = ""` to match Python's
   minimal quoting; `games.csv` booleans are written as `True`/`False`.
7. **Kalshi candle cache is keyed by (market, first-pitch window), not by
   market alone.** Two September games can share one Kalshi market (a
   suspended game listed twice in the MLB schedule — gamePks 824784/824785
   share `KXMLBGAME-26SEP231835TORBAL`, first pitches 5h apart;
   823489/823491 share `KXMLBGAME-26SEP251905BALNYY`). Python's
   ticker-only cache plus its concurrent fetch happened to give each game
   its own window's candles in the original run, but a sequential re-run
   against that cache serves one game's window to the other (wrong price
   for one game: 0.54/301-min-stale for 824784, or −300 min for 824785).
   The R fetcher stores fresh fetches under `{ticker}_{first_pitch_ts}.json`
   and reuses a legacy per-ticker file only when its candles actually cover
   the requested window (last candle within 2 min of first pitch). With the
   original cache in place, the R fetch reproduces Python's
   `kalshi_prices.csv` exactly (0 diffs, all 359 rows).
8. **UTF-8 locale.** The container default locale is POSIX/C, under which R
   escapes accented player names as `<U+00E9>` when writing CSVs.
   `fetch_mlb_data.R` forces `LC_CTYPE=C.utf8` so `games.csv`/`people.csv`
   carry real UTF-8 (José, Jesús, López, …) exactly like the Python files.
