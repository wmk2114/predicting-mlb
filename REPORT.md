# MLB Game Prediction vs Kalshi — September 2026: Report

**Question:** can a machine-learning model built only from pre-September information
find an edge against Kalshi's MLB game markets at first pitch — and what would a
hypothetical $30/day strategy have earned in September 2026?

**Short answer:** the model beat naive baselines but not the market. The strategy
finished **+$12.04 on $810.04 staked (+1.5% ROI)** over 27 days — a result
indistinguishable from zero (standard error ≈ $78). The largest apparent edges
were the worst bets. No real money was used anywhere in this project.

---

## 1. Data

| Source | What was fetched | Coverage |
|---|---|---|
| MLB Stats API (`statsapi.mlb.com`, free, no key) | Regular-season schedules, scores, venues, probable pitchers | 7,285 games, 2024-03-20 → 2026-09-27 (2,428/yr) |
| MLB Stats API, pitcher game logs | Per-start lines (IP, ER, H, BB, SO) for every probable pitcher | 616 pitchers, 1,112 pitcher-seasons, 14,572 starts |
| Open-Meteo Archive API (free, no key) | Hourly temperature, precipitation, wind speed/direction at first pitch | 41 ballparks (30 current + former/special-event parks) |
| Kalshi public Trade API (`api.elections.kalshi.com`, no auth) | `KXMLBGAME` events, markets, 1-minute historical candlesticks | 359 of 360 September games priced (99.7%) |

September 2026 (regular season only, Sep 1–27; postseason excluded) contains
**360 games**. The single game without a Kalshi market is Sep 27, Cubs @ Red Sox
(game 824705), listed at Tropicana Field — a relocated game for which no Kalshi
event could be matched. It was excluded from betting, not from model evaluation.

### Kalshi prices at first pitch

For each game, both teams' YES markets were priced from 1-minute candlesticks
over [first pitch − 3h, first pitch], taking the last candle ending at or before
the scheduled first pitch (MLB `gameDate`, UTC). Price = trade close if a trade
occurred in that minute, else the previous trade price, else the bid/ask midpoint.

- 358 of 359 home prices came from an actual trade close; 1 from a previous trade.
- **Median time of the price before first pitch: 0 minutes (max 1 minute)** — the
  prices are effectively exactly at first pitch.
- Mean home + away price = 1.011, i.e. Kalshi's overround is only ~1.1%.
- All September markets settled before Kalshi's historical cutoff
  (2026-10-06T00:00:00Z), so candlesticks came from the `/historical/` endpoints.
  (Two API quirks found while probing: the live `/markets` endpoint returns an
  empty list for settled events older than the live window — those must be fetched
  from `/historical/markets` — and the candlestick path is
  `/historical/markets/{ticker}/candlesticks`, not `/markets/{ticker}/candlesticks`.)

Market-implied probability = price in dollars (a 57¢ YES contract implies 57%).

## 2. Leakage discipline

This is the part of the project most likely to flatter the model if done wrong,
so the rules were strict and are enforced in `build_features.py`:

1. **No September 2026 data anywhere in training or in September features.**
   For September games, every trailing/state feature is **frozen at the state
   after the last game of August 31, 2026**. September games never update the
   feature state, so no September result can leak into any September prediction.
2. **No full-season 2026 aggregates as features.** Season-to-date features use
   only games strictly before the target game (training games) or on/before
   August 31, 2026 (September games).
3. Training-game features are point-in-time: a chronological pass snapshots each
   game's features from state built only from earlier games, then updates state.
4. Park factors use 2024–2025 data only (league runs/game 8.84).
5. **Rest-days features were dropped entirely.** For a September game they would
   require September dates, and frozen values would be stale and misleading.
6. Weather at first pitch and day/night are properties of the game itself, so
   they are used as-is. Missing starting pitchers (openers/bullpen games: 4.4%
   of training games, 4.0% of September games) get league-average starter stats
   plus a missing-indicator flag.

## 3. Features and model

**Target:** home team wins (1/0). **Model:** XGBoost classifier, 46 features.

| Feature group | Examples |
|---|---|
| Team form (trailing 10, point-in-time) | win %, run differential/game, runs scored/allowed per game, bullpen runs allowed per game (proxy: team runs allowed minus starter's earned runs) |
| Team season-to-date (strictly before the game) | win %, run differential/game, home/road win % |
| Starting pitcher (trailing 5 starts + season-to-date) | ERA, WHIP, K/9, innings per start |
| Context | park factor (2024–25), temperature, precipitation, wind speed/direction, night game, day of week, interleague, division game, current streak |

Training set: 6,925 games (2024 + 2025 + 2026-04-01 → 2026-08-31).
Hyperparameters were set by early stopping on an August 2026 validation slice
(train ≤ Jul 2026, validate Aug 2026; best iteration 68 trees, depth 3,
learning rate 0.04), then the final model was refit on all pre-September data.

### Model performance

| Metric | August 2026 validation (n=416) | September 2026 holdout (n=360) | September baselines |
|---|---|---|---|
| Log loss | 0.6805 | **0.6740** | 0.6909 (constant base rate) |
| Brier score | 0.2437 | **0.2406** | 0.2489 (constant base rate) |
| Accuracy | 0.5673 | **0.5806** | 0.5333 (always pick home) |

The model beats naive baselines, which is the expected result for a competent
model — but the margins are small, as they always are in baseball: the home team
won 53.3% of September games, and the model's predicted probabilities are
compressed (mostly 0.44–0.63), reflecting how little signal there is in a single
game.

**Calibration** (September, deciles of predicted home-win probability) is roughly
right — e.g. the top decile averaged a 0.625 prediction against a 0.750 actual
rate, and the bottom decile 0.445 against 0.361 — but with only 36 games per bin
the noise (±0.08) swamps any conclusion.

**The market is better than the model.** On the same 359 games with both a model
probability and a Kalshi price:

| | Log loss | Brier | Accuracy |
|---|---|---|---|
| Model | 0.6741 | 0.2406 | 0.5794 |
| **Kalshi first-pitch price** | **0.6628** | **0.2353** | **0.5850** |

Kalshi's prices are also well calibrated in aggregate (mean home price 0.537 vs
actual home win rate 0.535), and the model and the market pick the same favorite
82% of the time. The market aggregates far more information than this model —
lineups, injuries, weather forecasts, sharp money — so this gap is expected.

Most important features by gain: season run differential (home and away), season
win %, starter WHIP over the last 5 starts, division-game flag, starter season
ERA. Weather features contributed little, which matches the prior that weather
moves run totals far more than win probability.

## 4. Hypothetical betting strategy

**Rules.** Each day starts with a fresh **$30** pool; unspent money does not roll
over. For each game, edge = model probability − market-implied probability for
that team's YES contract. Only positive edges are bet. The day's $30 is split
across that day's positive-edge bets in proportion to edge size
(stake = $30 × edge / Σedges). A YES contract costs the market price and pays
$1 if the team wins. No fees, no slippage, no limits, no hedging, no real money.

**Headline result: +$12.04 on $810.04 staked — ROI +1.5%.**

| | |
|---|---|
| Days | 27 (all had at least one bet) |
| Bets placed | 338 (165 home, 173 away) |
| Total staked | $810.04 (≈ $30/day) |
| Total hypothetical P&L | **+$12.04** |
| ROI on staked | **+1.5%** |
| Bet win rate | 41.4% (mean market price of bets: 43.5%) |
| Mean edge of bets placed | 4.7 points |
| Winning days / losing days | 11 / 16 |
| Best day | Sep 10: +$37.80 (5 games, 4 bets) |
| Worst day | Sep 17: −$24.99 |
| Peak cumulative | +$63.36 (after Sep 16) |
| Max drawdown from peak | −$71.09 (to −$7.73 after Sep 20) |

**This is not evidence of an edge.** The per-bet P&L has a standard deviation of
$4.23, so the standard error on the $12.04 total is about **$78** — the result is
0.15 standard errors from zero. A strategy with no edge at all would produce a
result at least this good roughly 44% of the time.

The pattern of *where* the money came from is the tell. Bets with an apparent
edge above 10 points (27 bets) **lost $32.43**; bets with an edge of 5 points or
less (202 bets) made $9.90. The model's probabilities are compressed relative to
the market, so its largest "edges" are mostly on longshots the model overrates —
the classic signature of miscalibration, not mispricing. The overall profit is
concentrated in a handful of large-stake wins (e.g. Houston on Sep 10 at 37¢,
$20.80 staked, +$35.41) rather than a systematic advantage.

### Daily P&L

| Date | Games | Bets | Staked | P&L | | Date | Games | Bets | Staked | P&L |
|---|---|---|---|---|---|---|---|---|---|---|
| Sep 1 | 15 | 15 | $30.00 | −$10.52 | | Sep 15 | 15 | 15 | $30.00 | +$4.92 |
| Sep 2 | 15 | 14 | $30.00 | +$14.13 | | Sep 16 | 15 | 15 | $30.00 | +$23.44 |
| Sep 3 | 9 | 9 | $30.00 | +$6.80 | | Sep 17 | 9 | 9 | $30.00 | −$24.99 |
| Sep 4 | 16 | 15 | $30.00 | −$14.60 | | Sep 18 | 15 | 14 | $30.00 | −$12.91 |
| Sep 5 | 15 | 14 | $30.00 | +$18.18 | | Sep 19 | 15 | 14 | $30.00 | −$11.83 |
| Sep 6 | 15 | 15 | $30.00 | −$15.76 | | Sep 20 | 15 | 15 | $30.00 | −$21.36 |
| Sep 7 | 11 | 10 | $30.00 | +$5.13 | | Sep 21 | 3 | 3 | $30.00 | +$30.72 |
| Sep 8 | 15 | 13 | $30.00 | −$9.92 | | Sep 22 | 15 | 15 | $30.00 | −$0.69 |
| Sep 9 | 15 | 15 | $30.00 | +$17.60 | | Sep 23 | 16 | 15 | $30.00 | +$5.16 |
| Sep 10 | 5 | 4 | $30.00 | +$37.80 | | Sep 24 | 12 | 11 | $30.00 | −$2.44 |
| Sep 11 | 15 | 15 | $30.00 | −$1.68 | | Sep 25 | 17 | 15 | $30.00 | −$5.23 |
| Sep 12 | 15 | 14 | $30.00 | −$19.23 | | Sep 26 | 13 | 12 | $30.00 | −$3.03 |
| Sep 13 | 15 | 12 | $30.00 | +$8.17 | | Sep 27 | 14 | 12 | $30.00 | −$4.68 |
| Sep 14 | 10 | 8 | $30.00 | −$1.10 | | **Total** | **360** | **338** | **$810.04** | **+$12.04** |

(Daily figures are rounded to cents; the exact total from per-game bets is +$12.04.)

### Biggest single bets

| Date | Team | Market price | Stake | Result | P&L |
|---|---|---|---|---|---|
| Sep 10 | HOU | 0.37 | $20.80 | Won | **+$35.41** |
| Sep 21 | SF | 0.46 | $15.37 | Won | +$18.04 |
| Sep 7 | ATH | 0.35 | $7.44 | Won | +$13.81 |
| Sep 16 | CIN | 0.33 | $6.75 | Won | +$13.71 |
| Sep 21 | BAL | 0.50 | $13.65 | Won | +$13.65 |
| Sep 19 | SF | 0.23 | $9.28 | Lost | −$9.28 |
| Sep 26 | SF | 0.29 | $8.31 | Lost | −$8.31 |
| Sep 14 | CIN | 0.34 | $7.78 | Lost | −$7.78 |
| Sep 27 | SF | 0.31 | $7.73 | Lost | −$7.73 |
| Sep 25 | SF | 0.26 | $7.56 | Lost | −$7.56 |

Note the concentration: on short slates (Sep 10 had 5 games, Sep 21 had 3) the
full $30 piles onto very few bets, so single results swing the day by $30+.
The strategy's variance is dominated by these thin days.

## 5. Caveats — read before concluding anything

- **One month, 360 games, 338 bets.** That is far too little data to distinguish
  a 1.5% edge from zero. The honest statement is "roughly breakeven," not "the
  model beats the market."
- **The model is worse than the market.** Kalshi's first-pitch prices beat the
  model on log loss, Brier score and accuracy. Betting against a sharper price
  with a weaker model is a losing proposition in expectation; the positive
  month is luck plus variance concentration.
- **First pitch is proxied by scheduled start time.** The MLB schedule's
  `gameDate` is the scheduled start; rain delays can push the actual first pitch
  later. Prices were taken from the last 1-minute candle ending at or before the
  scheduled time (median 0 minutes before, max 1), so any delay means the price
  is slightly earlier than the true first pitch — a small, conservative bias.
- **No fees or slippage.** Kalshi charges no commission on these markets in the
  data observed, but execution at exactly the last trade price is an
  idealization; in practice you would cross the spread.
- **No lineup or injury data.** The model does not know who is actually in the
  lineup or whether a starter was scratched. The market does.
- **Bullpen strength is a proxy** (team runs allowed minus starter earned runs),
  not a true reliever-level stat. Park factors come from 2024–2025 only.
- **Weather is observed, not forecast.** Open-Meteo archive values are measured
  weather at the hour of first pitch; a live bettor would have a forecast, which
  is noisier.
- **The September freeze is conservative by design.** Using August-31 state for
  a September 27 game ignores three weeks of form. That is the price of the
  no-leakage rule, and it likely cost the model accuracy late in the month.
- **Past performance, hypothetical.** Nothing here was bet with real money, and
  nothing here should be taken as betting advice.

## 6. Reproducing this

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python fetch_mlb.py      # MLB Stats API -> data/games.csv, data/pitcher_starts.csv
python fetch_weather.py  # Open-Meteo archive -> data/weather/*.csv
python fetch_kalshi.py   # Kalshi API -> data/kalshi_prices.csv
python build_features.py # -> data/features_train.csv, data/features_sept.csv
python model.py          # -> data/sept_predictions.csv, model/
python backtest.py       # -> data/bets.csv, data/daily_pnl.csv
```

`predictions.csv` in this repo has one row per September game: model
probabilities, Kalshi first-pitch prices, edges, bets placed and P&L.
Raw fetched data lives under `data/` locally and is regenerated by the fetch
scripts (not committed).

*Built December 2026. All betting hypothetical; no real money was used.*
