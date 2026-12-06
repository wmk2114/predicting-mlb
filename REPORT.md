# MLB Game Prediction vs Kalshi — September 2026: Report

**Question:** can a machine-learning model built only from pre-September information
find an edge against Kalshi's MLB game markets at first pitch — and what would a
hypothetical $30/day strategy have earned in September 2026?

**Short answer (v2, December 6, 2026):** adding hitter-level data transformed the
model. It now essentially **ties Kalshi** on the September holdout (log loss 0.6623
vs the market's 0.6628) and the hypothetical strategy finished **+$94.70 on $810.05
staked (+11.7% ROI)** over 27 days — a real improvement over v1 (+$12.04, +1.5%),
but still only ~1.4 standard errors from zero, so it is not proof of an edge.
No real money was used anywhere in this project.

**v3 (December 6, 2026) tightened the betting strategy instead of the model:**
49 Python + 38 R rule variants were tested on the frozen v2 outputs — edge
thresholds, Kelly sizing, Kalshi's actual taker fees, and cross-fitted Platt
calibration. The headline rule — proportional allocation, a 3-point edge
threshold, raw probabilities, net of taker fees — nets **+$77.97 (Python) /
+$106.21 (R)** after ~$33 of fees, vs a fee-adjusted v2 baseline of +$61.04 /
+$71.14. Fees are the single biggest drag (~$30–34/month). The per-harness
optima (Python calibrated t3, +$106.97; R raw t5, +$126.83) do not replicate
across implementations, and nothing clears z = 2 net of fees — so the gain is
plausibly noise. See §5.

**v1 (December 5, 2026) is preserved below for comparison:** 46 features, no hitter
data — log loss 0.6740, Brier 0.2406, accuracy 0.5806; backtest +$12.04 (+1.5% ROI).
`predictions.csv` is the v1 record; `predictions_v2.csv` is current.

---

## 1. Data

| Source | What was fetched | Coverage |
|---|---|---|
| MLB Stats API (`statsapi.mlb.com`, free, no key) | Regular-season schedules, scores, venues, probable pitchers | 7,285 games, 2024-03-20 → 2026-09-27 (2,428/yr) |
| MLB Stats API, pitcher game logs | Per-start lines (IP, ER, H, BB, SO) for every probable pitcher | 616 pitchers, 1,112 pitcher-seasons, 14,572 starts |
| MLB Stats API, boxscores | Per-game batting lines for every batter + starting lineups | 153,131 batter appearances, 7,277 games, 1,134 batters, 549,144 PA; 130,986 lineup slots |
| MLB Stats API, people | Bat side / pitch hand for every player | 1,647 people; batSide R 1,006 / L 539 / S 102; pitchHand R 1,329 / L 316 |
| MLB Stats API, vsPlayer (BvP) | Batter-vs-pitcher history, per-season splits | 88,557 pairs, 146,130 pair-season rows (2009–2026) |
| Open-Meteo Archive API (free, no key) | Hourly temperature, precipitation, wind speed/direction at first pitch | 41 ballparks (30 current + former/special-event parks) |
| Kalshi public Trade API (`api.elections.kalshi.com`, no auth) | `KXMLBGAME` events, markets, 1-minute historical candlesticks | 359 of 360 September games priced (99.7%) |

September 2026 (regular season only, Sep 1–27; postseason excluded) contains
**360 games**. The single game without a Kalshi market is Sep 27, Cubs @ Red Sox
(game 824705), listed at Tropicana Field — a relocated game for which no Kalshi
event could be matched. It was excluded from betting, not from model evaluation.

Cross-check: team batting runs summed from the boxscore-derived hitter logs match
`games.csv` scores on all 14,554 unique team-games (0 mismatches). Note: `games.csv`
contains 8 duplicated gamePks pre-existing from the original fetch (e.g. 745180,
746755); the original pipeline iterates them as separate rows, and the hitter files
were deduped against them — the duplication was left in place, not "fixed", so both
pipelines see the same games.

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

**Kalshi cache caveat (found during the R port, Dec 6):** two September games can
share one Kalshi market because a suspended game is listed twice in the MLB
schedule (gamePks 824784/824785 share `KXMLBGAME-26SEP231835TORBAL`, first pitches
5h apart; 823489/823491 share another). A ticker-only candle cache serves one
game's window to the other. Python's original prices were correct only because
its concurrent fetch raced per-game windows. The R fetcher keys caches by
(ticker, first-pitch) and reproduces `kalshi_prices.csv` with 0 diffs; the two
stale cache files were deleted so a future Python re-fetch re-pulls them correctly.

## 2. Leakage discipline

This is the part of the project most likely to flatter the model if done wrong,
so the rules were strict and are enforced in `build_features.py` (and mirrored in
`build_features.R`):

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
7. **Hitter features follow the same freeze.** Team and lineup trailing batting,
   splits, and lagged batter form are all frozen at August 31 for September games.
8. **Batter-vs-pitcher history uses only seasons strictly before the target
   game's season.** The vsPlayer career-total split is never stored — it would
   leak future (including September) matchups. In-season 2026 matchups are
   therefore not reflected in BvP features.
9. **OPS proxy** (used for all batting features): singles = H−2B−3B−HR;
   TB = 1B+2·2B+3·3B+4·HR; OBP = (H+BB+HBP)/(AB+BB+HBP+SF); SLG = TB/AB;
   OPS = OBP+SLG. Verified: reproduces the API's OPS (.854 for Freeman 2024;
   .590 for LAD 2024-03-20). Values are shrunk toward league OPS 0.720 (2024–25
   actual from the logs: 0.715): prior 20 PA for trailing windows, 50 PA
   season-to-date, 30 PA BvP, 100 PA pitcher-vs-hand. No prior PA → 0.720.
10. **Lineup composition is a pre-game known** (from the boxscore batting order);
    only the trailing stats attached to each lineup slot are frozen.
11. **Platoon splits are starter-handedness proxies where noted.** True PA-level
    batter-vs-LHP / pitcher-vs-LHB splits do not exist cheaply in the API
    (`sitCodes` is ignored on season stats; `statSplits` returns zero splits).
    Team and lineup "vs hand" features are therefore bucketed by the opposing
    *starting* pitcher's hand; only the pitcher-vs-hand features are true
    PA-level (aggregated from BvP pairs by batter batSide).
12. September feature rows were verified frozen: September team-batting features
    are constant per team across the month, and independent recomputation from
    the raw logs matched exactly (e.g. LAD/NYY/ATL Aug-31 trailing-10 OPS
    0.6565 / 0.7656 / 0.7253). BvP point-in-time was checked on 120/120
    September lineups against raw prior-season sums.

## 3. Features and model

**Target:** home team wins (1/0). **Model:** XGBoost classifier.

| Version | Features | September holdout |
|---|---|---|
| v1 (Dec 5) | 46 — team form, starter, park, weather, context | log loss 0.6740, Brier 0.2406, acc 0.5806 |
| **v2 (Dec 6)** | **106 (115 columns) — v1 + 60 hitter features** | **log loss 0.6623, Brier 0.2351, acc 0.5861** |

New hitter feature groups (per team, `home_`/`away_` prefixed; 30 per team):

| Feature group | Examples |
|---|---|
| Team trailing batting (L10) | `bat_ops_L10`, `bat_hr_g_L10`, `bat_bb_g_L10`, `bat_k_g_L10`, `bat_hits_g_L10` (per-game means over last 10 games) |
| Team season-to-date batting | `bat_ops_season` (resets each season) |
| Lineup aggregates (equal-weight mean over the day's starting 9) | `lineup_ops_L10`, `lineup_ops_L30d` (games in last 30 days), `lineup_ops_season`, `lineup_ops_top3_L10`, `lineup_ops_bot3_L10`, `lineup_missing`, `lineup_lhb_share` |
| Platoon splits (starter-handedness proxies) | team `bat_ops_vs_hand_L10`, lineup `lineup_ops_vs_hand_L10`; pitcher true split `sp_ops_vs_LHB_prior` / `sp_ops_vs_RHB_prior` (+ PA counts) |
| Home/away splits | team `bat_ops_loc_L10`, lineup `lineup_ops_loc_L10`, pitcher `sp_era_loc_L5` / `sp_whip_loc_L5` |
| Lineup vs starting pitcher | `lineup_bvp_ops_prior` (shrunk toward each batter's trailing-10 OPS, 30-PA prior), `lineup_bvp_pa_prior`, `lineup_bvp_missing` |
| Lagged batter form | trailing-10 and trailing-30-day OPS alongside season-to-date, mirroring the pitchers' trailing-5-starts treatment |

**What was dropped / is a proxy — honestly.** True PA-level platoon splits do not
exist cheaply in the API (see rule 11); the only PA-level source is the per-game
live feed (~815 KB/game, ~6 GB for 7,285 games), which was not fetched. BvP is
prior-season only by necessity (rule 8); per-pair history is thin (median
prior-season PA = 3; 70% of pairs have any pre-2026 history for 2026 games), so
per-batter BvP was not shipped as a standalone feature — only the shrunk lineup
aggregate plus PA/missingness, so tiny samples can't drive the model. September
lineup BvP coverage: mean prior PA 21–23 per lineup, `lineup_bvp_missing` mean 0.62.

Training set: 6,925 games (2024 + 2025 + 2026-04-01 → 2026-08-31).
Hyperparameters were set by early stopping on an August 2026 validation slice
(train ≤ Jul 2026, validate Aug 2026; v2 best iteration **193 trees**, depth 3,
learning rate 0.04 — vs 68 trees in v1, i.e. the richer features support a deeper
fit), then the final model was refit on all pre-September data.

### Model performance

| Metric | August 2026 validation (n=416) | September 2026 holdout (n=360) | September baselines |
|---|---|---|---|
| v1 log loss | 0.6805 | 0.6740 | 0.6909 (constant base rate) |
| **v2 log loss** | **0.6679** | **0.6623** | |
| v1 Brier | 0.2437 | 0.2406 | 0.2489 (constant base rate) |
| **v2 Brier** | **0.2376** | **0.2351** | |
| v1 accuracy | 0.5673 | 0.5806 | 0.5333 (always pick home) |
| **v2 accuracy** | **0.6010** | **0.5861** | |

**The market no longer beats the model.** On the same 359 games with both a model
probability and a Kalshi price:

| | Log loss | Brier | Accuracy |
|---|---|---|---|
| v1 model | 0.6741 | 0.2406 | 0.5794 |
| **v2 model** | **0.6623** | **0.2351** | **0.5861** |
| **Kalshi first-pitch price** | **0.6628** | **0.2353** | **0.5850** |

The v2 model essentially ties Kalshi — log loss 0.6623 vs 0.6628, Brier 0.2351 vs
0.2353 — where v1 trailed clearly. The model now disagrees with the market more
(same favorite only 71.9% of the time, vs 82% in v1): the hitter features give it
genuinely independent signal. Hitter/split/BvP features are 15 of the top 25 by
gain and 57% of total gain. Top new ones: starter OPS allowed vs LHB (#3) and vs
RHB (#7), team trailing OPS (#6, #13, #17), lineup OPS at the same location (#9),
and lineup BvP PA (#19). Season run differential (home/away) still holds #1/#2,
so the original signal remains dominant.

**Calibration** (September, deciles): roughly right in the middle, with the same
pattern as v1 at the extremes — top decile underconfident (mean pred 0.670 vs
actual 0.861), bottom decile overconfident (0.403 vs 0.333). With only 36 games
per bin the noise (±0.08) swamps any conclusion.

**Anomaly — `sp_era_loc_L5` extremes.** Max 189.0 (home) / 135.0 (away), all from
tiny samples: a starter with 1 prior start at that location who gave up many runs
in very few innings (e.g. 7 ER in ⅓ IP → ERA 189). 16 home / 22 away values exceed
20; only 2 home / 3 away exceed 50. XGBoost handles these via splits and still
ranks the feature #16, but the values are noisy artifacts of small denominators,
not real skill signals — a candidate for winsorizing in a v3.

## 4. Hypothetical betting strategy

**Rules.** Each day starts with a fresh **$30** pool; unspent money does not roll
over. For each game, edge = model probability − market-implied probability for
that team's YES contract. Only positive edges are bet. The day's $30 is split
across that day's positive-edge bets in proportion to edge size
(stake = $30 × edge / Σedges). A YES contract costs the market price and pays
$1 if the team wins. No fees, no slippage, no limits, no hedging, no real money.

**Headline result (v2): +$94.70 on $810.05 staked — ROI +11.7%.** (v1: +$12.04, +1.5%.)

| | v1 | **v2** |
|---|---|---|
| Days | 27 | 27 |
| Bets placed | 338 | **335** |
| Total staked | $810.04 | **$810.05** |
| Total hypothetical P&L | +$12.04 | **+$94.70** |
| ROI on staked | +1.5% | **+11.7%** |
| Bet win rate | 41.4% (mean market price of bets: 43.5%) | **52.2% (mean market price: 45.7%)** |
| Mean edge of bets placed | 4.7 points | **5.9 points** |
| Winning days / losing days | 11 / 16 | **14 / 13** |
| Best day | Sep 10: +$37.80 | **Sep 10: +$25.97** |
| Worst day | Sep 17: −$24.99 | **Sep 12: −$22.13** |
| Peak cumulative | +$63.36 (after Sep 16) | **+$95.31 (after Sep 23)** |
| Max drawdown from peak | −$71.09 | **−$40.73** |

**This is still not proof of an edge.** The per-bet P&L has a standard deviation
of $3.72, so the standard error on the $94.70 total is about **$68** — the result
is ~1.4 standard errors from zero (v1 was 0.15 SE). Better than v1, but one month
and 335 bets is far too little to call this a real edge at conventional
significance levels.

The pattern of *where* the money came from also flipped in the model's favor.
In v1, bets with an apparent edge above 10 points (27 bets) **lost $32.43** — the
signature of compressed probabilities overrating longshots. In v2, the >10pt band
lost only $2.36 (54 bets), while ≤5pt made +$51.15 (177 bets) and 5–10pt made
+$45.91 (104 bets). The bet win rate (52.2%) now exceeds the mean market price of
the bets (45.7%) — a real edge signature, where v1's win rate (41.4%) trailed its
mean price (43.5%).

### Daily P&L (v2)

| Date | Games | Bets | Staked | P&L | | Date | Games | Bets | Staked | P&L |
|---|---|---|---|---|---|---|---|---|---|---|
| Sep 1 | 15 | 15 | $30.00 | −$5.35 | | Sep 15 | 15 | 14 | $30.00 | +$7.35 |
| Sep 2 | 15 | 13 | $30.00 | +$11.80 | | Sep 16 | 15 | 15 | $30.00 | +$21.14 |
| Sep 3 | 9 | 9 | $30.00 | +$5.85 | | Sep 17 | 9 | 8 | $30.00 | −$13.88 |
| Sep 4 | 16 | 16 | $30.00 | −$9.17 | | Sep 18 | 15 | 14 | $30.00 | −$9.75 |
| Sep 5 | 15 | 14 | $30.00 | +$23.31 | | Sep 19 | 15 | 15 | $30.00 | −$1.52 |
| Sep 6 | 15 | 15 | $30.00 | −$6.69 | | Sep 20 | 15 | 15 | $30.00 | −$15.58 |
| Sep 7 | 11 | 11 | $30.00 | −$5.88 | | Sep 21 | 3 | 3 | $30.00 | +$13.91 |
| Sep 8 | 15 | 12 | $30.00 | +$18.91 | | Sep 22 | 15 | 14 | $30.00 | +$21.85 |
| Sep 9 | 15 | 14 | $30.00 | +$20.95 | | Sep 23 | 16 | 15 | $30.00 | +$10.38 |
| Sep 10 | 5 | 5 | $30.00 | +$25.97 | | Sep 24 | 12 | 9 | $30.00 | −$0.72 |
| Sep 11 | 15 | 14 | $30.00 | +$2.30 | | Sep 25 | 17 | 15 | $30.00 | −$1.46 |
| Sep 12 | 15 | 15 | $30.00 | −$22.13 | | Sep 26 | 13 | 11 | $30.00 | +$2.16 |
| Sep 13 | 15 | 13 | $30.00 | +$7.96 | | Sep 27 | 14 | 11 | $30.00 | −$0.59 |
| Sep 14 | 10 | 10 | $30.00 | −$6.42 | | **Total** | **360** | **335** | **$810.05** | **+$94.70** |

(Daily figures are rounded to cents; the exact total from per-game bets is +$94.70.)

### Biggest single bets (v2)

| Date | Team | Market price | Stake | Result | P&L |
|---|---|---|---|---|---|
| Sep 21 | SF | 0.46 | $17.26 | Won | **+$20.26** |
| Sep 9 | LAA | 0.34 | $8.00 | Won | +$15.54 |
| Sep 22 | CIN | 0.32 | $6.49 | Won | +$13.78 |
| Sep 16 | CIN | 0.33 | $5.52 | Won | +$11.20 |
| Sep 27 | SD | 0.40 | $6.76 | Won | +$10.14 |
| Sep 21 | WSH | 0.45 | $9.55 | Lost | −$9.55 |
| Sep 26 | SF | 0.29 | $9.50 | Lost | −$9.50 |
| Sep 25 | SF | 0.26 | $8.61 | Lost | −$8.61 |
| Sep 3 | SF | 0.39 | $8.56 | Lost | −$8.56 |
| Sep 24 | KC | 0.44 | $8.45 | Lost | −$8.45 |

Note the concentration: on short slates (Sep 10 had 5 games, Sep 21 had 3) the
full $30 piles onto very few bets, so single results swing the day by $30+.
The strategy's variance is dominated by these thin days.

## 5. Tightening the betting strategy (v3, December 6, 2026)

The v2 strategy left three things on the table: it bet on any positive edge no
matter how thin, it sized stakes in proportion to edge with no grounding in bet
sizing theory, and it ignored Kalshi's fees entirely. v3 tests 49 Python + 38 R
rule variants on the frozen v2 outputs — edge-threshold grids, Kelly sizing,
Kalshi taker fees, and cross-fitted Platt calibration. **No model retraining and
no feature changes**, so the September freeze rule (§2) is unaffected: this work
only re-weights and re-prices bets on frozen v2 outputs. Harnesses:
`backtest_v3.py` (Python) and `backtest_v3.R` (R). Full 49 + 38 strategy tables:
`strategy_comparison_py.csv`, `strategy_comparison_r.csv`; full per-harness
write-ups: `strategy_results_py.md`, `strategy_results_r.md`.

### Kalshi fees are real — and they are the biggest drag

The v2 report said Kalshi charged no commission. That was wrong. Kalshi's
published fee schedule (effective July 7, 2026,
kalshi.com/docs/kalshi-fee-schedule.pdf) charges a **taker fee of
round_up(0.07 × C × P × (1−P))** to the next cent, where C is contracts and P
is price in dollars; MLB game markets carry multiplier 1, and there is no
settlement or membership fee. Our backtest buys at the posted first-pitch price,
so taker fees apply, charged on entry whether the bet wins or loses. They run
≈4.2% of staked — $33.66 on the Python baseline, $34.09 on the R baseline —
and cut the v2 headline from +$94.70 to **+$61.04 (Python)** and from +$105.23
to **+$71.14 (R)**. A maker-fee sensitivity (0.0175 rate, the lower bound if
resting orders were used) keeps +$84.88 of the Python baseline. Any strategy
claim that ignores fees is overstated by roughly $30–34 over the month, and
fees flip the 7- and 10-point thresholds from positive gross to negative net.

### What was tested

- **Edge-threshold grid** (0, 1, 2, 3, 5, 7, 10 points), proportional allocation.
- **Kelly sizing** — f\* = (p−q)/(1−q) of the $30 pool at full/half/quarter
  Kelly, $7.50 per-bet cap, no redistribution of capped excess. Convention
  note: the Python harness also caps total daily Kelly stakes at the $30 pool
  (largest-edge first; unconstrained full Kelly would have staked $1,044.64 over
  the month); the R harness does not cap daily totals (full Kelly staked $939.54
  at t0). Kelly rows are therefore not strictly comparable across harnesses —
  but the conclusion is the same in both.
- **Calibration** — Platt scaling (logistic regression on logit of model prob),
  day-blocked 5-fold cross-fitting within September (fit on 4/5 of days, apply
  to the held-out fifth). Never fit and evaluated on the same days.

### Headline comparison (net of taker fees unless noted)

| Strategy | Python net (bets, z) | R net (bets, z) |
|---|---|---|
| v2 baseline, prop t0, no fees | +$94.70 (335, 1.39) | +$105.23 (336, —) |
| v2 baseline, prop t0, net of fees | +$61.04 (335, 0.90) | +$71.14 (336, 1.00) |
| **prop t3, taker ★ (headline)** | **+$77.97 (227, 1.00)** | **+$106.21 (209, 1.32)** |
| prop t5, taker | +$7.99 (159, 0.09) | +$126.83 (149, 1.36) |
| calib prop t3, taker | +$106.97 (270, 1.63) | +$78.25 (242, 1.15) |
| Kelly full t3, taker | +$37.44 (227, 0.52) | +$53.22 (209, 0.72) |

### Recommendation: proportional allocation, 3-point edge threshold, raw probabilities, net of taker fees

- **Python:** +$77.97 net (gross +$111.40, fees −$33.43), ROI +9.6% on
  $809.97, 227 bets, 14/27 winning days, win rate 0.498 vs mean market price
  0.442, max drawdown $47.86, z = 1.00.
- **R:** +$106.21 net (gross +$140.03, fees −$33.82), ROI +13.1% on $809.99,
  209 bets, 15/27 winning days, win rate 0.493 vs 0.433, max drawdown $62.13,
  z = 1.32.

**Why this rule and not the per-harness optima.** It is the only threshold that
is near-optimal in both implementations. The R optimum (raw t5, +$126.83) does
not replicate: Python's t5 nets +$7.99, and R's own t5 profit concentrates in
the 5–7pt edge band, which vanishes at a 7pt threshold in both harnesses. The
Python optimum (calibrated t3, +$106.97, z 1.63, max drawdown $18.61) rests on
calibration whose P&L gain does not replicate as a proper-score improvement —
R's cross-fitted Platt leaves log loss slightly worse (0.6655 → 0.6666) and
Brier slightly worse (0.2365 → 0.2370), so the gain looks like a selection
effect of sharpened probabilities on these same 27 days. The 3-point rule is
diversified (209–227 bets vs 149 for t5) and depends on neither fragile
pattern. Notably, the ~+$106 net figure shows up at t3 in both harnesses — in
Python via calibration, in R raw — but that convergence is not proof of
anything on its own.

**Statistical verdict: not significant.** Paired daily-difference z for the
Python calibrated variant vs the fee-adjusted baseline is +1.14; the headline
rule's z vs zero is 1.00 (Python) / 1.32 (R); no strategy clears z = 2 net of
taker fees, and the winners were selected as the best of 49 and 38 strategies,
which inflates their apparent edge. The tightened strategy is the most
defensible rule on risk-adjusted grounds, not evidence of a durable edge.

Per-harness recommended files: `bets_v3.csv` / `daily_pnl_v3.csv`
(Python: calibrated t3, +$106.97 net); `bets_v3_r.csv` /
`daily_pnl_v3_r.csv` (R: raw t5, +$126.83 net). Headline-rule files
(Python, prop t3 taker): `bets_v3_headline.csv` /
`daily_pnl_v3_headline.csv`.

### Headline strategy — daily P&L (Python, prop t3, net of taker fees)

| Date | Games | Bets | Staked | Gross | Fees | Net | | Date | Games | Bets | Staked | Gross | Fees | Net |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sep 1 | 15 | 8 | $30.00 | −$13.43 | $1.22 | −$14.65 | | Sep 15 | 15 | 11 | $30.00 | +$5.37 | $1.32 | +$4.05 |
| Sep 2 | 15 | 10 | $30.00 | +$13.73 | $1.24 | +$12.49 | | Sep 16 | 15 | 11 | $30.00 | +$24.39 | $1.29 | +$23.10 |
| Sep 3 | 9 | 5 | $30.00 | +$5.87 | $1.23 | +$4.64 | | Sep 17 | 9 | 7 | $30.00 | −$13.47 | $1.16 | −$14.63 |
| Sep 4 | 16 | 11 | $30.00 | −$8.77 | $1.16 | −$9.93 | | Sep 18 | 15 | 12 | $30.00 | −$10.51 | $1.30 | −$11.81 |
| Sep 5 | 15 | 7 | $30.00 | +$24.70 | $1.21 | +$23.49 | | Sep 19 | 15 | 8 | $30.00 | −$0.17 | $1.29 | −$1.46 |
| Sep 6 | 15 | 8 | $30.00 | −$6.64 | $1.25 | −$7.89 | | Sep 20 | 15 | 12 | $30.00 | −$16.61 | $1.35 | −$17.96 |
| Sep 7 | 11 | 8 | $30.00 | −$5.58 | $1.23 | −$6.81 | | Sep 21 | 3 | 1 | $30.00 | +$35.22 | $1.14 | +$34.08 |
| Sep 8 | 15 | 10 | $30.00 | +$19.73 | $1.14 | +$18.59 | | Sep 22 | 15 | 10 | $30.00 | +$23.09 | $1.31 | +$21.78 |
| Sep 9 | 15 | 7 | $30.00 | +$20.99 | $1.24 | +$19.75 | | Sep 23 | 16 | 12 | $30.00 | +$11.07 | $1.23 | +$9.84 |
| Sep 10 | 5 | 3 | $30.00 | +$22.62 | $0.90 | +$21.72 | | Sep 24 | 12 | 7 | $30.00 | +$0.42 | $1.30 | −$0.88 |
| Sep 11 | 15 | 9 | $30.00 | +$3.10 | $1.27 | +$1.83 | | Sep 25 | 17 | 10 | $30.00 | −$1.04 | $1.35 | −$2.39 |
| Sep 12 | 15 | 11 | $30.00 | −$25.05 | $1.28 | −$26.33 | | Sep 26 | 13 | 5 | $30.00 | +$2.51 | $1.28 | +$1.23 |
| Sep 13 | 15 | 10 | $30.00 | +$6.73 | $1.25 | +$5.48 | | Sep 27 | 14 | 6 | $30.00 | +$0.16 | $1.24 | −$1.08 |
| Sep 14 | 10 | 8 | $30.00 | −$7.05 | $1.25 | −$8.30 | | **Total** | **360** | **227** | **$809.97** | **+$111.40** | **$33.43** | **+$77.97** |

(Daily figures are rounded to cents; the exact total from per-game bets is +$77.97.)

Best day Sep 21, +$34.08 — again a single bet carrying the whole $30 pool on
a 3-game day (SF @ 0.46, won). Worst day Sep 12, −$26.33. The concentration
problem is unchanged from v2: proportional allocation on thin slates puts the
day on one game. A per-bet cap on the proportional rule is the obvious v4 tweak.

### Findings in brief

- **Fees:** ~$30–34/month; the single biggest drag; they flip the 7- and
  10-point thresholds from positive gross to negative net.
- **Thresholds:** 3 points is the sweet spot in Python (raw); R rises
  monotonically to t5, then both collapse at t7/t10. The >10pt band is a
  lottery ticket (54 bets, per-bet SD $19.34 in Python).
- **Kelly:** underperforms proportional at every threshold and fraction in
  both harnesses. It mainly scales stakes down (half/quarter Kelly keep
  similar ROI on staked with lower variance) or over-stakes the biggest edges
  (full Kelly). Best Kelly: full t3, +$37.44 (Python) / +$53.22 (R) net.
- **Calibration:** genuinely helps P&L in Python (t3 gross +$111.40 →
  +$137.28, max drawdown roughly halved) but does not improve out-of-sample
  proper scores in R — report as a variant, not the headline.

## 6. The R port

The entire pipeline now exists in R as well as Python, using only httr, jsonlite,
dplyr, lubridate and xgboost (see `RUN_R.md` for the run order). R 4.3.3 was
installed on the build machine and the R pipeline was **executed end to end and
verified against the Python v2 outputs**:

| | Python v2 | R (seed 42) |
|---|---|---|
| Features | 115 columns | 115 columns, max abs diff 8.88e-16 (float noise) |
| Sept log loss | 0.6623 | 0.6656 |
| Sept Brier | 0.2351 | 0.2365 |
| Sept accuracy | 0.5861 | 0.5778 |
| Backtest P&L | +$94.70 (335 bets) | +$105.23 (336 bets, $809.95 staked) |
| Backtest ROI | +11.7% | +13.0% |

The differences are modeling randomness, not logic: the Python run sets no seed,
while `model.R` sets seed 42. A seed-spread check (R seeds 1/7/42/123/2026) gives
log loss 0.6603–0.6656, Brier 0.2341–0.2365, accuracy 0.5694–0.5917 — Python's
numbers sit inside that spread. Prediction correlation between the two pipelines
is 0.9158 (mean abs prob diff 0.0250). R outputs use `_r` suffixes
(`features_train_r.csv`, `sept_predictions_r.csv`, `model/*_r.*`) so the Python
outputs are untouched; `predictions.csv` (v1) and `predictions_v2.csv` (Python v2)
are the canonical records.

## 7. Caveats — read before concluding anything

- **One month, 360 games, 335 bets.** That is far too little data to distinguish
  an 11.7% ROI from zero (≈1.4 SE). The honest statement is "encouraging, not
  proven," not "the model beats the market."
- **The model now ties the market, it does not beat it.** Kalshi's first-pitch
  prices and the v2 model are statistically indistinguishable on the holdout.
  Betting against an equally sharp price with an equal model is a
  breakeven proposition in expectation; the positive month could still be luck.
- **First pitch is proxied by scheduled start time.** The MLB schedule's
  `gameDate` is the scheduled start; rain delays can push the actual first pitch
  later. Prices were taken from the last 1-minute candle ending at or before the
  scheduled time (median 0 minutes before, max 1), so any delay means the price
  is slightly earlier than the true first pitch — a small, conservative bias.
- **Fees are modeled in v3, not in v2.** Kalshi charges a taker fee of
  round_up(0.07 × contracts × price × (1−price)) to the next cent on these
  markets (fee schedule effective July 7, 2026) — about $30–34 over the month,
  roughly 4.2% of staked; see §5. Execution at exactly the last trade price is
  still an idealization; in practice you would cross the spread.
- **Lineups are from the boxscore batting order, not the announced lineup.**
  The model does not know about late scratches or injuries. The market does.
- **Bullpen strength is a proxy** (team runs allowed minus starter earned runs),
  not a true reliever-level stat. Park factors come from 2024–2025 only.
- **BvP is prior-season only** (see rule 8) and thin at the pair level; the
  lineup aggregate is shrunk, but it is still a noisy feature.
- **Platoon splits are partly proxies** (see rule 11): team/lineup "vs hand"
  features bucket by the opposing starter's hand, not by PA-level splits.
- **`sp_era_loc_L5` has extreme small-sample values** (max ERA 189) — noisy
  artifacts, not skill signals; a candidate for winsorizing in a v3.
- **Weather is observed, not forecast.** Open-Meteo archive values are measured
  weather at the hour of first pitch; a live bettor would have a forecast, which
  is noisier.
- **The September freeze is conservative by design.** Using August-31 state for
  a September 27 game ignores three weeks of form. That is the price of the
  no-leakage rule, and it likely cost the model accuracy late in the month.
- **Past performance, hypothetical.** Nothing here was bet with real money, and
  nothing here should be taken as betting advice.

## 8. Reproducing this

**Python:**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python fetch_mlb.py      # MLB Stats API -> data/games.csv, data/pitcher_starts.csv
python fetch_hitters.py  # boxscores/people/BvP -> data/hitter_logs.csv, data/lineups.csv, data/people.csv, data/bvp.csv
python fetch_weather.py  # Open-Meteo archive -> data/weather/*.csv
python fetch_kalshi.py   # Kalshi API -> data/kalshi_prices.csv
python build_features.py # -> data/features_train.csv, data/features_sept.csv (115 columns)
python model.py          # -> data/sept_predictions.csv, model/
python backtest.py       # -> data/bets.csv, data/daily_pnl.csv
python backtest_v3.py    # strategy variants (thresholds, Kelly, fees, calibration)
                         # -> strategy_comparison_py.csv, bets_v3.csv, daily_pnl_v3.csv
                         # (default --recommend is the Python pick, calibrated t3;
                         #  --recommend prop_t03_taker --out-dir <dir> reproduces the
                         #  headline rule's files, bets_v3_headline.csv etc.)
```

**R** (same results within modeling randomness; see `RUN_R.md`):

```bash
Rscript fetch_mlb_data.R  # MLB + hitter data (modes: all | mlb | boxscores | people | bvp)
Rscript fetch_weather.R
Rscript fetch_kalshi.R
Rscript build_features.R  # -> data/features_train_r.csv, data/features_sept_r.csv
Rscript model.R           # -> data/sept_predictions_r.csv, model/*_r.*
Rscript backtest.R        # -> data/bets_r.csv, data/daily_pnl_r.csv
Rscript backtest_v3.R     # strategy variants -> strategy_comparison_r.csv,
                          #   bets_v3_r.csv, daily_pnl_v3_r.csv
```

`predictions.csv` (v1) and `predictions_v2.csv` (v2, current) in this repo have one
row per September game: model probabilities, Kalshi first-pitch prices, edges,
bets placed and P&L. Raw fetched data lives under `data/` locally and is
regenerated by the fetch scripts (not committed).

*Built December 2026 (v1 Dec 5, v2 + R port Dec 6, v3 betting strategy Dec 6). All betting hypothetical;
no real money was used.*
