# Strategy testing results — Python harness (v3)

Hypothetical only. No model retraining, no feature changes, no real bets, no
real money. All strategies use the existing v2 September predictions and
Kalshi first-pitch prices only, so the September freeze rule (no September
2026 data, no full-season 2026 aggregates in the model) is unaffected — this
work only re-weights and re-prices bets on frozen v2 outputs.

## Verification

- `data/sept_predictions.csv` is the v2 model output: it matches
  `predictions_v2.csv` exactly on all 360 games (max probability difference
  0.0).
- Baseline reproduced exactly: the v2 strategy (proportional-to-edge, no
  threshold, no fees) gives **+$94.70 on $810.05 staked, ROI +11.7%, 335
  bets, 27 days, z = 1.39**. (The $810.05 vs $810.00: the staked total is
  $810.05 from unrounded stakes; the earlier R/Python daily files round
  per-day stakes to $30.00.)
- 359 of 360 games have Kalshi prices; the one missing game is skipped by
  every strategy, as in v2.

## Method (see `backtest_v3.py`)

- $30/day pool, fresh daily, unspent does not roll over. Only the side with
  edge = model_prob − market_price > threshold is bet. Fractional contracts.
- **Fees (headline = taker):** fee = round_UP(0.07 × C × P × (1−P)) to the
  next cent, C = contracts, P = price; MLB multiplier 1; no settlement or
  membership fee. Charged on entry regardless of outcome. Fees are deducted
  from P&L and reported separately. Maker-fee sensitivity uses rate 0.0175.
- **Kelly:** f\* = (p − q)/(1 − q) of the $30 pool at full/half/quarter
  Kelly, per-bet cap $7.50, no redistribution of capped excess. The $30 pool
  is also a hard daily cap on total stakes (candidates processed
  largest-edge first). Without the cap, unconstrained full Kelly at
  threshold 0 would have staked $1,044.64 over the month — more than the
  $810 pool — so the capped version is what is reported.
- **Calibration:** Platt scaling (logistic regression on logit of model
  prob), day-blocked 5-fold cross-fitting within September (days assigned to
  folds round-robin; fit on 4/5 of days, apply to held-out 1/5). Fitted
  slopes 1.49–2.00, intercepts ≈ 0: the raw v2 probabilities are
  underconfident (too close to 0.5), so calibration spreads them out
  (prob SD 0.078 → 0.127) and widens edges.
- Max drawdown is peak-to-trough on cumulative daily P&L. SE of a strategy
  total = per-bet P&L SD × √n_bets; z = total / SE.

## Comparison table (all 49 strategies in `data/strategy_comparison_py.csv`)

Net P&L is after fees where applicable. Sorted by net P&L.

| Strategy | P&L net | P&L gross | Fees | ROI net | Bets | Staked | Win days / days | Win rate vs mean price | Max DD | z |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| calib prop t03, no fee | 137.28 | 137.28 | 0.00 | 17.0% | 270 | 810.10 | 15/27 | 0.548 vs 0.493 | 17.12 | 2.07 |
| calib prop t05, no fee | 125.79 | 125.79 | 0.00 | 16.1% | 221 | 780.03 | 15/26 | 0.575 vs 0.498 | 16.73 | 2.07 |
| calib prop t00, no fee | 125.44 | 125.44 | 0.00 | 15.5% | 346 | 809.97 | 15/27 | 0.552 vs 0.500 | 16.49 | 2.12 |
| prop t03, no fee | 111.40 | 111.40 | 0.00 | 13.8% | 227 | 809.97 | 16/27 | 0.498 vs 0.442 | 40.76 | 1.42 |
| **calib prop t03, taker ★** | **106.97** | 137.28 | 30.31 | 13.2% | 270 | 810.10 | 14/27 | 0.548 vs 0.493 | 18.61 | 1.63 |
| calib Kelly half t03, no fee | 103.68 | 103.68 | 0.00 | 15.0% | 270 | 691.25 | 17/27 | 0.548 vs 0.493 | 22.78 | 1.98 |
| prop t03, maker | 102.14 | 111.40 | 9.26 | 12.6% | 227 | 809.97 | 15/27 | 0.498 vs 0.442 | 42.18 | 1.30 |
| calib prop t05, taker | 97.00 | 125.79 | 28.79 | 12.4% | 221 | 780.03 | 15/26 | 0.575 vs 0.498 | 18.05 | 1.60 |
| calib prop t00, taker | 94.85 | 125.44 | 30.59 | 11.7% | 346 | 809.97 | 15/27 | 0.552 vs 0.500 | 20.31 | 1.61 |
| prop t00 (= v2 baseline), no fee | 94.70 | 94.70 | 0.00 | 11.7% | 335 | 810.05 | 14/27 | 0.522 vs 0.457 | 40.73 | 1.39 |
| prop t02, no fee | 92.52 | 92.52 | 0.00 | 11.4% | 265 | 809.93 | 16/27 | 0.506 vs 0.446 | 41.50 | 1.29 |
| prop t01, no fee | 92.39 | 92.39 | 0.00 | 11.4% | 301 | 809.99 | 14/27 | 0.515 vs 0.452 | 40.82 | 1.33 |
| prop t00, maker | 84.88 | 94.70 | 9.82 | 10.5% | 335 | 810.05 | 14/27 | 0.522 vs 0.457 | 42.23 | 1.25 |
| calib Kelly half t03, taker | 78.66 | 103.68 | 25.02 | 11.4% | 270 | 691.25 | 16/27 | 0.548 vs 0.493 | 23.91 | 1.51 |
| prop t03, taker | 77.97 | 111.40 | 33.43 | 9.6% | 227 | 809.97 | 14/27 | 0.498 vs 0.442 | 47.86 | 1.00 |
| Kelly full t00, no fee | 69.50 | 69.50 | 0.00 | 9.2% | 335 | 756.72 | 18/27 | 0.522 vs 0.457 | 47.41 | 0.96 |
| Kelly full t02, no fee | 68.33 | 68.33 | 0.00 | 9.1% | 265 | 749.43 | 18/27 | 0.506 vs 0.446 | 47.41 | 0.94 |
| Kelly full t03, no fee | 67.58 | 67.58 | 0.00 | 9.2% | 227 | 736.35 | 18/27 | 0.498 vs 0.442 | 45.26 | 0.93 |
| prop t00, taker | 61.04 | 94.70 | 33.66 | 7.5% | 335 | 810.05 | 14/27 | 0.522 vs 0.457 | 45.86 | 0.90 |
| prop t02, taker | 59.02 | 92.52 | 33.50 | 7.3% | 265 | 809.93 | 14/27 | 0.506 vs 0.446 | 47.41 | 0.82 |
| prop t01, taker | 58.75 | 92.39 | 33.64 | 7.3% | 301 | 809.99 | 14/27 | 0.515 vs 0.452 | 45.95 | 0.85 |
| Kelly half t00, no fee | 51.62 | 51.62 | 0.00 | 9.7% | 335 | 532.17 | 17/27 | 0.522 vs 0.457 | 28.55 | 1.25 |
| Kelly half t02, no fee | 47.90 | 47.90 | 0.00 | 9.4% | 265 | 509.25 | 18/27 | 0.506 vs 0.446 | 28.67 | 1.16 |
| Kelly half t03, no fee | 43.54 | 43.54 | 0.00 | 9.0% | 227 | 483.01 | 18/27 | 0.498 vs 0.442 | 28.07 | 1.06 |
| prop t05, no fee | 40.54 | 40.54 | 0.00 | 5.2% | 159 | 780.00 | 14/26 | 0.484 vs 0.427 | 44.70 | 0.47 |
| Kelly full t05, no fee | 40.41 | 40.41 | 0.00 | 6.1% | 159 | 659.98 | 16/26 | 0.484 vs 0.427 | 48.97 | 0.57 |
| Kelly full t00, taker | 38.54 | 69.50 | 30.95 | 5.1% | 335 | 756.72 | 16/27 | 0.522 vs 0.457 | 56.07 | 0.53 |
| Kelly full t02, taker | 37.63 | 68.33 | 30.69 | 5.0% | 265 | 749.43 | 17/27 | 0.506 vs 0.446 | 56.07 | 0.52 |
| Kelly full t03, taker | 37.44 | 67.58 | 30.13 | 5.1% | 227 | 736.35 | 18/27 | 0.498 vs 0.442 | 53.83 | 0.52 |
| Kelly half t05, no fee | 33.69 | 33.69 | 0.00 | 8.4% | 159 | 403.17 | 16/26 | 0.484 vs 0.427 | 27.69 | 0.85 |
| Kelly half t00, taker | 29.11 | 51.62 | 22.50 | 5.5% | 335 | 532.17 | 15/27 | 0.522 vs 0.457 | 32.51 | 0.70 |
| Kelly half t02, taker | 26.52 | 47.90 | 21.37 | 5.2% | 265 | 509.25 | 18/27 | 0.506 vs 0.446 | 28.67 | 0.64 |
| Kelly quarter t00, no fee | 25.63 | 25.63 | 0.00 | 9.6% | 335 | 266.37 | 17/27 | 0.522 vs 0.457 | 14.28 | 1.24 |
| Kelly quarter t02, no fee | 23.67 | 23.67 | 0.00 | 9.3% | 265 | 254.87 | 18/27 | 0.506 vs 0.446 | 14.34 | 1.15 |
| Kelly half t03, taker | 23.32 | 43.54 | 20.21 | 4.8% | 227 | 483.01 | 16/27 | 0.498 vs 0.442 | 31.68 | 0.57 |
| Kelly quarter t03, no fee | 21.76 | 21.76 | 0.00 | 9.0% | 227 | 241.49 | 18/27 | 0.498 vs 0.442 | 14.05 | 1.06 |
| prop t10, no fee | 17.01 | 17.01 | 0.00 | 2.5% | 54 | 690.00 | 10/23 | 0.407 vs 0.393 | 77.89 | 0.12 |
| Kelly quarter t05, no fee | 16.85 | 16.85 | 0.00 | 8.4% | 159 | 201.57 | 16/26 | 0.484 vs 0.427 | 13.84 | 0.85 |
| Kelly half t05, taker | 16.71 | 33.69 | 16.98 | 4.1% | 159 | 403.17 | 16/26 | 0.484 vs 0.427 | 30.85 | 0.42 |
| Kelly quarter t00, taker | 13.48 | 25.63 | 12.14 | 5.1% | 335 | 266.37 | 15/27 | 0.522 vs 0.457 | 16.36 | 0.65 |
| Kelly full t05, taker | 13.22 | 40.41 | 27.18 | 2.0% | 159 | 659.98 | 14/26 | 0.484 vs 0.427 | 59.72 | 0.19 |
| Kelly quarter t02, taker | 12.26 | 23.67 | 11.40 | 4.8% | 265 | 254.87 | 15/27 | 0.506 vs 0.446 | 16.36 | 0.59 |
| Kelly quarter t03, taker | 11.11 | 21.76 | 10.64 | 4.6% | 227 | 241.49 | 16/27 | 0.498 vs 0.442 | 15.93 | 0.54 |
| prop t05, taker | 7.99 | 40.54 | 32.55 | 1.0% | 159 | 780.00 | 13/26 | 0.484 vs 0.427 | 56.29 | 0.09 |
| Kelly quarter t05, taker | 7.97 | 16.85 | 8.87 | 4.0% | 159 | 201.57 | 16/26 | 0.484 vs 0.427 | 15.47 | 0.40 |
| prop t07, no fee | −6.76 | −6.76 | 0.00 | −0.9% | 117 | 780.01 | 13/26 | 0.453 vs 0.418 | 59.87 | −0.07 |
| prop t10, taker | −12.94 | 17.01 | 29.95 | −1.9% | 54 | 690.00 | 10/23 | 0.407 vs 0.393 | 96.12 | −0.09 |
| prop t07, taker | −39.50 | −6.76 | 32.74 | −5.1% | 117 | 780.01 | 13/26 | 0.453 vs 0.418 | 71.52 | −0.39 |

Full metric set (per-bet SD, SE, best/worst day, unspent) is in
`data/strategy_comparison_py.csv`. "t03" = 3-point edge threshold, etc.

## What the tests show

- **Fees are the single biggest drag.** Taker fees cost $29–$34 per
  strategy over the month (~$0.11 per bet on average) and cut the v2
  baseline from +$94.70 to +$61.04 (−36%). Under maker fees (0.0175 rate,
  a lower bound if resting orders were used) the baseline keeps +$84.88.
  Any realistic strategy must clear the taker fee to be worth discussing.
- **Thresholds:** a 3-point threshold is the sweet spot uncalibrated
  (+$111.40 gross vs +$94.70 at t00). Higher thresholds (5, 7, 10 points)
  collapse: fewer bets, concentrated stakes, and at t07/t10 the win rate
  falls below the mean market price (0.453 vs 0.418 at t07) — the model's
  largest raw edges are not its most reliable ones. t10 is a lottery ticket:
  54 bets, per-bet SD $19.34, max drawdown $77.89.
- **Kelly sizing does not beat proportional allocation** on this sample.
  Full Kelly (pool-capped) earns less than proportional at every threshold
  tested and has larger drawdowns ($45–$56 vs $41–$48). Half/quarter Kelly
  cut variance (max DD $14–$32) but also cut profit roughly in proportion
  to stake — ROI on staked is similar (~9–10%), so Kelly mainly scales
  the bet down rather than improving it. The one exception is calibrated
  half-Kelly at t03: +$103.68 gross, z = 1.98, max DD $22.78 on only
  $691.25 staked — the best risk-adjusted uncalibrated-fee-free variant
  after the calibrated proportional ones.
- **Calibration is the largest genuine improvement.** Cross-fitted Platt
  scaling lifts every comparable strategy: t03 gross +$111.40 → +$137.28,
  t00 gross +$94.70 → +$125.44, and it roughly halves max drawdown
  ($40.76 → $17.12 at t03). The mechanism is visible in the fit: slopes
  1.49–2.00 mean the raw v2 probabilities are underconfident, so
  calibration sharpens edges and steers the pool toward the bets the
  model is actually most sure about (win rate 0.548 vs mean price 0.493
  at t03, vs 0.498 vs 0.442 uncalibrated). This is out-of-sample within
  September (day-blocked cross-fitting), not in-sample fitting — but it
  is still fitted on the same 27 days being evaluated, so some of the gain
  may be September-specific.

## Recommendation

**Calibrated proportional allocation, 3-point edge threshold, net of
taker fees (`calib_prop_t03_taker`).**

- Net P&L **+$106.97** (gross +$137.28, fees −$30.31), ROI +13.2% on
  $810.10 staked, 270 bets over 27 days, 14 winning days.
- Bet win rate 0.548 vs mean market price 0.493 — the bets win more often
  than the prices imply, which is the whole edge.
- Max drawdown $18.61 (vs $45.86 for the fee-adjusted baseline and $40.73
  for the no-fee baseline) and per-bet SD $4.00 — the lowest-variance
  high-return variant tested.
- z = 1.63 vs zero (SE $65.79).

**Is the improvement statistically meaningful? No — not on this sample.**
Paired daily P&L differences: vs the fee-adjusted baseline (prop t00
taker, +$61.04) the recommendation gains +$46.00 over 27 days, paired
z = +1.14; vs the uncalibrated t03 taker (+$77.97) it gains +$29.09,
paired z = +0.81. Both are well short of significance, and the
recommendation was selected as the best of 49 strategies, so selection
bias inflates its apparent edge further. The honest reading: calibration
+ a 3-point threshold is the most defensible rule on risk-adjusted
grounds (best net P&L among fee-paying strategies, lowest drawdown of
any high-return variant), but the +$12.27 gain over the headline v2
+$94.70 — and the +$46.00 over the fee-adjusted baseline — are
**plausibly noise**. Do not treat this as evidence the strategy will
profit going forward; 27 days / 270 bets is far too small, and no
strategy here clears z = 2 net of taker fees (the best, calibrated t03
no-fee, is z = 2.07 gross only).

Files for the recommended strategy: `data/bets_v3.csv` (per bet, with
`fee` and `pnl_gross` columns) and `data/daily_pnl_v3.csv` (per day).

## Recommended strategy — full P&L breakdown

| Date | Games | Bets | Staked | Gross P&L | Fees | Net P&L | Unspent |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-09-01 | 15 | 10 | 30.00 | −6.91 | 1.11 | −8.02 | 0.00 |
| 2026-09-02 | 15 | 13 | 30.00 | −5.89 | 1.03 | −6.92 | 0.00 |
| 2026-09-03 | 9 | 7 | 30.00 | 7.09 | 1.02 | 6.07 | 0.00 |
| 2026-09-04 | 16 | 14 | 30.00 | −1.01 | 1.06 | −2.07 | 0.00 |
| 2026-09-05 | 15 | 11 | 30.00 | 9.20 | 1.08 | 8.12 | 0.00 |
| 2026-09-06 | 15 | 11 | 30.00 | −1.88 | 1.18 | −3.06 | 0.00 |
| 2026-09-07 | 11 | 9 | 30.00 | −3.93 | 1.07 | −5.00 | 0.00 |
| 2026-09-08 | 15 | 11 | 30.00 | 18.83 | 0.98 | 17.85 | 0.00 |
| 2026-09-09 | 15 | 8 | 30.00 | 25.63 | 1.11 | 24.52 | 0.00 |
| 2026-09-10 | 5 | 5 | 30.00 | 15.37 | 0.86 | 14.51 | 0.00 |
| 2026-09-11 | 15 | 9 | 30.00 | 8.99 | 1.20 | 7.79 | 0.00 |
| 2026-09-12 | 15 | 13 | 30.00 | −17.12 | 1.14 | −18.26 | 0.00 |
| 2026-09-13 | 15 | 12 | 30.00 | 7.70 | 1.15 | 6.55 | 0.00 |
| 2026-09-14 | 10 | 9 | 30.00 | −5.33 | 1.17 | −6.50 | 0.00 |
| 2026-09-15 | 15 | 12 | 30.00 | 6.32 | 1.23 | 5.09 | 0.00 |
| 2026-09-16 | 15 | 11 | 30.00 | 23.52 | 1.26 | 22.26 | 0.00 |
| 2026-09-17 | 9 | 9 | 30.00 | −7.17 | 1.07 | −8.24 | 0.00 |
| 2026-09-18 | 15 | 13 | 30.00 | −4.04 | 1.24 | −5.28 | 0.00 |
| 2026-09-19 | 15 | 10 | 30.00 | 7.73 | 1.15 | 6.58 | 0.00 |
| 2026-09-20 | 15 | 13 | 30.00 | −10.41 | 1.26 | −11.67 | 0.00 |
| 2026-09-21 | 3 | 1 | 30.00 | 35.22 | 1.14 | 34.08 | 0.00 |
| 2026-09-22 | 15 | 9 | 30.00 | 27.60 | 1.16 | 26.44 | 0.00 |
| 2026-09-23 | 16 | 13 | 30.00 | 7.01 | 1.13 | 5.88 | 0.00 |
| 2026-09-24 | 12 | 7 | 30.00 | −7.17 | 1.11 | −8.28 | 0.00 |
| 2026-09-25 | 17 | 12 | 30.00 | −0.02 | 1.21 | −1.23 | 0.00 |
| 2026-09-26 | 13 | 7 | 30.00 | 0.20 | 1.13 | −0.93 | 0.00 |
| 2026-09-27 | 14 | 11 | 30.00 | 7.82 | 1.06 | 6.76 | 0.00 |
| **Total** | **360** | **270** | **810.10** | **137.28** | **30.31** | **106.97** | **0.00** |

(Per-day net P&L sums to $107.04 vs $106.97 from per-bet P&L — a 7¢
rounding difference from rounding each day's figures to cents.)

- **Best day:** Sep 21, +$34.08 — a single bet (only 1 qualifying bet that
  day, 3 games total), SF at 0.46, full $30 pool on it, won. This is a
  concentration risk of proportional allocation on thin days, not a
  feature: the whole day rode on one game.
- **Worst day:** Sep 12, −$18.26 (gross −$17.12, fees $1.14).
- **Max drawdown:** $18.61. Cumulative P&L peaked at $110.72 (after
  Sep 22) before ending at $106.97; the worst peak-to-trough slide was
  early (Sep 1–2 combined −$14.94, then the Sep 12 loss).
- **Win rate vs mean market price:** 0.548 vs 0.493 — bets beat the
  implied price by ~5.5 points on average.
- **Per-bet P&L:** mean +$0.40, SD $4.00, SE of total $65.79, z = 1.63.
- **Fees:** $30.31 total, mean $0.11 per bet, max single fee $1.14
  (the Sep 21 $30 stake).
- **Biggest wins:** Sep 21 SF +$34.08 ($30.00 @ 0.46); Sep 9 LAA +$13.57
  ($7.17 @ 0.34); Sep 16 CIN +$10.88 ($5.49 @ 0.33); Sep 22 CIN +$10.23
  ($4.93 @ 0.32); Sep 11 KC +$9.56 ($5.28 @ 0.35).
- **Biggest losses:** Sep 24 KC −$9.64 ($9.27 @ 0.44); Sep 26 SF −$7.33
  ($6.98 @ 0.29); Sep 14 SF −$7.15 ($6.87 @ 0.42); Sep 25 SF −$7.06
  ($6.71 @ 0.26); Sep 1 KC −$7.00 ($6.76 @ 0.51).
- **Mean stake** $3.00, max $30.00 (the Sep 21 single-bet day).

## Caveats

- Fractional contracts, no slippage, first-pitch prices assumed fillable in
  full at the posted price; real fills, limits, and market impact would
  reduce returns.
- The fee schedule is the published Kalshi taker schedule effective
  July 7, 2026 (round-up to the next cent); the maker-rate run is a
  sensitivity only — our backtest buys at posted prices, so taker is the
  right headline.
- All 49 strategies were tested on the same 27 days, so the best-looking
  one benefits from selection bias. The calibration gain is cross-fitted
  but still September-internal; it needs an out-of-sample month to be
  trusted.
- Nothing here was pushed to GitHub and `REPORT.md` / `README.md` were not
  edited, per instructions. `backtest.py` is untouched.
