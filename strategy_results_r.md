# MLB prediction — strategy-testing results (R harness)

Hypothetical only. No real bets, no real money. No model retraining and no
feature changes: this harness works only from the existing v2 predictions
(`data/sept_predictions_r.csv`) and Kalshi first-pitch prices
(`data/kalshi_prices.csv`), so the September freeze rule (no September 2026
data, no full-season 2026 aggregates) is unaffected.

Script: `backtest_v3.R` (`backtest.R` untouched). Outputs:
`data/strategy_comparison_r.csv` (38 strategies),
`data/bets_v3_r.csv` / `data/daily_pnl_v3_r.csv` (recommended strategy).

## Inputs verified

- `predictions_v2.csv` matches `data/sept_predictions.csv` exactly (same 360
  gamePks, max |prob_home| difference 0.0) — that file is the **Python v2**.
- `data/sept_predictions_r.csv` is the **R v2**: same 360 gamePks, probs differ
  from Python v2 by RNG alone (max 0.1003, mean abs 0.0250; R model seed 42 vs
  unseeded Python — RUN_R.md known deviation 1). The R harness uses the R file.
- Kalshi prices present for 359 of 360 games.
- **Baseline reproduction exact:** proportional allocation, threshold 0, raw
  R probs gives 336 bets, $809.95 staked, **+$105.23 gross** — identical to
  `backtest.R` / `data/bets_r.csv`. Fees on that baseline are $34.09, so the
  fee-adjusted baseline is **+$71.14 net (ROI +8.8%, z +1.00)**.

## Methods (identical spec to the Python harness)

- $30/day pool, fresh daily, unspent does not roll over. Bet only the side
  whose edge = model_prob − market price exceeds the threshold.
- Proportional: stake = 30 × edge / Σ(day's edges). Kelly: f* = (p−q)/(1−q),
  stake = frac × f* × $30, capped at $7.50/bet, no redistribution of capped
  excess. Note: Kelly stakes are per-bet fractions of the $30 pool with **no
  daily total cap**, so Kelly totals can exceed the $810 pool (full Kelly,
  raw probs, t0: $939.54 staked; calibrated t0: $1,372.50).
- Kalshi taker fee, schedule effective July 7, 2026:
  fee = round_UP(0.07 × C × P × (1−P)) to the next cent, C = contracts
  (unrounded stake/price), P = price, MLB multiplier 1. Charged on entry
  regardless of outcome. Fees are deducted from P&L; totals reported
  separately; P&L shown gross and net. Fees apply to **every** strategy.
- Per-bet stake/contracts/fee/P&L rounded to cents in output; strategy totals
  are sums of the rounded columns (the v2 convention, which is what makes the
  baseline reproduce exactly).
- Max drawdown is on cumulative daily **net** P&L starting from 0 before day
  1. Per-bet SD, SE = SD × √n and z = total/SE use net per-bet P&L.
- Calibration: Platt scaling (logistic regression on logit of model prob),
  day-blocked 5-fold cross-fitting within September (5 contiguous day-blocks;
  fit on 4/5 of days, apply to held-out 1/5). One observation per game
  (home_winner ~ logit(prob_home)); calibrated away prob = 1 − calibrated
  home prob.

## Fees in brief

Fees run ≈4.2% of staked (≈$34 on ~$810 staked for proportional strategies;
$0.07 × (1−P) per dollar staked, mean price ≈0.42–0.45). They cost the
baseline $34.09 of its $105.23 gross, and they **flip the 7pt and 10pt raw
thresholds from positive gross to negative net** (t7: +$18.38 gross →
−$12.45 net; t10: +$20.37 gross → −$10.52 net). Any threshold/Kelly claim
that ignores fees is overstated by roughly this amount.

## 1. Edge-threshold grid (proportional allocation, raw probs)

Net P&L rises monotonically from t0 to t5, then collapses at t7:

| threshold | bets | staked | gross | fees | net | ROI net | win rate | mean price | max DD | z |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 336 | 809.95 | +105.23 | 34.09 | **+71.14** | +8.8% | 0.446 | 0.449 | −62.33 | +1.00 |
| 1pt | 289 | 809.95 | +111.40 | 33.84 | **+77.56** | +9.6% | 0.467 | 0.443 | −60.01 | +1.07 |
| 2pt | 255 | 810.01 | +124.94 | 33.81 | **+91.13** | +11.3% | 0.486 | 0.439 | −58.01 | +1.23 |
| 3pt | 209 | 809.99 | +140.03 | 33.82 | **+106.21** | +13.1% | 0.493 | 0.433 | −62.13 | +1.32 |
| **5pt** | **149** | **810.02** | **+160.83** | **34.00** | **+126.83** | **+15.7%** | **0.490** | **0.415** | **−72.19** | **+1.36** |
| 7pt | 95 | 720.04 | +18.38 | 30.83 | **−12.45** | −1.7% | 0.432 | 0.408 | −86.13 | −0.12 |
| 10pt | 46 | 690.01 | +20.37 | 30.89 | **−10.52** | −1.5% | 0.391 | 0.375 | −149.08 | −0.06 |

The t5→t7 cliff is real (verified by an independent Python recomputation
from the same inputs, matching to the cent): the 54 bets with edge 5–7pts won
59.3% and contributed +$132.31 gross on $237.32 staked under t5 stakes,
while the 95 bets with edge >7pts contributed only +$28.53 gross. At t7
those 95 bets get bigger stakes through redistribution but still earn only
+$18.38 gross, and fees erase it. So the t5 profit is concentrated in one
edge band — a genuine pattern in this sample, but a fragile one. Note t7/t10
also leave money unspent ($720/$690 staked of $810) because some days have
no qualifying bets, and t10's per-bet SD ($24.61) shows how concentrated
stakes become with few bets.

## 2. Kelly sizing (raw probs)

Kelly underperforms proportional allocation at every threshold and fraction,
on both net P&L and ROI. Best raw Kelly is full Kelly at t3 (+$53.22 net,
ROI +6.4%, z +0.72); full Kelly at t5 is +$52.84. Half and quarter Kelly
earn less in dollars (+$14 to +$24) because they stake far less, and their
ROIs (+2.6% to +6.9%) still trail proportional. Kelly over-stakes the
highest-edge bets (full Kelly staked $939.54 at t0 vs the $810 pool) and
pays more in fees ($38.89 at t0), without a compensating win-rate gain —
win rates are identical to proportional at the same threshold, since the bet
set is the same and only stakes differ.

| strategy | bets | staked | gross | fees | net | ROI net | z |
|---|---|---|---|---|---|---|---|
| kelly full t0 | 336 | 939.54 | +72.15 | 38.89 | +33.26 | +3.5% | +0.44 |
| kelly full t2 | 255 | 895.76 | +86.21 | 36.90 | +49.31 | +5.5% | +0.66 |
| kelly full t3 | 209 | 830.36 | +87.52 | 34.30 | +53.22 | +6.4% | +0.72 |
| kelly full t5 | 149 | 691.04 | +81.85 | 29.01 | +52.84 | +7.6% | +0.73 |
| kelly half t0 | 336 | 476.54 | +34.73 | 20.70 | +14.03 | +2.9% | +0.36 |
| kelly half t2 | 255 | 454.67 | +41.74 | 19.48 | +22.26 | +4.9% | +0.57 |
| kelly half t3 | 209 | 421.99 | +42.41 | 18.02 | +24.39 | +5.8% | +0.63 |
| kelly half t5 | 149 | 352.29 | +39.60 | 15.21 | +24.39 | +6.9% | +0.65 |
| kelly quarter t0 | 336 | 238.26 | +17.44 | 11.27 | +6.17 | +2.6% | +0.32 |
| kelly quarter t2 | 255 | 227.36 | +20.93 | 10.43 | +10.50 | +4.6% | +0.54 |
| kelly quarter t3 | 209 | 211.01 | +21.24 | 9.51 | +11.73 | +5.6% | +0.61 |
| kelly quarter t5 | 149 | 176.18 | +19.80 | 7.97 | +11.83 | +6.7% | +0.63 |

## 4. Calibration variant (cross-fitted Platt scaling)

Platt slopes are 1.58–2.23 across folds (intercepts −0.18 to −0.00): the raw
model is underconfident, so calibration sharpens probabilities. But
out-of-sample proper scores do **not** improve — log loss 0.6655 → 0.6666,
Brier 0.2365 → 0.2370 (cross-fitted, 360 games). Calibration changes *which*
bets are selected (calibrated bets have mean price ≈0.50 vs ≈0.45 raw, win
rate 0.54–0.56 vs 0.45–0.49) without making the probabilities more accurate,
so its backtest gains are selection effects, not evidence of better
calibration. Calibrated proportional results are flat across thresholds
(+$78 to +$92 net for t0–t5) except t7 (+$118.03 net, z +1.42, 150 bets) —
the mirror image of raw t7's collapse, driven by the same sharpening. The
best calibrated Kelly (full, t0) is +$80.24 net on $1,372.50 staked
(ROI +5.8%). **Calibration is not recommended as the headline variant:**
no proper-score improvement, and its best result (cal t7) rests on the same
kind of threshold fragility as raw t5, with no accuracy gain behind it.

| strategy | bets | staked | gross | fees | net | ROI net | win rate | mean price | max DD | z |
|---|---|---|---|---|---|---|---|---|---|---|
| cal prop t0 | 346 | 809.97 | +109.88 | 30.63 | +79.25 | +9.8% | 0.564 | 0.506 | −35.27 | +1.26 |
| cal prop t1 | 304 | 810.06 | +109.86 | 30.35 | +79.51 | +9.8% | 0.563 | 0.503 | −36.32 | +1.25 |
| cal prop t2 | 271 | 809.99 | +108.81 | 30.26 | +78.55 | +9.7% | 0.554 | 0.501 | −37.23 | +1.19 |
| cal prop t3 | 242 | 810.06 | +108.42 | 30.17 | +78.25 | +9.7% | 0.545 | 0.500 | −36.91 | +1.15 |
| cal prop t5 | 200 | 809.97 | +121.90 | 30.01 | +91.89 | +11.3% | 0.550 | 0.498 | −38.26 | +1.26 |
| cal prop t7 | 150 | 809.98 | +148.12 | 30.09 | +118.03 | +14.6% | 0.540 | 0.488 | −36.48 | +1.42 |
| cal prop t10 | 101 | 779.99 | +91.98 | 28.88 | +63.10 | +8.1% | 0.525 | 0.482 | −61.20 | +0.66 |
| cal kelly full t0 | 346 | 1372.50 | +129.23 | 48.99 | +80.24 | +5.8% | 0.564 | 0.506 | −44.96 | +0.91 |
| cal kelly full t2 | 271 | 1329.00 | +119.98 | 47.14 | +72.84 | +5.5% | 0.554 | 0.501 | −45.71 | +0.82 |
| cal kelly full t3 | 242 | 1281.50 | +109.91 | 45.43 | +64.48 | +5.0% | 0.545 | 0.500 | −44.98 | +0.73 |
| cal kelly full t5 | 200 | 1176.21 | +108.82 | 41.79 | +67.03 | +5.7% | 0.550 | 0.498 | −43.90 | +0.77 |
| cal kelly half t0 | 346 | 776.05 | +71.84 | 28.31 | +43.53 | +5.6% | 0.564 | 0.506 | −30.57 | +0.84 |
| cal kelly half t2 | 271 | 754.30 | +67.20 | 27.19 | +40.01 | +5.3% | 0.554 | 0.501 | −29.93 | +0.77 |
| cal kelly half t3 | 242 | 730.55 | +62.27 | 26.27 | +35.93 | +4.9% | 0.545 | 0.500 | −29.39 | +0.69 |
| cal kelly half t5 | 200 | 677.90 | +61.66 | 24.37 | +37.29 | +5.5% | 0.550 | 0.498 | −28.11 | +0.73 |
| cal kelly quarter t0 | 346 | 391.46 | +35.16 | 15.11 | +20.05 | +5.1% | 0.564 | 0.506 | −15.65 | +0.76 |
| cal kelly quarter t2 | 271 | 380.59 | +32.83 | 14.35 | +18.48 | +4.9% | 0.554 | 0.501 | −15.29 | +0.70 |
| cal kelly quarter t3 | 242 | 368.72 | +30.31 | 13.77 | +16.54 | +4.5% | 0.545 | 0.500 | −15.00 | +0.63 |
| cal kelly quarter t5 | 200 | 342.36 | +30.05 | 12.75 | +17.30 | +5.1% | 0.550 | 0.498 | −14.35 | +0.67 |

## Recommendation: proportional allocation, 5pt edge threshold, raw probs

**Recommended strategy: prop_t5** — proportional-to-edge allocation, bet only
edges > 0.05, raw v2 (R) probabilities, fees included.

| metric | value |
|---|---|
| Bets | 149 across all 27 days (14 winning days) |
| Staked | $810.02 (full $30 every day; $0 unspent) |
| P&L gross | +$160.83 |
| Kalshi fees | $34.00 |
| **P&L net of fees** | **+$126.83** |
| ROI net on staked | +15.7% (gross +19.9%) |
| Bet win rate | 0.490 vs mean market price 0.415 |
| Max drawdown (daily net) | −$72.19 |
| Per-bet P&L SD | $7.63; SE of total $93.11; **z +1.36** |
| Best day | Sep 22, +$34.31; worst day Sep 12, −$31.30 |

**Rationale.** Best net P&L, best ROI and best z-score among raw-probability
strategies; monotonic improvement over the baseline from t0 (+$71.14) through
t5; keeps all 27 days active with 149 bets, so it is not a small-sample
artefact of a handful of wagers; Kelly is worse on every comparable metric;
calibration adds no accuracy. **Caveats, stated plainly:** z = +1.36 is not
statistical significance (SE ≈ $93, so the +$126.83 total is ~1.4 SEs from
zero), the t5-vs-t3 gap (+$20.62) is well inside noise, and the profit is
concentrated in the 5–7pt edge band, which vanishes at a 7pt threshold.
Prop_t3 (+$106.21 net, 209 bets, z +1.32) is the more diversified
near-equivalent if the coordinator prefers robustness over the point
estimate. Nothing here is evidence of a durable edge — it is a one-month,
359-game-priced backtest.

### Recommended strategy: daily P&L (net of fees)

| date | games | bets | staked | gross | fees | net |
|---|---|---|---|---|---|---|
| 2026-09-01 | 15 | 6 | 30.00 | +4.65 | 1.24 | +3.41 |
| 2026-09-02 | 15 | 8 | 30.00 | +24.81 | 1.32 | +23.49 |
| 2026-09-03 | 9 | 6 | 30.00 | +10.14 | 1.26 | +8.88 |
| 2026-09-04 | 16 | 5 | 30.00 | −10.53 | 1.23 | −11.76 |
| 2026-09-05 | 15 | 5 | 30.00 | +35.09 | 1.25 | +33.84 |
| 2026-09-06 | 15 | 7 | 30.00 | −9.31 | 1.23 | −10.54 |
| 2026-09-07 | 11 | 7 | 30.00 | −5.25 | 1.22 | −6.47 |
| 2026-09-08 | 15 | 3 | 30.00 | +14.42 | 1.19 | +13.23 |
| 2026-09-09 | 15 | 5 | 30.00 | +22.32 | 1.35 | +20.97 |
| 2026-09-10 | 5 | 2 | 30.00 | +26.55 | 0.99 | +25.56 |
| 2026-09-11 | 15 | 4 | 30.00 | +22.56 | 1.19 | +21.37 |
| 2026-09-12 | 15 | 6 | 30.00 | −30.00 | 1.30 | −31.30 |
| 2026-09-13 | 15 | 5 | 30.00 | +0.40 | 1.27 | −0.87 |
| 2026-09-14 | 10 | 4 | 30.00 | −19.53 | 1.29 | −20.82 |
| 2026-09-15 | 15 | 9 | 30.00 | +8.69 | 1.33 | +7.36 |
| 2026-09-16 | 15 | 5 | 30.00 | +34.68 | 1.30 | +33.38 |
| 2026-09-17 | 9 | 7 | 30.00 | −23.17 | 1.18 | −24.35 |
| 2026-09-18 | 15 | 7 | 30.00 | −9.23 | 1.34 | −10.57 |
| 2026-09-19 | 15 | 4 | 30.00 | −4.15 | 1.29 | −5.44 |
| 2026-09-20 | 15 | 10 | 30.00 | −18.22 | 1.36 | −19.58 |
| 2026-09-21 | 3 | 1 | 30.00 | +30.00 | 1.05 | +28.95 |
| 2026-09-22 | 15 | 4 | 30.00 | +35.65 | 1.34 | +34.31 |
| 2026-09-23 | 16 | 7 | 30.00 | +11.80 | 1.19 | +10.61 |
| 2026-09-24 | 12 | 5 | 30.00 | −5.09 | 1.30 | −6.39 |
| 2026-09-25 | 17 | 8 | 30.00 | −0.99 | 1.34 | −2.33 |
| 2026-09-26 | 13 | 5 | 30.00 | +14.08 | 1.29 | +12.79 |
| 2026-09-27 | 14 | 4 | 30.00 | +0.47 | 1.36 | −0.89 |

Per-bet detail (with fee column) in `data/bets_v3_r.csv`. Largest single
win: Sep 21, BAL @0.50, whole $30 pool on one bet (only 1 qualifying bet
that day), +$28.95 net. Largest loss: Sep 19, SF @0.23, −$12.70 net.
Concentration note: Sep 21's full-pool single bet is a consequence of
proportional allocation on a 3-game day, not a sizing choice — worth
flagging if the coordinator wants a per-bet cap on the proportional rule.

## Parity note vs the Python harness

The Python harness is being built in parallel and its outputs were not
available to this worker, so no direct number-by-number comparison is
possible yet. What is established on the R side:

- **Baseline agrees in method, differs by predictions as expected.** The R
  baseline reproduces the R v2 backtest exactly (336 bets, $809.95,
  +$105.23 gross vs Python's 335 bets, $810.05, +$94.70 gross). That
  ~$10.50 gap is the known Python-vs-R prediction difference, not a
  strategy difference; expect the same order of gap on every strategy,
  with Python's numbers likely a few dollars lower/higher per strategy
  depending on which games its probs favour.
- **Harness logic cross-checked independently.** A from-scratch Python
  recomputation of prop t0/t5/t7 from the same R inputs reproduced the R
  harness to the cent (t5: 149 bets, $810.02, +$160.83 gross, $34.00 fees,
  +$126.83 net), so the R arithmetic, fee formula and threshold logic are
  verified — any residual Python-harness discrepancy should be traceable
  to one of the convention points below, not to arithmetic.
- **Convention points where the two harnesses could legitimately differ:**
  (a) fees computed from **unrounded** contracts here — if Python uses
  rounded contracts, per-bet fees differ by at most $0.01; (b) Kelly has
  **no daily total cap** here, so Kelly staked totals exceed $810 — if
  Python caps daily Kelly stakes at $30, Kelly rows will diverge
  materially; (c) calibration uses **5 contiguous day-blocks** — if Python
  uses interleaved/modulo folds, calibrated probs and all `cal_*` rows will
  differ slightly; (d) max drawdown here starts from 0 before day 1.
- **Known R-vs-Python prediction difference:** R probs vs Python v2 probs
  differ by up to 0.1003 (mean abs 0.0250) from XGBoost RNG (seed 42 vs
  unseeded). Strategy rankings may therefore differ between harnesses —
  e.g. if Python's t5 does not show the same 5–7pt band profit, its
  recommended threshold may be t3 or t2 rather than t5.
