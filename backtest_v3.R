#!/usr/bin/env Rscript
# backtest_v3.R — strategy-testing harness for the tightened betting strategy.
# Parity spec with the Python harness built in parallel. No model retraining:
# works only from the existing v2 predictions and Kalshi first-pitch prices.
#
# Rules shared by every strategy:
#   - Each day in September 2026 starts with a fresh $30 pool. Unspent money
#     does NOT roll over to the next day.
#   - Only the side (home/away YES) whose edge = model_prob - market_price is
#     positive AFTER the threshold is bet (edge > threshold).
#   - A YES contract costs the market price P (dollars) and pays $1 if the
#     team wins, $0 otherwise. Contracts may be fractional, as in v2.
#   - Kalshi taker fee (schedule effective July 7, 2026,
#     https://kalshi.com/docs/kalshi-fee-schedule.pdf):
#     fee = round_UP(0.07 * C * P * (1 - P)) to the next cent, C = contracts,
#     P = price in dollars, MLB multiplier 1, no settlement/membership fee.
#     Our backtest buys at the posted first-pitch price, so taker fees apply.
#     Fee is charged on entry regardless of outcome:
#     pnl_net = (win ? contracts * (1 - P) : -stake) - fee.
#     The $30 pool covers stakes; fees are deducted from P&L. Fee totals are
#     reported separately and P&L is reported both gross and net of fees.
#     Fees apply to EVERY strategy (threshold, Kelly, baseline) so the
#     comparison is apples-to-apples.
#
# Sizing rules:
#   - "prop": the day's $30 is split across that day's qualifying bets in
#     proportion to edge: stake_i = 30 * edge_i / sum(edges).
#   - "kelly": for a YES at price q with model prob p, net odds b = (1-q)/q
#     and the Kelly fraction of bankroll is f* = (p - q) / (1 - q).
#     Stake = kelly_frac * f* * 30 (bankroll = the $30 daily pool), capped at
#     $7.50 (25% of the pool) per bet, with NO redistribution of capped
#     excess (leftover stays unspent).
#
# Calibration variant: Platt scaling (logistic regression on the logit of the
# model probability), fit ONLY out-of-sample via day-blocked 5-fold
# cross-fitting within September (fit on 4/5 of days, apply to the held-out
# 1/5). One observation per game (home_winner ~ logit(model_prob_home));
# calibrated away prob = 1 - calibrated home prob. Never fit on September
# and evaluated on the same September data.
#
# Conventions (as in backtest.R): per-bet stake/contracts/fee/pnl are rounded
# to 2 decimals in the output tables and strategy totals are sums of those
# rounded columns, so the baseline reproduces backtest.R exactly. Fees are
# computed from UNROUNDED contracts (stake / price); the ceiling uses a
# 1e-9 epsilon so a fee that is exactly a whole number of cents in exact
# arithmetic is not pushed up a cent by floating-point noise.
#
# Inputs (defaults; override with trailing args):
#   data/sept_predictions_r.csv (falls back to sept_predictions.csv),
#   data/kalshi_prices.csv
# Outputs (suffixed _r so the Python outputs are preserved for comparison):
#   data/strategy_comparison_r.csv (one row per strategy, all metrics)
#   data/bets_v3_r.csv, data/daily_pnl_v3_r.csv (RECOMMENDED strategy only)
#
# Usage:  Rscript backtest_v3.R [sept_predictions_r.csv] [kalshi_prices.csv]
# Requires: dplyr (left_join)
#
# The RECOMMENDED strategy is set in the RECOMMENDATION block below; edit it
# and re-run after inspecting the comparison table so the v3 outputs are
# reproducible from this script alone.

suppressPackageStartupMessages({
  library(dplyr)
})

SCRIPT_DIR <- (function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f)) dirname(normalizePath(sub("^--file=", "", f[1])))
  else getwd()
})()
DATA_DIR <- file.path(SCRIPT_DIR, "data")

# --- Recommendation (edit after inspecting the comparison table) ----------
RECOMMENDATION <- list(
  sizing = "prop",      # "prop" or "kelly"
  threshold = 0.05,     # edge must exceed this (in probability points)
  kelly_frac = 0.5,     # only used when sizing == "kelly"
  calibrated = FALSE    # TRUE = use cross-fitted Platt-calibrated probs
)

# --- Inputs ---------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
pred_path <- if (length(args) >= 1) args[1] else file.path(DATA_DIR, "sept_predictions_r.csv")
kal_path <- if (length(args) >= 2) args[2] else file.path(DATA_DIR, "kalshi_prices.csv")
if (!file.exists(pred_path)) pred_path <- file.path(DATA_DIR, "sept_predictions.csv")

pred <- read.csv(pred_path, stringsAsFactors = FALSE)
kal <- read.csv(kal_path, stringsAsFactors = FALSE)
df <- left_join(pred, kal, by = c("gamePk", "officialDate", "home_abbr", "away_abbr"))
message(sprintf("Predictions file: %s (%d games)", basename(pred_path), nrow(df)))
message(sprintf("September games: %d; with Kalshi prices: %d",
                nrow(df), sum(!is.na(df$home_price))))

# Verification against predictions_v2.csv (the Python v2 record).
v2_path <- file.path(SCRIPT_DIR, "predictions_v2.csv")
if (file.exists(v2_path)) {
  v2 <- read.csv(v2_path, stringsAsFactors = FALSE)
  m <- merge(pred[, c("gamePk", "model_prob_home")], v2[, c("gamePk", "model_prob_home")],
             by = "gamePk", suffixes = c("_used", "_v2"))
  message(sprintf(paste0("VERIFY vs predictions_v2.csv: same gamePks: %s; ",
                         "max |prob_home diff| = %.4f; mean abs diff = %.4f"),
                  setequal(m$gamePk, v2$gamePk),
                  max(abs(m$model_prob_home_used - m$model_prob_home_v2)),
                  mean(abs(m$model_prob_home_used - m$model_prob_home_v2))))
  if (grepl("sept_predictions_r", basename(pred_path))) {
    message("NOTE: sept_predictions_r.csv is the R v2 model output (seed 42); its probs differ from the Python v2 (unseeded XGBoost draws) by RNG alone — expected, see RUN_R.md known deviation 1. No retraining was done here.")
  }
}

# --- Helpers --------------------------------------------------------------
# Kalshi taker fee: round UP 0.07 * C * P * (1 - P) to the next cent.
kalshi_fee <- function(contracts, price) {
  raw_cents <- 0.07 * contracts * price * (1 - price) * 100
  ceiling(round(raw_cents, 6) - 1e-9) / 100
}

# Run one strategy over a data frame carrying prob_home / prob_away columns
# (raw or calibrated) plus prices and outcomes. Returns list(bets, daily).
run_strategy <- function(d, threshold, sizing, kelly_frac = 0.5) {
  d$edge_home <- d$prob_home - d$home_price
  d$edge_away <- d$prob_away - d$away_price
  bets <- list(); daily_rows <- list()
  for (date in sort(unique(d$officialDate))) {
    day <- d[d$officialDate == date, ]
    cands <- list()
    for (i in seq_len(nrow(day))) {
      g <- day[i, ]
      if (!is.na(g$home_price) && !is.na(g$edge_home) && g$edge_home > threshold) {
        cands[[length(cands) + 1]] <- list(gamePk = g$gamePk, team = g$home_abbr,
                                           side = "home", price = g$home_price,
                                           edge = g$edge_home,
                                           model_prob = g$prob_home,
                                           won = as.logical(g$home_winner))
      }
      if (!is.na(g$away_price) && !is.na(g$edge_away) && g$edge_away > threshold) {
        cands[[length(cands) + 1]] <- list(gamePk = g$gamePk, team = g$away_abbr,
                                           side = "away", price = g$away_price,
                                           edge = g$edge_away,
                                           model_prob = g$prob_away,
                                           won = !as.logical(g$home_winner))
      }
    }
    total_edge <- sum(vapply(cands, function(c) c$edge, numeric(1)))
    day_staked <- 0.0; day_gross <- 0.0; day_fees <- 0.0
    for (c in cands) {
      if (sizing == "prop") {
        stake <- 30.0 * c$edge / total_edge
      } else if (sizing == "kelly") {
        # f* = (p - q) / (1 - q); stake = frac * f* * 30, capped at $7.50.
        f_star <- c$edge / (1 - c$price)
        stake <- min(kelly_frac * f_star * 30.0, 7.50)
      } else {
        stop(sprintf("unknown sizing: %s", sizing))
      }
      contracts <- stake / c$price
      fee <- kalshi_fee(contracts, c$price)
      pnl_gross <- if (c$won) contracts * (1 - c$price) else -stake
      pnl_net <- pnl_gross - fee
      day_staked <- day_staked + stake
      day_gross <- day_gross + pnl_gross
      day_fees <- day_fees + fee
      bets[[length(bets) + 1]] <- list(officialDate = date, gamePk = c$gamePk,
                                       team = c$team, side = c$side,
                                       model_prob = round(c$model_prob, 4),
                                       market_price = round(c$price, 4),
                                       edge = round(c$edge, 4),
                                       stake = round(stake, 2),
                                       contracts = round(contracts, 2),
                                       fee = round(fee, 2),
                                       won = as.integer(c$won),
                                       pnl_gross = round(pnl_gross, 2),
                                       pnl = round(pnl_net, 2))
    }
    daily_rows[[length(daily_rows) + 1]] <- list(date = date, games = nrow(day),
                                                 bets = length(cands),
                                                 staked = round(day_staked, 2),
                                                 pnl_gross = round(day_gross, 2),
                                                 fees = round(day_fees, 2),
                                                 pnl = round(day_gross - day_fees, 2),
                                                 unspent = round(30.0 - day_staked, 2))
  }
  bets_df <- if (length(bets)) do.call(rbind, lapply(bets, as.data.frame, stringsAsFactors = FALSE)) else NULL
  daily <- do.call(rbind, lapply(daily_rows, as.data.frame, stringsAsFactors = FALSE))
  list(bets = bets_df, daily = daily)
}

# Metrics for one strategy run. P&L headline is NET of fees; per-bet SD / SE /
# z-score use the net per-bet P&L (rounded columns, as recorded). Max drawdown
# is on cumulative DAILY net P&L, starting from 0 before day 1 (most negative
# value of cumulative P&L minus its running peak).
strategy_metrics <- function(name, sizing, threshold, kelly_frac, calibrated, res) {
  bets <- res$bets; daily <- res$daily
  if (is.null(bets) || nrow(bets) == 0) {
    return(data.frame(strategy = name, sizing = sizing, threshold = threshold,
                      kelly_frac = if (sizing == "kelly") kelly_frac else NA_real_,
                      calibrated = as.integer(calibrated),
                      bets = 0L, days_with_bets = 0L, winning_days = 0L,
                      staked = 0, pnl_gross = 0, fees = 0, pnl_net = 0,
                      roi_net = NA_real_, roi_gross = NA_real_,
                      win_rate = NA_real_, mean_price = NA_real_,
                      max_drawdown = 0, per_bet_sd = NA_real_,
                      se_total = NA_real_, z_score = NA_real_,
                      stringsAsFactors = FALSE))
  }
  n <- nrow(bets)
  days_bet <- daily[daily$bets > 0, ]
  cum <- c(0, cumsum(daily$pnl))
  max_dd <- min(cum - cummax(cum))
  sd_bet <- if (n > 1) sd(bets$pnl) else NA_real_
  se <- sd_bet * sqrt(n)
  data.frame(strategy = name, sizing = sizing, threshold = threshold,
             kelly_frac = if (sizing == "kelly") kelly_frac else NA_real_,
             calibrated = as.integer(calibrated),
             bets = n,
             days_with_bets = nrow(days_bet),
             winning_days = sum(days_bet$pnl > 0),
             staked = sum(bets$stake),
             pnl_gross = sum(bets$pnl_gross),
             fees = sum(bets$fee),
             pnl_net = sum(bets$pnl),
             roi_net = sum(bets$pnl) / sum(bets$stake),
             roi_gross = sum(bets$pnl_gross) / sum(bets$stake),
             win_rate = mean(bets$won),
             mean_price = mean(bets$market_price),
             max_drawdown = max_dd,
             per_bet_sd = sd_bet,
             se_total = se,
             z_score = sum(bets$pnl) / se,
             stringsAsFactors = FALSE)
}

# --- Calibration: day-blocked 5-fold cross-fitted Platt scaling ------------
# One observation per game: home_winner ~ logit(model_prob_home). Days are
# split into 5 contiguous blocks; each block's calibration is fit on the
# other 4 blocks only. Returns df with prob_home/prob_away replaced by the
# cross-fitted calibrated probabilities, plus diagnostics.
platt_crossfit <- function(d) {
  dates <- sort(unique(d$officialDate))
  folds <- cut(seq_along(dates), breaks = 5, labels = FALSE)  # contiguous blocks
  fold_of_date <- setNames(folds, dates)
  d$fold <- fold_of_date[d$officialDate]
  clip <- function(p) pmin(pmax(p, 1e-6), 1 - 1e-6)
  d$logit_p <- qlogis(clip(d$model_prob_home))
  d$cal_prob_home <- NA_real_
  for (f in 1:5) {
    train <- d[d$fold != f, ]
    fit <- suppressWarnings(glm(home_winner ~ logit_p, data = train, family = binomial()))
    d$cal_prob_home[d$fold == f] <- as.numeric(predict(
      fit, newdata = d[d$fold == f, ], type = "response"))
    message(sprintf("Platt fold %d: intercept %.3f, slope %.3f (train days %d, held-out days %d)",
                    f, coef(fit)[1], coef(fit)[2],
                    length(unique(train$officialDate)),
                    length(unique(d$officialDate[d$fold == f]))))
  }
  # Cross-fitted calibration diagnostics (raw vs calibrated, same held-out preds).
  logloss <- function(p, y) -mean(y * log(clip(p)) + (1 - y) * log(1 - clip(p)))
  brier <- function(p, y) mean((p - y)^2)
  message(sprintf(paste0("Calibration diagnostics (cross-fitted, 360 games): ",
                         "log loss raw %.4f -> calibrated %.4f; ",
                         "Brier raw %.4f -> calibrated %.4f"),
                  logloss(d$model_prob_home, d$home_winner),
                  logloss(d$cal_prob_home, d$home_winner),
                  brier(d$model_prob_home, d$home_winner),
                  brier(d$cal_prob_home, d$home_winner)))
  d$prob_home <- d$cal_prob_home
  d$prob_away <- 1 - d$cal_prob_home
  d
}

# --- Run the strategy grid -------------------------------------------------
df$prob_home <- df$model_prob_home
df$prob_away <- df$model_prob_away

thresholds <- c(0.00, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10)
kelly_thresholds <- c(0.00, 0.02, 0.03, 0.05)
kelly_fracs <- c(1.0, 0.5, 0.25)

results <- list()
run_and_record <- function(name, data, threshold, sizing, kelly_frac, calibrated) {
  res <- run_strategy(data, threshold, sizing, kelly_frac)
  m <- strategy_metrics(name, sizing, threshold, kelly_frac, calibrated, res)
  message(sprintf(paste0("%-28s bets %3d | staked $%7.2f | gross $%+7.2f | fees $%6.2f | ",
                         "NET $%+7.2f | ROI %+.1f%% | win %.3f | z %+.2f"),
                  name, m$bets, m$staked, m$pnl_gross, m$fees, m$pnl_net,
                  100 * m$roi_net, m$win_rate, m$z_score))
  list(metrics = m, res = res)
}

message("\n== Baseline reproduction check (prop, threshold 0, raw probs) ==")
base <- run_and_record("baseline_prop_t0", df, 0.00, "prop", NA, FALSE)
results[[length(results) + 1]] <- base$metrics

message("\n== 1. Edge-threshold grid, proportional allocation, raw probs ==")
for (th in thresholds) {
  if (th == 0) next  # baseline above
  r <- run_and_record(sprintf("prop_t%d", round(th * 100)), df, th, "prop", NA, FALSE)
  results[[length(results) + 1]] <- r$metrics
}

message("\n== 2. Kelly sizing (cap $7.50, no redistribution), raw probs ==")
for (kf in kelly_fracs) {
  for (th in kelly_thresholds) {
    r <- run_and_record(sprintf("kelly%s_t%d",
                                if (kf == 1.0) "_full" else if (kf == 0.5) "_half" else "_quarter",
                                round(th * 100)),
                        df, th, "kelly", kf, FALSE)
    results[[length(results) + 1]] <- r$metrics
  }
}

message("\n== 4. Calibration variant: cross-fitted Platt scaling ==")
df_cal <- platt_crossfit(df)
cal_runs <- list()
for (th in thresholds) {
  r <- run_and_record(sprintf("cal_prop_t%d", round(th * 100)), df_cal, th, "prop", NA, TRUE)
  results[[length(results) + 1]] <- r$metrics
  cal_runs[[sprintf("t%d", round(th * 100))]] <- r$res
}
for (kf in kelly_fracs) {
  for (th in kelly_thresholds) {
    r <- run_and_record(sprintf("cal_kelly%s_t%d",
                                if (kf == 1.0) "_full" else if (kf == 0.5) "_half" else "_quarter",
                                round(th * 100)),
                        df_cal, th, "kelly", kf, TRUE)
    results[[length(results) + 1]] <- r$metrics
    cal_runs[[sprintf("kelly%s_t%d",
                      if (kf == 1.0) "_full" else if (kf == 0.5) "_half" else "_quarter",
                      round(th * 100))]] <- r$res
  }
}

comparison <- do.call(rbind, results)
comparison <- comparison[order(-comparison$pnl_net), ]
write.csv(comparison, file.path(DATA_DIR, "strategy_comparison_r.csv"),
          row.names = FALSE, quote = FALSE, na = "")

# Baseline reproduction check vs backtest.R's recorded outputs.
py_bets_path <- file.path(DATA_DIR, "bets_r.csv")
if (file.exists(py_bets_path)) {
  old <- read.csv(py_bets_path, stringsAsFactors = FALSE)
  message(sprintf(paste0("COMPARE baseline vs backtest.R bets_r.csv (gross, no fees): ",
                         "bets %d vs %d; staked $%.2f vs $%.2f; P&L $%+.2f vs $%+.2f"),
                  base$metrics$bets, nrow(old),
                  base$metrics$staked, sum(old$stake),
                  base$metrics$pnl_gross, sum(old$pnl)))
}

# --- Recommended strategy outputs -----------------------------------------
rec_data <- if (RECOMMENDATION$calibrated) df_cal else df
rec_name <- sprintf("RECOMMENDED: sizing=%s threshold=%.2f kelly_frac=%s calibrated=%s",
                    RECOMMENDATION$sizing, RECOMMENDATION$threshold,
                    if (RECOMMENDATION$sizing == "kelly") as.character(RECOMMENDATION$kelly_frac) else "n/a",
                    RECOMMENDATION$calibrated)
message(sprintf("\n== %s ==", rec_name))
rec <- run_strategy(rec_data, RECOMMENDATION$threshold,
                    RECOMMENDATION$sizing, RECOMMENDATION$kelly_frac)
rec_bets <- rec$bets
if (RECOMMENDATION$calibrated) {
  # Keep the raw model prob alongside the calibrated prob actually bet on.
  rec_bets$calibrated_prob <- rec_bets$model_prob
  raw_lookup <- df[, c("gamePk", "officialDate", "model_prob_home", "model_prob_away")]
  rec_bets <- merge(rec_bets, raw_lookup, by = c("gamePk", "officialDate"),
                    all.x = TRUE, sort = FALSE)
  rec_bets$model_prob <- ifelse(rec_bets$side == "home",
                                round(rec_bets$model_prob_home, 4),
                                round(rec_bets$model_prob_away, 4))
  rec_bets$model_prob_home <- NULL; rec_bets$model_prob_away <- NULL
  rec_bets <- rec_bets[, c("officialDate", "gamePk", "team", "side", "model_prob",
                           "calibrated_prob", "market_price", "edge", "stake",
                           "contracts", "fee", "won", "pnl_gross", "pnl")]
}
write.csv(rec_bets, file.path(DATA_DIR, "bets_v3_r.csv"),
          row.names = FALSE, quote = FALSE, na = "")
write.csv(rec$daily, file.path(DATA_DIR, "daily_pnl_v3_r.csv"),
          row.names = FALSE, quote = FALSE, na = "")
rec_m <- strategy_metrics(rec_name, RECOMMENDATION$sizing, RECOMMENDATION$threshold,
                          RECOMMENDATION$kelly_frac, RECOMMENDATION$calibrated, rec)
print(rec_m, row.names = FALSE)
message("\nRecommended daily P&L (net of fees):")
print(rec$daily, row.names = FALSE)

message("\nWrote data/strategy_comparison_r.csv, data/bets_v3_r.csv, data/daily_pnl_v3_r.csv")
