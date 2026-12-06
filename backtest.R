#!/usr/bin/env Rscript
# backtest.R — hypothetical $30/day betting backtest vs Kalshi first-pitch
# prices. A line-for-line port of backtest.py.
#
# Rules (documented in REPORT.md):
#   - Each day in September 2026 starts with a fresh $30 pool. Unspent money
#     does NOT roll over to the next day.
#   - For each game, edge_home = model_prob_home - home YES price;
#     edge_away = model_prob_away - away YES price. Only positive edges are bet.
#   - The day's $30 is split across that day's positive-edge bets in proportion
#     to edge size: stake_i = 30 * edge_i / sum(edges).
#   - A YES contract costs the market price (dollars) and pays $1 if the team
#     wins, $0 otherwise. Buying stake/price contracts: profit if the team wins
#     is stake * (1 - price) / price; if it loses, the stake is lost.
#   - No fees, no slippage, no limits, no hedging. Purely hypothetical.
#
# Inputs (defaults; override with trailing args):
#   data/sept_predictions_r.csv (falls back to sept_predictions.csv),
#   data/kalshi_prices.csv
# Outputs (suffixed _r so the Python outputs are preserved for comparison):
#   data/bets_r.csv (per game), data/daily_pnl_r.csv (per day)
#
# Usage:  Rscript backtest.R [sept_predictions_r.csv] [kalshi_prices.csv]
# Requires: dplyr (left_join)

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

args <- commandArgs(trailingOnly = TRUE)
pred_path <- if (length(args) >= 1) args[1] else file.path(DATA_DIR, "sept_predictions_r.csv")
kal_path <- if (length(args) >= 2) args[2] else file.path(DATA_DIR, "kalshi_prices.csv")
if (!file.exists(pred_path)) pred_path <- file.path(DATA_DIR, "sept_predictions.csv")

pred <- read.csv(pred_path, stringsAsFactors = FALSE)
kal <- read.csv(kal_path, stringsAsFactors = FALSE)
df <- left_join(pred, kal, by = c("gamePk", "officialDate", "home_abbr", "away_abbr"))
message(sprintf("September games: %d; with Kalshi prices: %d",
                nrow(df), sum(!is.na(df$home_price))))

df$edge_home <- df$model_prob_home - df$home_price
df$edge_away <- df$model_prob_away - df$away_price

bets <- list(); daily_rows <- list()
for (date in sort(unique(df$officialDate))) {
  day <- df[df$officialDate == date, ]
  cands <- list()
  for (i in seq_len(nrow(day))) {
    g <- day[i, ]
    if (!is.na(g$home_price) && !is.na(g$edge_home) && g$edge_home > 0) {
      cands[[length(cands) + 1]] <- list(gamePk = g$gamePk, team = g$home_abbr,
                                         side = "home", price = g$home_price,
                                         edge = g$edge_home,
                                         model_prob = g$model_prob_home,
                                         won = as.logical(g$home_winner))
    }
    if (!is.na(g$away_price) && !is.na(g$edge_away) && g$edge_away > 0) {
      cands[[length(cands) + 1]] <- list(gamePk = g$gamePk, team = g$away_abbr,
                                         side = "away", price = g$away_price,
                                         edge = g$edge_away,
                                         model_prob = g$model_prob_away,
                                         won = !as.logical(g$home_winner))
    }
  }
  total_edge <- sum(vapply(cands, function(c) c$edge, numeric(1)))
  day_staked <- 0.0; day_pnl <- 0.0
  for (c in cands) {
    stake <- 30.0 * c$edge / total_edge
    contracts <- stake / c$price
    pnl <- if (c$won) contracts * (1 - c$price) else -stake
    day_staked <- day_staked + stake
    day_pnl <- day_pnl + pnl
    bets[[length(bets) + 1]] <- list(officialDate = date, gamePk = c$gamePk,
                                     team = c$team, side = c$side,
                                     model_prob = round(c$model_prob, 4),
                                     market_price = round(c$price, 4),
                                     edge = round(c$edge, 4),
                                     stake = round(stake, 2),
                                     contracts = round(contracts, 2),
                                     won = as.integer(c$won),
                                     pnl = round(pnl, 2))
  }
  daily_rows[[length(daily_rows) + 1]] <- list(date = date, games = nrow(day),
                                               bets = length(cands),
                                               staked = round(day_staked, 2),
                                               pnl = round(day_pnl, 2),
                                               unspent = round(30.0 - day_staked, 2))
}

bets_df <- do.call(rbind, lapply(bets, as.data.frame, stringsAsFactors = FALSE))
daily <- do.call(rbind, lapply(daily_rows, as.data.frame, stringsAsFactors = FALSE))
write.csv(bets_df, file.path(DATA_DIR, "bets_r.csv"),
          row.names = FALSE, quote = FALSE, na = "")
write.csv(daily, file.path(DATA_DIR, "daily_pnl_r.csv"),
          row.names = FALSE, quote = FALSE, na = "")

# Totals use the ROUNDED per-bet columns, exactly as in the Python version.
total_staked <- sum(bets_df$stake)
total_pnl <- sum(bets_df$pnl)
message(sprintf("\nBets placed: %d across %d days", nrow(bets_df), sum(daily$bets > 0)))
message(sprintf("Total staked: $%.2f | Total P&L: $%+.2f", total_staked, total_pnl))
message(sprintf("ROI on staked: %+.1f%% | ROI on $810 pool (27 x $30): %+.1f%%",
                100 * total_pnl / total_staked, 100 * total_pnl / 810))
message(sprintf("Bet win rate: %.3f (mean market price of bets: %.3f)",
                mean(bets_df$won), mean(bets_df$market_price)))
message(sprintf("Best day: %s $%+.2f | Worst day: %s $%+.2f",
                daily$date[which.max(daily$pnl)], max(daily$pnl),
                daily$date[which.min(daily$pnl)], min(daily$pnl)))
message("\nDaily P&L:")
print(daily, row.names = FALSE)
message("\nBiggest wins:")
print(head(bets_df[order(-bets_df$pnl), c("officialDate", "team", "market_price", "stake", "pnl")], 5),
      row.names = FALSE)
message("\nBiggest losses:")
print(head(bets_df[order(bets_df$pnl), c("officialDate", "team", "market_price", "stake", "pnl")], 5),
      row.names = FALSE)

# Comparison vs the Python v2 backtest, when present.
py_bets_path <- file.path(DATA_DIR, "bets.csv")
if (file.exists(py_bets_path)) {
  py_bets <- read.csv(py_bets_path, stringsAsFactors = FALSE)
  py_daily <- read.csv(file.path(DATA_DIR, "daily_pnl.csv"), stringsAsFactors = FALSE)
  message(sprintf(paste0("COMPARE vs Python bets.csv: bets R %d vs py %d; staked R $%.2f vs py $%.2f; ",
                         "P&L R $%+.2f vs py $%+.2f (diff $%+.2f); ROI R %+.1f%% vs py %+.1f%%"),
                  nrow(bets_df), nrow(py_bets),
                  total_staked, sum(py_bets$stake),
                  total_pnl, sum(py_bets$pnl), total_pnl - sum(py_bets$pnl),
                  100 * total_pnl / total_staked,
                  100 * sum(py_bets$pnl) / sum(py_bets$stake)))
}
