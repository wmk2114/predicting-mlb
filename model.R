#!/usr/bin/env Rscript
# model.R — train the home-win probability model and predict September 2026.
# A line-for-line port of model.py (v2: 106 features).
#
# Model: XGBoost classifier (gradient boosting) on point-in-time features.
# Training data: 2024 + 2025 seasons and 2026-04-01..2026-08-31, all with
# features computed strictly from data before each game (see
# build_features.R). September 2026 is a pure out-of-sample holdout with
# features frozen Aug 31.
#
# Validation: fit on games <= 2026-07-31, validate on August 2026 (early
# stopping picks the tree count); then refit on all pre-September data with
# that tree count and predict September.
#
# Reproducibility note: the Python run sets no random seed, so its
# subsample/colsample draws are unseeded. This R port sets seed 42 so the R
# run is reproducible; small differences vs the Python metrics are expected
# from this and from RNG differences between the two XGBoost bindings, not
# from any feature difference.
#
# Inputs (defaults; override with trailing args):
#   data/features_train_r.csv, data/features_sept_r.csv
#   (falls back to the Python features_train.csv / features_sept.csv if the
#   _r files are not present)
# Outputs (suffixed _r so the Python outputs are preserved for comparison):
#   model/xgb_model_r.json, model/validation_metrics_r.json,
#   model/sept_metrics_r.json, model/feature_importance_r.csv,
#   data/sept_predictions_r.csv
#
# Usage:  Rscript model.R [features_train_r.csv] [features_sept_r.csv]
# Requires: xgboost, jsonlite

suppressPackageStartupMessages({
  library(xgboost)
  library(jsonlite)
})

SCRIPT_DIR <- (function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f)) dirname(normalizePath(sub("^--file=", "", f[1])))
  else getwd()
})()
DATA_DIR <- file.path(SCRIPT_DIR, "data")
MODEL_DIR <- file.path(SCRIPT_DIR, "model")
dir.create(MODEL_DIR, recursive = TRUE, showWarnings = FALSE)

args <- commandArgs(trailingOnly = TRUE)
train_path <- if (length(args) >= 1) args[1] else file.path(DATA_DIR, "features_train_r.csv")
sept_path <- if (length(args) >= 2) args[2] else file.path(DATA_DIR, "features_sept_r.csv")
if (!file.exists(train_path)) train_path <- file.path(DATA_DIR, "features_train.csv")
if (!file.exists(sept_path)) sept_path <- file.path(DATA_DIR, "features_sept.csv")
message(sprintf("train file: %s", train_path))
message(sprintf("sept file:  %s", sept_path))

DROP <- c("gamePk", "officialDate", "season", "venue_id", "home_abbr", "away_abbr",
          "home_team_id", "away_team_id", "home_winner")

metrics <- function(y, p) {
  p <- pmin(pmax(p, 1e-6), 1 - 1e-6)
  list(log_loss = round(mean(-(y * log(p) + (1 - y) * log(1 - p))), 4),
       brier = round(mean((p - y)^2), 4),
       accuracy = round(mean((p > 0.5) == (y == 1)), 4),
       n = length(y), home_win_rate = round(mean(y), 4))
}

calibration <- function(y, p, bins = 10) {
  edges <- as.numeric(quantile(p, probs = seq(0, 1, length.out = bins + 1), type = 7))
  edges[1] <- 0.0; edges[length(edges)] <- 1.0
  out <- list()
  for (i in seq_len(bins)) {
    m <- if (i > 1) (p > edges[i]) & (p <= edges[i + 1]) else
      (p >= edges[i]) & (p <= edges[i + 1])
    if (sum(m) == 0) next
    out[[length(out) + 1]] <- list(bin = sprintf("%.2f-%.2f", edges[i], edges[i + 1]),
                                   n = sum(m),
                                   mean_pred = round(mean(p[m]), 3),
                                   actual_rate = round(mean(y[m]), 3))
  }
  out
}

train <- read.csv(train_path, stringsAsFactors = FALSE)
sept <- read.csv(sept_path, stringsAsFactors = FALSE)
feats <- setdiff(names(train), DROP)
message(sprintf("%d features; train=%d, sept=%d", length(feats), nrow(train), nrow(sept)))

val_mask <- train$officialDate >= "2026-08-01"
tr <- train[!val_mask, ]; va <- train[val_mask, ]
message(sprintf("validation split: fit on %d games (<= Jul 2026), validate on %d Aug 2026 games",
                nrow(tr), nrow(va)))

set.seed(42)
params <- list(objective = "binary:logistic", eval_metric = "logloss",
               max_depth = 3, eta = 0.04, subsample = 0.8,
               colsample_bytree = 0.8, min_child_weight = 15, lambda = 2.0,
               seed = 42)
dtr <- xgb.DMatrix(as.matrix(tr[, feats]), label = tr$home_winner)
dva <- xgb.DMatrix(as.matrix(va[, feats]), label = va$home_winner)
clf <- xgb.train(params, dtr, nrounds = 2000,
                 evals = list(val = dva),
                 early_stopping_rounds = 50, verbose = 0)
# xgboost >= 2.x stores the early-stopping result as booster attributes, not
# as $best_iteration (which is NULL); the value is 0-based, like Python's
# best_iteration, so the best model uses best_iteration + 1 trees.
best_iter <- as.integer(xgb.attr(clf, "best_iteration"))
message(sprintf("early stopping best iteration: %d", best_iter))
va_pred <- as.numeric(predict(clf, dva, iterationrange = c(1, best_iter + 1)))
val_metrics <- metrics(va$home_winner, va_pred)
val_metrics$best_iteration <- as.integer(best_iter)
val_metrics$calibration <- calibration(va$home_winner, va_pred)
message("August 2026 validation:")
message(toJSON(val_metrics, pretty = TRUE, auto_unbox = TRUE))

# Baselines on the validation slice
base_rate <- mean(tr$home_winner)
message(sprintf("Validation baselines: always-home accuracy: %.4f | constant base-rate log loss: %.4f",
                mean(va$home_winner),
                mean(-(va$home_winner * log(base_rate) + (1 - va$home_winner) * log(1 - base_rate)))))

# Final fit on all pre-September data
n_final <- max(as.integer(best_iter) + 1, 50)
final <- xgb.train(params, xgb.DMatrix(as.matrix(train[, feats]), label = train$home_winner),
                   nrounds = n_final, verbose = 0)
xgb.save(final, file.path(MODEL_DIR, "xgb_model_r.json"))

sept_pred <- as.numeric(predict(final, xgb.DMatrix(as.matrix(sept[, feats]))))
sept_metrics <- metrics(sept$home_winner, sept_pred)
sept_metrics$calibration <- calibration(sept$home_winner, sept_pred)
sept_metrics$features <- feats
message("September 2026 holdout:")
message(toJSON(sept_metrics, pretty = TRUE, auto_unbox = TRUE))
message(sprintf("September baselines: always-home accuracy: %.4f | constant train base-rate log loss: %.4f | constant train base-rate brier: %.4f",
                mean(sept$home_winner),
                mean(-(sept$home_winner * log(mean(train$home_winner)) +
                       (1 - sept$home_winner) * log(1 - mean(train$home_winner)))),
                mean((mean(train$home_winner) - sept$home_winner)^2)))

imp <- xgb.importance(model = final)
imp <- imp[order(-imp$Gain), ]
write.csv(data.frame(feature = imp$Feature, gain = imp$Gain),
          file.path(MODEL_DIR, "feature_importance_r.csv"), row.names = FALSE)
message("Top 10 features by gain:")
print(head(data.frame(feature = imp$Feature, gain = round(imp$Gain, 4)), 10),
      row.names = FALSE)

writeLines(toJSON(val_metrics, pretty = TRUE, auto_unbox = TRUE),
           file.path(MODEL_DIR, "validation_metrics_r.json"))
writeLines(toJSON(sept_metrics, pretty = TRUE, auto_unbox = TRUE),
           file.path(MODEL_DIR, "sept_metrics_r.json"))

out <- sept[, c("gamePk", "officialDate", "home_abbr", "away_abbr", "home_winner")]
out$model_prob_home <- round(sept_pred, 4)
out$model_prob_away <- round(1 - sept_pred, 4)
write.csv(out, file.path(DATA_DIR, "sept_predictions_r.csv"),
          row.names = FALSE, quote = FALSE, na = "")
message(sprintf("sept_predictions_r.csv: %d games; mean model home prob %.3f",
                nrow(out), mean(out$model_prob_home)))

# Comparison vs the Python v2 outputs, when present.
py_path <- file.path(MODEL_DIR, "sept_metrics.json")
if (file.exists(py_path)) {
  py <- fromJSON(py_path)
  message(sprintf("COMPARE vs Python sept_metrics.json: log_loss R %.4f vs py %.4f (diff %+.4f); brier R %.4f vs py %.4f (diff %+.4f); accuracy R %.4f vs py %.4f (diff %+.4f)",
                  sept_metrics$log_loss, py$log_loss, sept_metrics$log_loss - py$log_loss,
                  sept_metrics$brier, py$brier, sept_metrics$brier - py$brier,
                  sept_metrics$accuracy, py$accuracy, sept_metrics$accuracy - py$accuracy))
}
py_pred_path <- file.path(DATA_DIR, "sept_predictions.csv")
if (file.exists(py_pred_path)) {
  py_pred <- read.csv(py_pred_path, stringsAsFactors = FALSE)
  m <- merge(out, py_pred, by = "gamePk", suffixes = c("_r", "_py"))
  d <- abs(m$model_prob_home_r - m$model_prob_home_py)
  message(sprintf("COMPARE vs Python sept_predictions.csv: %d games; mean abs prob diff %.4f; max abs prob diff %.4f; corr %.4f",
                  nrow(m), mean(d), max(d), cor(m$model_prob_home_r, m$model_prob_home_py)))
}
