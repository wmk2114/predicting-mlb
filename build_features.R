#!/usr/bin/env Rscript
# build_features.R — point-in-time features for MLB games with strict
# leakage discipline. A line-for-line port of build_features.py (v2, 115
# columns / 106 model features: 46 original team/pitcher/park/weather +
# 60 hitter features).
#
# LEAKAGE RULES (per the project brief, enforced here):
#   1. No September 2026 game data anywhere in training or in September
#      features. For September games, ALL trailing/state features are
#      FROZEN at the state after the last game of August 31, 2026.
#      September games never update state.
#   2. No full-season 2026 aggregates as features. Every "season-to-date"
#      feature is computed only from games strictly before the target game
#      (training games) or on/before Aug 31, 2026 (September games).
#   3. Training-game features are point-in-time: computed from data strictly
#      before each training game (chronological pass; state updates only
#      after the game's features are snapshotted).
#   4. Park factor uses 2024-2025 data only (no 2026 data at all).
#   5. Dropped features: rest days / days since last start. For a September
#      game these would require September dates; frozen values would be stale
#      and misleading, so they are excluded entirely rather than fudged.
#   6. Weather at first pitch and day/night are properties of the game itself
#      (known at first pitch), not of other games, so they are used as-is.
#
#   HITTER FEATURES (added Dec 2026) - leakage rules for the new features:
#   7. Team trailing batting, lineup trailing OPS, batter season-to-date and
#      trailing-window (last-10-games, last-30-days) aggregates, and all
#      platoon / home-away splits are computed in the same chronological
#      point-in-time pass: a game's features are snapshotted from state built
#      only from earlier games, then state is updated with that game.
#      For September games the whole hitter state (team batting state AND
#      per-batter state) is FROZEN at the end of Aug 31, 2026 - September
#      games never update it, exactly like the existing team/pitcher state.
#   8. Lineup COMPOSITION (which 9 batters start) for a game comes from that
#      game's own boxscore, but is a pre-game known - like the probable
#      pitcher - and is used only to select whose (frozen / prior) trailing
#      stats to aggregate. No batting performance from the target game itself
#      ever enters its own features.
#   9. Batter-vs-pitcher (BvP) history uses ONLY seasons strictly before the
#      target game's season (2024-25 only for every 2026 game, Sept included):
#      the vsPlayer endpoint's career-total split ignores the season param
#      and would leak, so it is never stored or used; only its per-season
#      splits are used, filtered to prior seasons. In-season 2026 matchups
#      are therefore NOT reflected - a deliberate, conservative choice.
#  10. Platoon splits are STARTER-HANDEDNESS PROXIES, not true PA-level
#      splits (see notes in fetch_mlb_data.R): the API exposes no cheap
#      true batter-vs-LHP / pitcher-vs-LHB split. A batter's "vs LHP/RHP"
#      bucket is the games he played when the opposing STARTING pitcher
#      threw L/R; a pitcher's "vs LHB/RHB" OPS-allowed is aggregated from
#      BvP pair histories grouped by batter batSide, prior seasons only.
#      Both are labelled as proxies in the feature names/comments below.
#  11. OPS PROXY formula (from basic counting stats only; the API's own
#      'ops' field is not used, so the formula is reproducible from the
#      stored logs): singles = H - 2B - 3B - HR; TB = 1B + 2*2B + 3*3B
#      + 4*HR; OBP = (H + BB + HBP) / (AB + BB + HBP + SF);
#      SLG = TB / AB; OPS = OBP + SLG. Undefined (AB == 0 or the OBP
#      denominator == 0) -> league-average OPS (LG_OPS) after shrinkage.
#      Shrinkage: shrunk_OPS = (OPS * PA + LG_OPS * PRIOR_PA) / (PA +
#      PRIOR_PA), with PRIOR_PA = 20 for trailing-10-game windows,
#      50 for season-to-date, 30 for BvP histories. A batter with no
#      prior PA gets LG_OPS and is counted in the lineup_missing share.
#  12. Park factors stay 2024-2025 only (unchanged).
#
# Inputs (all under data/, produced by the fetch scripts):
#   games.csv, pitcher_starts.csv, weather/*.csv, hitter_logs.csv,
#   lineups.csv, people.csv, bvp.csv
# Outputs (suffixed _r so the Python outputs are preserved for comparison):
#   data/features_train_r.csv - games with officialDate <= 2026-08-31, with target
#   data/features_sept_r.csv  - games 2026-09-01..27, frozen Aug-31 features, with target
#
# Usage:  Rscript build_features.R
# Requires: lubridate (time zones), dplyr (aggregation helpers).
#   Only base R + lubridate + dplyr are used.

suppressPackageStartupMessages({
  library(lubridate)
  library(dplyr)
})

SCRIPT_DIR <- (function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f)) dirname(normalizePath(sub("^--file=", "", f[1])))
  else getwd()
})()
DATA_DIR <- file.path(SCRIPT_DIR, "data")

FREEZE_DATE <- "2026-08-31"  # last date whose games may inform September features
SEPT_START <- "2026-09-01"
SEPT_END <- "2026-09-27"

# League-average starter fallbacks (used only when a pitcher has no prior starts).
LG_ERA <- 4.30; LG_WHIP <- 1.30; LG_K9 <- 8.5; LG_IP <- 5.3
# League-average OPS proxy (approx. MLB 2024-25, from the fetched hitter logs).
LG_OPS <- 0.720
# Shrinkage prior weights (in PA) for OPS-proxy estimates.
PRIOR_PA_L10 <- 20; PRIOR_PA_SEASON <- 50; PRIOR_PA_BVP <- 30

BAT_SUM_FIELDS <- c("atBats", "hits", "doubles", "triples", "homeRuns", "runs",
                    "baseOnBalls", "hitByPitch", "strikeOuts", "sacFlies",
                    "plateAppearances", "totalBases")
BVP_SUM_FIELDS <- c("atBats", "hits", "doubles", "triples", "homeRuns",
                    "baseOnBalls", "hitByPitch", "sacFlies", "plateAppearances")

`%||%` <- function(a, b) if (is.null(a)) b else a

# ---------------------------------------------------------------- helpers ---
ops_proxy <- function(s) {
  # OPS proxy from summed counting stats (see header rule 11).
  # Returns NULL when undefined (no AB or no OBP denominator).
  ab <- s[["atBats"]]
  if (is.null(ab) || is.na(ab) || ab <= 0) return(NULL)
  denom <- ab + s[["baseOnBalls"]] + s[["hitByPitch"]] + s[["sacFlies"]]
  if (is.na(denom) || denom <= 0) return(NULL)
  singles <- s[["hits"]] - s[["doubles"]] - s[["triples"]] - s[["homeRuns"]]
  tb <- singles + 2 * s[["doubles"]] + 3 * s[["triples"]] + 4 * s[["homeRuns"]]
  obp <- (s[["hits"]] + s[["baseOnBalls"]] + s[["hitByPitch"]]) / denom
  obp + tb / ab
}

shrink_ops <- function(ops, pa, prior_pa) {
  # Shrink an OPS estimate toward LG_OPS; no PA -> LG_OPS exactly.
  if (is.null(ops) || is.na(pa) || pa <= 0) return(LG_OPS)
  (ops * pa + LG_OPS * prior_pa) / (pa + prior_pa)
}

zero_bat <- function() {
  s <- rep(0, length(BAT_SUM_FIELDS))
  names(s) <- BAT_SUM_FIELDS
  s
}

sum_bat <- function(rows) {
  # Sum a list of batting-stat vectors over BAT_SUM_FIELDS.
  if (length(rows) == 0) return(zero_bat())
  m <- do.call(rbind, rows)
  colSums(m[, BAT_SUM_FIELDS, drop = FALSE])
}

# MLB team IDs by league/division (Stats API ids).
AL_IDS <- c(108, 110, 111, 114, 116, 117, 118, 133, 136, 139, 140, 141, 142, 145, 147)
DIVISION_OF <- c(
  "110" = "ALE", "111" = "ALE", "147" = "ALE", "139" = "ALE", "141" = "ALE",
  "145" = "ALC", "114" = "ALC", "116" = "ALC", "118" = "ALC", "142" = "ALC",
  "133" = "ALW", "117" = "ALW", "108" = "ALW", "136" = "ALW", "140" = "ALW",
  "144" = "NLE", "146" = "NLE", "121" = "NLE", "143" = "NLE", "120" = "NLE",
  "112" = "NLC", "113" = "NLC", "158" = "NLC", "134" = "NLC", "138" = "NLC",
  "109" = "NLW", "115" = "NLW", "119" = "NLW", "135" = "NLW", "137" = "NLW"
)
same_division <- function(a, b) {
  # Mirrors Python: DIVISION_OF.get(a) == DIVISION_OF.get(b); two unknown
  # teams (both NA) count as the same division.
  da <- DIVISION_OF[as.character(a)]; db <- DIVISION_OF[as.character(b)]
  if (is.na(da) && is.na(db)) return(TRUE)
  !is.na(da) && !is.na(db) && da == db
}

# Venue -> tz, copied from fetch_weather.py (sourcing that script would run
# its fetch loop, so the mapping is duplicated here; keep the two in sync).
VENUE_TZ <- c(
  "2529" = "America/Los_Angeles", "4705" = "America/New_York",
  "15" = "America/Phoenix", "2" = "America/New_York", "3" = "America/New_York",
  "17" = "America/Chicago", "2602" = "America/New_York", "5" = "America/New_York",
  "19" = "America/Denver", "4" = "America/Chicago", "2394" = "America/Detroit",
  "2392" = "America/Chicago", "7" = "America/Chicago", "1" = "America/Los_Angeles",
  "22" = "America/Los_Angeles", "4169" = "America/New_York", "32" = "America/Chicago",
  "3312" = "America/Chicago", "3289" = "America/New_York", "3313" = "America/New_York",
  "2681" = "America/New_York", "31" = "America/New_York", "2680" = "America/Los_Angeles",
  "680" = "America/Los_Angeles", "2395" = "America/Los_Angeles", "2889" = "America/Chicago",
  "12" = "America/New_York", "5325" = "America/Chicago", "14" = "America/Toronto",
  "3309" = "America/New_York", "10" = "America/Los_Angeles", "2397" = "Asia/Tokyo",
  "2523" = "America/New_York", "2735" = "America/New_York", "3949" = "America/Chicago",
  "5150" = "Asia/Seoul", "5340" = "America/Mexico_City", "5355" = "America/Los_Angeles",
  "5381" = "Europe/London", "5445" = "America/Chicago", "6130" = "America/New_York"
)

# ---------------------------------------------------------------- weather ---
load_weather <- function() {
  # venue_id -> list(hour_keys, temp_c, precip_mm, wind_kph, wind_dir_deg)
  wdir <- file.path(DATA_DIR, "weather")
  out <- new.env(hash = TRUE, parent = emptyenv())
  for (f in list.files(wdir, pattern = "\\.csv$")) {
    vid <- sub("\\.csv$", "", f)
    df <- read.csv(file.path(wdir, f), stringsAsFactors = FALSE)
    times <- as.POSIXct(df$time_utc, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
    out[[vid]] <- list(hour_keys = format(times, "%Y-%m-%d %H:00:00"),
                       temp_c = df$temp_c, precip_mm = df$precip_mm,
                       wind_kph = df$wind_kph, wind_dir_deg = df$wind_dir_deg)
  }
  out
}

# ---------------------------------------------------------------- pitchers --
pitcher_start_lists <- function(starts) {
  # pitcher_id -> data.frame of starts sorted by date (stable: ties keep
  # file order, matching Python's stable sort). Cumulative-sum columns from
  # the Python version are unused downstream and are not built here.
  starts$row_idx <- seq_len(nrow(starts))
  starts <- starts[order(starts$date, starts$row_idx), ]
  split(starts, starts$pitcher_id)
}

bvp_prior_by_pitcher <- function(bvp, people) {
  # Aggregate BvP pair-season rows into, per pitcher and per target-season
  # threshold, the batting sums of left-handed (batSide L) and right-handed
  # (batSide R) batters faced in seasons strictly before that threshold.
  # Switch hitters (S) are tracked separately and excluded from both L/R
  # aggregates. Returns a nested list {pitcher_id: {threshold: {L/R: sums}}}.
  # This is a TRUE PA-level split, but only at prior-season granularity.
  bat_side <- c()
  if (!is.null(people)) {
    bat_side <- setNames(people$batSide, as.character(people$person_id))
  }
  out <- list()
  if (is.null(bvp) || nrow(bvp) == 0) return(out)
  bvp$side <- unname(bat_side[as.character(bvp$batter_id)])
  bvp <- bvp[!is.na(bvp$side) & bvp$side %in% c("L", "R"), ]
  if (nrow(bvp) == 0) return(out)
  agg <- bvp %>%
    group_by(pitcher_id, side, season) %>%
    summarise(across(all_of(BVP_SUM_FIELDS), sum), .groups = "drop")
  # Per (pitcher, side): cumulative sums over seasons, then pick the value
  # at each threshold (seasons strictly before it).
  for (key in unique(paste(agg$pitcher_id, agg$side))) {
    sub <- agg[paste(agg$pitcher_id, agg$side) == key, ]
    sub <- sub[order(sub$season), ]
    pid <- as.character(sub$pitcher_id[1]); side <- sub$side[1]
    cum <- as.data.frame(lapply(sub[, BVP_SUM_FIELDS, drop = FALSE], cumsum))
    for (thr in c(2024, 2025, 2026, 2027)) {
      idx <- which(sub$season < thr)
      if (length(idx) == 0) next
      sums <- as.numeric(cum[max(idx), BVP_SUM_FIELDS])
      names(sums) <- BVP_SUM_FIELDS
      if (is.null(out[[pid]])) out[[pid]] <- list()
      thr_key <- as.character(thr)
      if (is.null(out[[pid]][[thr_key]])) {
        z <- rep(0, length(BVP_SUM_FIELDS)); names(z) <- BVP_SUM_FIELDS
        out[[pid]][[thr_key]] <- list("L" = z, "R" = z)
      }
      out[[pid]][[thr_key]][[side]] <- sums
    }
  }
  out
}

pitcher_features <- function(pdict, pid, cutoff_date, is_home = NULL, season = NULL,
                             bvp_prior = NULL) {
  # Trailing-5-start and season-to-date stats for a pitcher, using only
  # starts with date <= cutoff_date.
  #
  # Split features (Dec 2026):
  # - sp_era_loc_L5 / sp_whip_loc_L5: trailing-5 starts at the SAME location
  #   type as today's game (home starts for a home starter, road starts for
  #   a road starter), from pitcher_starts.csv isHome. Falls back to the
  #   overall trailing-5 values when the pitcher has no prior start at that
  #   location type (sp_loc_missing=1).
  # - sp_ops_vs_LHB/RHB_prior: OPS allowed to LHB / RHB, aggregated from
  #   BvP pair histories grouped by batter batSide, seasons strictly before
  #   the target game's season only (prior-season granularity), shrunk
  #   toward LG_OPS with a 100-PA prior. sp_bvp_pa_vs_*_prior is the raw
  #   prior-season PA behind each estimate (0 = no history, value = LG_OPS).
  base_missing <- list(sp_era_L5 = LG_ERA, sp_whip_L5 = LG_WHIP, sp_k9_L5 = LG_K9,
                       sp_ip_L5 = LG_IP, sp_era_season = LG_ERA, sp_whip_season = LG_WHIP,
                       sp_n_starts = 0, sp_missing = 1,
                       sp_era_loc_L5 = LG_ERA, sp_whip_loc_L5 = LG_WHIP,
                       sp_loc_n_starts = 0, sp_loc_missing = 1,
                       sp_ops_vs_LHB_prior = LG_OPS, sp_ops_vs_RHB_prior = LG_OPS,
                       sp_bvp_pa_vs_LHB_prior = 0, sp_bvp_pa_vs_RHB_prior = 0)
  if (!is.null(bvp_prior) && !is.null(pid) && !is.na(pid)) {
    thr <- if (!is.null(season)) season else 2026
    agg <- bvp_prior[[as.character(pid)]][[as.character(thr)]]
    if (!is.null(agg)) {
      for (side in c("L", "R")) {
        key <- if (side == "L") "sp_ops_vs_LHB_prior" else "sp_ops_vs_RHB_prior"
        pakey <- if (side == "L") "sp_bvp_pa_vs_LHB_prior" else "sp_bvp_pa_vs_RHB_prior"
        sums <- agg[[side]]
        pa <- sums[["plateAppearances"]]
        base_missing[[pakey]] <- pa
        base_missing[[key]] <- shrink_ops(ops_proxy(sums), pa, 100)
      }
    }
  }
  if (is.null(pid) || is.na(pid) || is.null(pdict[[as.character(pid)]])) {
    return(base_missing)
  }
  df <- pdict[[as.character(pid)]]
  sub <- df[df$date <= cutoff_date, ]
  if (nrow(sub) == 0) return(base_missing)
  last5 <- tail(sub, 5)
  outs5 <- sum(last5$outs)
  ip5 <- outs5 / 3.0
  era5 <- if (ip5 > 0) 9 * sum(last5$earned_runs) / ip5 else LG_ERA
  whip5 <- if (ip5 > 0) (sum(last5$hits) + sum(last5$walks)) / ip5 else LG_WHIP
  k9_5 <- if (ip5 > 0) 9 * sum(last5$strikeouts) / ip5 else LG_K9
  ip_gs <- ip5 / nrow(last5)
  tot_outs <- sum(sub$outs)
  tot_ip <- tot_outs / 3.0
  era_s <- if (tot_ip > 0) 9 * sum(sub$earned_runs) / tot_ip else LG_ERA
  whip_s <- if (tot_ip > 0) (sum(sub$hits) + sum(sub$walks)) / tot_ip else LG_WHIP
  out <- list(sp_era_L5 = era5, sp_whip_L5 = whip5, sp_k9_L5 = k9_5,
              sp_ip_L5 = ip_gs, sp_era_season = era_s, sp_whip_season = whip_s,
              sp_n_starts = nrow(sub), sp_missing = 0,
              sp_ops_vs_LHB_prior = base_missing$sp_ops_vs_LHB_prior,
              sp_ops_vs_RHB_prior = base_missing$sp_ops_vs_RHB_prior,
              sp_bvp_pa_vs_LHB_prior = base_missing$sp_bvp_pa_vs_LHB_prior,
              sp_bvp_pa_vs_RHB_prior = base_missing$sp_bvp_pa_vs_RHB_prior)
  if (is.null(is_home)) {
    out$sp_era_loc_L5 <- era5; out$sp_whip_loc_L5 <- whip5
    out$sp_loc_n_starts <- nrow(sub); out$sp_loc_missing <- 0
  } else {
    # which() drops NA isHome rows, matching Python (None == True/False is False).
    loc <- sub[which(sub$isHome == is_home), ]
    loc <- tail(loc, 5)
    if (nrow(loc) == 0) {
      out$sp_era_loc_L5 <- era5; out$sp_whip_loc_L5 <- whip5
      out$sp_loc_n_starts <- 0; out$sp_loc_missing <- 1
    } else {
      ip_loc <- sum(loc$outs) / 3.0
      out$sp_era_loc_L5 <- if (ip_loc > 0) 9 * sum(loc$earned_runs) / ip_loc else LG_ERA
      out$sp_whip_loc_L5 <- if (ip_loc > 0) (sum(loc$hits) + sum(loc$walks)) / ip_loc else LG_WHIP
      out$sp_loc_n_starts <- nrow(loc); out$sp_loc_missing <- 0
    }
  }
  out
}

# ------------------------------------------------------------- team state ---
# TeamState / PlayerBatState are environments so updates mutate by reference,
# mirroring the Python classes. Deques are plain lists, appended with c()
# and trimmed from the head (never modified in place, so the freeze deep
# copy below cannot alias live state).

new_team_state <- function() {
  e <- new.env(hash = TRUE, parent = emptyenv())
  e$last10 <- list()   # list of c(won, rs, ra, starter_er_against, is_home 0/1)
  e$w <- 0; e$l <- 0; e$rs <- 0; e$ra <- 0
  e$home_w <- 0; e$home_l <- 0; e$away_w <- 0; e$away_l <- 0
  e$streak <- 0
  e$bat_last10 <- list()
  e$bat_vs_hand <- list("L" = list(), "R" = list())
  e$bat_loc <- list("home" = list(), "away" = list())
  e$bat_season <- list()  # season (char) -> summed batting stats
  e
}

team_snapshot <- function(st) {
  n <- length(st$last10)
  if (n == 0) {
    return(list(win_pct_L10 = 0.5, rundiff_L10 = 0.0, rs_g_L10 = 4.5,
                ra_g_L10 = 4.5, bullpen_ra_g_L10 = 4.0, games_played = 0))
  }
  m <- do.call(rbind, st$last10)
  won <- sum(m[, 1]); rs <- sum(m[, 2]); ra <- sum(m[, 3]); starter_er <- sum(m[, 4])
  list(win_pct_L10 = won / n, rundiff_L10 = (rs - ra) / n,
       rs_g_L10 = rs / n, ra_g_L10 = ra / n,
       bullpen_ra_g_L10 = max(ra - starter_er, 0) / n,
       games_played = st$w + st$l)
}

team_season <- function(st) {
  gp <- st$w + st$l
  hgp <- st$home_w + st$home_l
  agp <- st$away_w + st$away_l
  list(win_pct_season = if (gp > 0) st$w / gp else 0.5,
       rundiff_g_season = if (gp > 0) (st$rs - st$ra) / gp else 0.0,
       home_win_pct = if (hgp > 0) st$home_w / hgp else 0.5,
       away_win_pct = if (agp > 0) st$away_w / agp else 0.5)
}

team_update <- function(st, won, rs, ra, starter_er_against, is_home) {
  st$last10 <- c(st$last10, list(c(won, rs, ra, starter_er_against, as.integer(is_home))))
  if (length(st$last10) > 10) st$last10 <- st$last10[-1]
  if (won) {
    st$w <- st$w + 1
    st$streak <- if (st$streak > 0) st$streak + 1 else 1
  } else {
    st$l <- st$l + 1
    st$streak <- if (st$streak < 0) st$streak - 1 else -1
  }
  st$rs <- st$rs + rs
  st$ra <- st$ra + ra
  if (is_home) {
    st$home_w <- st$home_w + won
    st$home_l <- st$home_l + (1 - won)
  } else {
    st$away_w <- st$away_w + won
    st$away_l <- st$away_l + (1 - won)
  }
  invisible(NULL)
}

team_bat_snapshot <- function(st, season, opp_hand, is_home) {
  ops_of <- function(rows, prior_pa) {
    s <- sum_bat(rows)
    shrink_ops(ops_proxy(s), s[["plateAppearances"]], prior_pa)
  }
  ops_or_lg <- function(rows, prior_pa) {
    if (length(rows) > 0) ops_of(rows, prior_pa) else LG_OPS
  }
  rows <- st$bat_last10
  hand_rows <- if (!is.na(opp_hand) && opp_hand %in% c("L", "R")) st$bat_vs_hand[[opp_hand]] else list()
  loc_rows <- st$bat_loc[[if (is_home) "home" else "away"]]
  s_all <- sum_bat(rows)
  s_sea <- st$bat_season[[as.character(season)]] %||% zero_bat()
  list(
    bat_ops_L10 = ops_or_lg(rows, PRIOR_PA_L10),
    bat_hr_g_L10 = if (length(rows) > 0) s_all[["homeRuns"]] / length(rows) else 0.0,
    bat_bb_g_L10 = if (length(rows) > 0) s_all[["baseOnBalls"]] / length(rows) else 0.0,
    bat_k_g_L10 = if (length(rows) > 0) s_all[["strikeOuts"]] / length(rows) else 0.0,
    bat_hits_g_L10 = if (length(rows) > 0) s_all[["hits"]] / length(rows) else 0.0,
    bat_ops_season = shrink_ops(ops_proxy(s_sea), s_sea[["plateAppearances"]], PRIOR_PA_SEASON),
    # split matched to TODAY's opposing starter hand / location; falls back
    # to the overall trailing-10 OPS when the split is empty
    bat_ops_vs_hand_L10 = if (length(hand_rows) > 0) ops_of(hand_rows, PRIOR_PA_L10) else ops_or_lg(rows, PRIOR_PA_L10),
    bat_vs_hand_n = length(hand_rows),
    bat_ops_loc_L10 = if (length(loc_rows) > 0) ops_of(loc_rows, PRIOR_PA_L10) else ops_or_lg(rows, PRIOR_PA_L10),
    bat_loc_n = length(loc_rows)
  )
}

team_bat_update <- function(st, sums, opp_hand, is_home, season) {
  st$bat_last10 <- c(st$bat_last10, list(sums))
  if (length(st$bat_last10) > 10) st$bat_last10 <- st$bat_last10[-1]
  if (!is.na(opp_hand) && opp_hand %in% c("L", "R")) {
    st$bat_vs_hand[[opp_hand]] <- c(st$bat_vs_hand[[opp_hand]], list(sums))
    if (length(st$bat_vs_hand[[opp_hand]]) > 10)
      st$bat_vs_hand[[opp_hand]] <- st$bat_vs_hand[[opp_hand]][-1]
  }
  loc_key <- if (is_home) "home" else "away"
  st$bat_loc[[loc_key]] <- c(st$bat_loc[[loc_key]], list(sums))
  if (length(st$bat_loc[[loc_key]]) > 10)
    st$bat_loc[[loc_key]] <- st$bat_loc[[loc_key]][-1]
  cur <- st$bat_season[[as.character(season)]] %||% zero_bat()
  st$bat_season[[as.character(season)]] <- cur + sums[BAT_SUM_FIELDS]
  invisible(NULL)
}

# ----------------------------------------------------------- player state ---
new_player_state <- function() {
  e <- new.env(hash = TRUE, parent = emptyenv())
  e$last10 <- list()   # list of list(date, sums, opp_hand, "home"/"away")
  e$last30d <- list()  # same tuples, up to 30 games
  e$vs_hand <- list("L" = list(), "R" = list())
  e$loc <- list("home" = list(), "away" = list())
  e$season <- NULL
  e$season_sums <- zero_bat()
  e
}

same_hand <- function(a, b) !is.na(a) && !is.na(b) && a == b

player_snapshot <- function(st, target_date, opp_hand, is_home, season = NULL) {
  rows <- st$last10
  cutoff30 <- format(as.Date(target_date) - 30, "%Y-%m-%d")
  rows30 <- Filter(function(r) r[[1]] > cutoff30, st$last30d)
  hand_rows <- if (!is.na(opp_hand) && opp_hand %in% c("L", "R"))
    Filter(function(r) same_hand(r[[3]], opp_hand), rows) else list()
  loc_key <- if (is_home) "home" else "away"
  loc_rows <- Filter(function(r) r[[4]] == loc_key, rows)
  ops_of <- function(rs, prior_pa) {
    s <- sum_bat(lapply(rs, function(r) r[[2]]))
    shrink_ops(ops_proxy(s), s[["plateAppearances"]], prior_pa)
  }
  base <- ops_of(rows, PRIOR_PA_L10)
  list(
    ops_L10 = base,
    ops_L30d = ops_of(rows30, PRIOR_PA_L10),
    # season-to-date only if the batter has played THIS season; otherwise
    # his stored sums belong to a prior season -> LG_OPS
    ops_season = if (!is.null(st$season) && !is.null(season) && st$season == season)
      shrink_ops(ops_proxy(st$season_sums), st$season_sums[["plateAppearances"]], PRIOR_PA_SEASON)
    else LG_OPS,
    ops_vs_hand_L10 = if (length(hand_rows) > 0) ops_of(hand_rows, PRIOR_PA_L10) else base,
    ops_loc_L10 = if (length(loc_rows) > 0) ops_of(loc_rows, PRIOR_PA_L10) else base,
    pa_L10 = sum(vapply(rows, function(r) r[[2]][["plateAppearances"]], numeric(1))),
    n_games_L10 = length(rows)
  )
}

player_update <- function(st, date, sums, opp_hand, is_home, season) {
  if (is.na(sums[["plateAppearances"]]) || sums[["plateAppearances"]] <= 0) return(invisible(NULL))
  if (is.null(st$season) || st$season != season) {
    st$season <- season
    st$season_sums <- zero_bat()
  }
  tup <- list(date, sums, opp_hand, if (is_home) "home" else "away")
  st$last10 <- c(st$last10, list(tup))
  if (length(st$last10) > 10) st$last10 <- st$last10[-1]
  st$last30d <- c(st$last30d, list(tup))
  if (length(st$last30d) > 30) st$last30d <- st$last30d[-1]
  if (!is.na(opp_hand) && opp_hand %in% c("L", "R")) {
    st$vs_hand[[opp_hand]] <- c(st$vs_hand[[opp_hand]], list(sums))
    if (length(st$vs_hand[[opp_hand]]) > 10)
      st$vs_hand[[opp_hand]] <- st$vs_hand[[opp_hand]][-1]
  }
  loc_key <- if (is_home) "home" else "away"
  st$loc[[loc_key]] <- c(st$loc[[loc_key]], list(sums))
  if (length(st$loc[[loc_key]]) > 10)
    st$loc[[loc_key]] <- st$loc[[loc_key]][-1]
  st$season_sums <- st$season_sums + sums[BAT_SUM_FIELDS]
  invisible(NULL)
}

# NOTE (faithful port): PlayerBatState$vs_hand / $loc are written by
# player_update but never read by player_snapshot, which derives its split
# rows from last10 instead — exactly as in the Python original.

# ------------------------------------------------------------ park factors --
park_factors <- function(games) {
  # Park run factor from 2024-2025 games only: (runs/game at park) /
  # (league runs/game). Values near 1.0 are neutral; >1 favors hitters.
  g <- games[games$season %in% c(2024, 2025), ]
  g$total_runs <- g$home_score + g$away_score
  lg <- mean(g$total_runs)
  pf <- tapply(g$total_runs, g$venue_id, mean) / lg
  list(pf = pf, lg_runs = lg)
}

# ---------------------------------------------------------- hitter loading --
load_hitter_data <- function(games) {
  # games.csv contains 8 duplicated gamePk rows (pre-existing, from the
  # schedule fetch); the hitter files hold one copy per gamePk, so look up
  # hitter data against deduplicated games. The build loop itself still
  # iterates every games.csv row, as the original pipeline did.
  games_by_pk <- games[!duplicated(games$gamePk), ]
  rownames(games_by_pk) <- as.character(games_by_pk$gamePk)
  bat_by_game <- new.env(hash = TRUE, parent = emptyenv())
  bat_rows_by_game <- new.env(hash = TRUE, parent = emptyenv())
  lineups <- new.env(hash = TRUE, parent = emptyenv())
  pitch_hand <- c(); bat_side <- c()
  bvp_by_pair <- new.env(hash = TRUE, parent = emptyenv())
  bvp_prior <- list()
  people <- NULL
  ppath <- file.path(DATA_DIR, "people.csv")
  if (file.exists(ppath)) {
    people <- read.csv(ppath, stringsAsFactors = FALSE)
    pitch_hand <- setNames(people$pitchHand, as.character(people$person_id))
    bat_side <- setNames(people$batSide, as.character(people$person_id))
  } else {
    message("WARNING: data/people.csv missing - pitcher/batter handedness unknown")
  }
  bpath <- file.path(DATA_DIR, "bvp.csv")
  if (file.exists(bpath)) {
    bvp <- read.csv(bpath, stringsAsFactors = FALSE)
    # Pre-extract columns: per-row data.frame subsetting in the loop below
    # would be far too slow for 146k rows.
    bvp_b <- bvp$batter_id; bvp_p <- bvp$pitcher_id
    bvp_s <- bvp$season; bvp_mat <- as.matrix(bvp[, BVP_SUM_FIELDS])
    for (i in seq_len(nrow(bvp))) {
      sums <- bvp_mat[i, ]
      key <- paste(bvp_b[i], bvp_p[i], sep = "|")
      cur <- if (exists(key, envir = bvp_by_pair, inherits = FALSE))
        get(key, envir = bvp_by_pair) else list()
      cur[[length(cur) + 1]] <- list(season = bvp_s[i], sums = sums)
      assign(key, cur, envir = bvp_by_pair)
    }
    bvp_prior <- bvp_prior_by_pitcher(bvp, people)
    message(sprintf("BvP: %d batter-pitcher pairs, %d pair-season rows",
                    length(ls(bvp_by_pair)), nrow(bvp)))
  } else {
    message("WARNING: data/bvp.csv missing - BvP / pitcher-vs-hand features fall back to league average")
  }
  hpath <- file.path(DATA_DIR, "hitter_logs.csv")
  if (!file.exists(hpath)) {
    message("WARNING: data/hitter_logs.csv missing - team/lineup batting features fall back to league average")
    return(list(bat_by_game = bat_by_game, bat_rows_by_game = bat_rows_by_game,
                lineups = lineups, pitch_hand = pitch_hand, bat_side = bat_side,
                bvp_by_pair = bvp_by_pair, bvp_prior = bvp_prior))
  }
  hl <- read.csv(hpath, stringsAsFactors = FALSE)
  # Pre-extract columns and build a gamePk -> game lookup env once, instead
  # of a data.frame row-name lookup per batter appearance (153k rows).
  game_lookup <- new.env(hash = TRUE, parent = emptyenv())
  for (i in seq_len(nrow(games_by_pk))) {
    assign(as.character(games_by_pk$gamePk[i]),
           list(season = games_by_pk$season[i],
                officialDate = games_by_pk$officialDate[i],
                away_pitcher_id = games_by_pk$away_pitcher_id[i],
                home_pitcher_id = games_by_pk$home_pitcher_id[i]),
           envir = game_lookup)
  }
  hl_pk <- hl$gamePk; hl_tid <- hl$team_id; hl_side <- hl$side
  hl_bid <- hl$batter_id; hl_mat <- as.matrix(hl[, BAT_SUM_FIELDS])
  for (i in seq_len(nrow(hl))) {
    pk <- hl_pk[i]
    g <- if (exists(as.character(pk), envir = game_lookup, inherits = FALSE))
      get(as.character(pk), envir = game_lookup) else NULL
    if (is.null(g)) next
    is_home <- hl_side[i] == "home"
    opp_pid <- if (is_home) g$away_pitcher_id else g$home_pitcher_id
    opp_hand <- if (is.na(opp_pid)) NA_character_ else unname(pitch_hand[as.character(opp_pid)])
    sums <- hl_mat[i, ]
    tid <- hl_tid[i]
    bkey <- paste(pk, tid, sep = "|")
    cur <- if (exists(bkey, envir = bat_by_game, inherits = FALSE))
      get(bkey, envir = bat_by_game) else zero_bat()
    assign(bkey, cur + sums, envir = bat_by_game)
    rkey <- as.character(pk)
    rows <- if (exists(rkey, envir = bat_rows_by_game, inherits = FALSE))
      get(rkey, envir = bat_rows_by_game) else list()
    rows[[length(rows) + 1]] <- list(batter_id = hl_bid[i], team_id = tid,
                                     sums = sums, is_home = is_home,
                                     opp_hand = opp_hand, season = g$season,
                                     date = g$officialDate)
    assign(rkey, rows, envir = bat_rows_by_game)
  }
  lpath <- file.path(DATA_DIR, "lineups.csv")
  if (file.exists(lpath)) {
    lin <- read.csv(lpath, stringsAsFactors = FALSE)
    lin <- lin[order(lin$gamePk, lin$team_id, lin$slot), ]
    for (i in seq_len(nrow(lin))) {
      key <- paste(lin$gamePk[i], lin$team_id[i], sep = "|")
      cur <- if (exists(key, envir = lineups, inherits = FALSE))
        get(key, envir = lineups) else list()
      cur[[length(cur) + 1]] <- c(slot = lin$slot[i], batter_id = lin$batter_id[i])
      assign(key, cur, envir = lineups)
    }
  }
  message(sprintf("hitter logs: %d batter appearances, %d team-games, %d lineups",
                  nrow(hl), length(ls(bat_by_game)), length(ls(lineups))))
  list(bat_by_game = bat_by_game, bat_rows_by_game = bat_rows_by_game,
       lineups = lineups, pitch_hand = pitch_hand, bat_side = bat_side,
       bvp_by_pair = bvp_by_pair, bvp_prior = bvp_prior)
}

# --------------------------------------------------------- lineup features --
lineup_features <- function(lineup, pstates, date, opp_hand, is_home, season,
                            opp_pitcher_id, bvp_by_pair, bat_side) {
  # Aggregate a starting 9's prior batting form.
  #
  # Per batter (from his PlayerBatState snapshot, all strictly prior games):
  #   ops_L10 / ops_L30d / ops_season / ops_vs_hand_L10 (starter-hand proxy)
  #   / ops_loc_L10, each shrunk toward LG_OPS (header rule 11).
  # Lineup features are equal-weight means over the 9 starters, split
  # top-of-order (slots 1-3) vs bottom-of-order (slots 7-9) for L10 OPS.
  # lineup_missing = share of starters with no prior batting game.
  # lineup_lhb_share = share of starters who bat left-handed (batSide L;
  # switch hitters count in neither L nor R).
  # BvP (prior seasons only, header rule 9): per batter, his OPS vs today's
  # starting pitcher over seasons < this season, shrunk toward his own
  # trailing-10 OPS with a 30-PA prior; lineup_bvp_ops_prior is the
  # equal-weight mean over the 9, lineup_bvp_pa_prior the total prior PA,
  # lineup_bvp_missing the share of starters with 0 prior PA vs the pitcher.
  # A missing lineup (no boxscore) falls back to LG_OPS with missing = 1.
  if (length(lineup) == 0) {
    return(list(lineup_ops_L10 = LG_OPS, lineup_ops_L30d = LG_OPS,
                lineup_ops_season = LG_OPS, lineup_ops_top3_L10 = LG_OPS,
                lineup_ops_bot3_L10 = LG_OPS, lineup_ops_vs_hand_L10 = LG_OPS,
                lineup_ops_loc_L10 = LG_OPS, lineup_lhb_share = 0.0,
                lineup_missing = 1.0, lineup_bvp_ops_prior = LG_OPS,
                lineup_bvp_pa_prior = 0, lineup_bvp_missing = 1.0))
  }
  snaps <- list(); bvp_ops <- c(); bvp_pa_total <- 0; bvp_missing_n <- 0
  for (lu in lineup) {
    slot <- lu[["slot"]]; bid <- lu[["batter_id"]]
    st <- if (exists(as.character(bid), envir = pstates, inherits = FALSE))
      get(as.character(bid), envir = pstates) else NULL
    snap <- if (!is.null(st)) player_snapshot(st, date, opp_hand, is_home, season) else
      list(ops_L10 = LG_OPS, ops_L30d = LG_OPS, ops_season = LG_OPS,
           ops_vs_hand_L10 = LG_OPS, ops_loc_L10 = LG_OPS, pa_L10 = 0,
           n_games_L10 = 0)
    snaps[[length(snaps) + 1]] <- list(slot = slot, snap = snap)
    if (snap$n_games_L10 == 0) {
      bvp_ops <- c(bvp_ops, snap$ops_L10)  # no form at all -> league avg
      bvp_missing_n <- bvp_missing_n + 1
      next
    }
    pa_prior <- 0; sums_prior <- NULL
    if (!is.null(opp_pitcher_id) && !is.na(opp_pitcher_id)) {
      key <- paste(bid, as.integer(opp_pitcher_id), sep = "|")
      if (exists(key, envir = bvp_by_pair, inherits = FALSE)) {
        for (pr in get(key, envir = bvp_by_pair)) {
          if (pr$season < season) {
            pa_prior <- pa_prior + pr$sums[["plateAppearances"]]
            sums_prior <- if (is.null(sums_prior)) pr$sums else sums_prior + pr$sums
          }
        }
      }
    }
    if (pa_prior > 0) {
      raw <- ops_proxy(sums_prior)
      bvp_ops <- c(bvp_ops,
                   if (!is.null(raw)) (raw * pa_prior + snap$ops_L10 * PRIOR_PA_BVP) /
                     (pa_prior + PRIOR_PA_BVP) else snap$ops_L10)
      bvp_pa_total <- bvp_pa_total + pa_prior
    } else {
      bvp_ops <- c(bvp_ops, snap$ops_L10)
      bvp_missing_n <- bvp_missing_n + 1
    }
  }
  mean_key <- function(key, slots = NULL) {
    vals <- vapply(snaps, function(s) s$snap[[key]], numeric(1))
    if (!is.null(slots)) {
      keep <- vapply(snaps, function(s) s$slot %in% slots, logical(1))
      vals <- vals[keep]
    }
    if (length(vals) == 0) LG_OPS else mean(vals)
  }
  list(
    lineup_ops_L10 = mean_key("ops_L10"),
    lineup_ops_L30d = mean_key("ops_L30d"),
    lineup_ops_season = mean_key("ops_season"),
    lineup_ops_top3_L10 = mean_key("ops_L10", c(1, 2, 3)),
    lineup_ops_bot3_L10 = mean_key("ops_L10", c(7, 8, 9)),
    lineup_ops_vs_hand_L10 = mean_key("ops_vs_hand_L10"),
    lineup_ops_loc_L10 = mean_key("ops_loc_L10"),
    lineup_lhb_share = mean(vapply(lineup, function(lu) {
      bs <- unname(bat_side[as.character(lu[["batter_id"]])])
      !is.na(bs) && bs == "L"
    }, numeric(1))),
    lineup_missing = mean(vapply(snaps, function(s) s$snap$n_games_L10 == 0, numeric(1))),
    lineup_bvp_ops_prior = if (length(bvp_ops) > 0) mean(bvp_ops) else LG_OPS,
    lineup_bvp_pa_prior = bvp_pa_total,
    lineup_bvp_missing = bvp_missing_n / length(snaps)
  )
}

# ------------------------------------------------- freeze (deep copy) -------
# Environments are reference objects: a plain assignment would alias live
# state, so the Aug-31 freeze must recursively copy every state env.
deepcopy_value <- function(x) {
  if (is.environment(x)) {
    e <- new.env(hash = TRUE, parent = emptyenv())
    for (nm in ls(x, all.names = TRUE)) assign(nm, deepcopy_value(get(nm, envir = x)), envir = e)
    e
  } else if (is.list(x)) {
    lapply(x, deepcopy_value)
  } else {
    x
  }
}
deepcopy_states <- function(states_env) {
  e <- new.env(hash = TRUE, parent = emptyenv())
  for (nm in ls(states_env, all.names = TRUE)) {
    assign(nm, deepcopy_value(get(nm, envir = states_env)), envir = e)
  }
  e
}

get_or_create_state <- function(states_env, team_id, constructor) {
  key <- as.character(team_id)
  if (!exists(key, envir = states_env, inherits = FALSE)) {
    assign(key, constructor(), envir = states_env)
  }
  get(key, envir = states_env)
}

# ------------------------------------------------------------------- build --
build <- function() {
  games <- read.csv(file.path(DATA_DIR, "games.csv"), stringsAsFactors = FALSE)
  games$gameDate <- as.POSIXct(games$gameDate, format = "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
  games$home_winner <- tolower(games$home_winner) == "true"
  games$away_winner <- tolower(games$away_winner) == "true"
  games <- games[order(games$officialDate, games$gameDate, games$gamePk), ]
  rownames(games) <- NULL

  starts <- read.csv(file.path(DATA_DIR, "pitcher_starts.csv"), stringsAsFactors = FALSE)
  # "True"/"False" strings (read.csv leaves them character); an empty value
  # means unknown and must stay NA, NOT become FALSE (Python: None is in
  # neither the home nor the road bucket for the location split).
  raw_home <- starts$isHome
  starts$isHome <- tolower(raw_home) == "true"
  starts$isHome[raw_home == "" | is.na(raw_home)] <- NA
  pdict <- pitcher_start_lists(starts)
  weather <- load_weather()
  hd <- load_hitter_data(games)
  bat_by_game <- hd$bat_by_game; bat_rows_by_game <- hd$bat_rows_by_game
  lineups <- hd$lineups; pitch_hand <- hd$pitch_hand; bat_side <- hd$bat_side
  bvp_by_pair <- hd$bvp_by_pair; bvp_prior <- hd$bvp_prior

  # starter earned runs per (gamePk, team) for the bullpen proxy
  starter_er <- new.env(hash = TRUE, parent = emptyenv())
  for (i in seq_len(nrow(starts))) {
    assign(paste(starts$gamePk[i], starts$team_id[i], sep = "|"),
           starts$earned_runs[i], envir = starter_er)
  }

  pf_res <- park_factors(games)
  pf <- pf_res$pf; lg_runs <- pf_res$lg_runs
  message(sprintf("league runs/game 2024-25: %.2f; park factors for %d venues",
                  lg_runs, length(pf)))

  states <- new.env(hash = TRUE, parent = emptyenv())        # team_id -> TeamState
  player_states <- new.env(hash = TRUE, parent = emptyenv()) # batter_id -> PlayerBatState
  frozen <- NULL
  frozen_players <- NULL
  train_rows <- list(); sept_rows <- list()

  for (i in seq_len(nrow(games))) {
    g <- games[i, ]
    date <- g$officialDate
    if (date > SEPT_END) next
    is_sept <- date >= SEPT_START
    if (is_sept && is.null(frozen)) {
      # first September game: freeze a deep copy of current state
      frozen <- deepcopy_states(states)
      frozen_players <- deepcopy_states(player_states)
    }
    use_states <- if (is_sept) frozen else states
    use_pstates <- if (is_sept) frozen_players else player_states
    # NOTE: for training games the pitcher cutoff must be strictly BEFORE the
    # game. Pitcher starts are dated by day; a pitcher cannot start twice in
    # a day, so starts with date <= game date and < game date coincide,
    # except for a doubleheader where the same pitcher could theoretically
    # appear in game 1 and start game 2 (essentially never). We use the day
    # before the game date for training to be strictly point-in-time, and
    # <= Aug 31 for September.

    hs <- get_or_create_state(use_states, g$home_team_id, new_team_state)
    as_ <- get_or_create_state(use_states, g$away_team_id, new_team_state)
    h_snap <- team_snapshot(hs); a_snap <- team_snapshot(as_)
    h_sea <- team_season(hs); a_sea <- team_season(as_)
    season <- as.integer(g$season)
    # opposing starter handedness (starter-hand proxy, header rule 10)
    h_opp_hand <- if (!is.na(g$away_pitcher_id)) unname(pitch_hand[as.character(g$away_pitcher_id)]) else NA_character_
    a_opp_hand <- if (!is.na(g$home_pitcher_id)) unname(pitch_hand[as.character(g$home_pitcher_id)]) else NA_character_
    h_bat <- team_bat_snapshot(hs, season, h_opp_hand, TRUE)
    a_bat <- team_bat_snapshot(as_, season, a_opp_hand, FALSE)
    h_line <- lineup_features(
      if (exists(paste(g$gamePk, g$home_team_id, sep = "|"), envir = lineups, inherits = FALSE))
        get(paste(g$gamePk, g$home_team_id, sep = "|"), envir = lineups) else list(),
      use_pstates, date, h_opp_hand, TRUE, season,
      g$away_pitcher_id, bvp_by_pair, bat_side)
    a_line <- lineup_features(
      if (exists(paste(g$gamePk, g$away_team_id, sep = "|"), envir = lineups, inherits = FALSE))
        get(paste(g$gamePk, g$away_team_id, sep = "|"), envir = lineups) else list(),
      use_pstates, date, a_opp_hand, FALSE, season,
      g$home_pitcher_id, bvp_by_pair, bat_side)

    if (is_sept) {
      hpf <- pitcher_features(pdict, g$home_pitcher_id, FREEZE_DATE,
                              is_home = TRUE, season = season, bvp_prior = bvp_prior)
      apf <- pitcher_features(pdict, g$away_pitcher_id, FREEZE_DATE,
                              is_home = FALSE, season = season, bvp_prior = bvp_prior)
    } else {
      # strictly before this game: use the day before the game date
      prev_day <- format(as.Date(date) - 1, "%Y-%m-%d")
      hpf <- pitcher_features(pdict, g$home_pitcher_id, prev_day,
                              is_home = TRUE, season = season, bvp_prior = bvp_prior)
      apf <- pitcher_features(pdict, g$away_pitcher_id, prev_day,
                              is_home = FALSE, season = season, bvp_prior = bvp_prior)
    }

    # weather at first pitch hour (UTC)
    w <- if (exists(as.character(g$venue_id), envir = weather, inherits = FALSE))
      get(as.character(g$venue_id), envir = weather) else NULL
    hour_key <- format(g$gameDate, "%Y-%m-%d %H:00:00", tz = "UTC")
    temp_c <- precip <- wind_kph <- wind_sin <- wind_cos <- NA_real_
    if (!is.null(w)) {
      idx <- match(hour_key, w$hour_keys)
      if (!is.na(idx)) {
        temp_c <- w$temp_c[idx]; precip <- w$precip_mm[idx]; wind_kph <- w$wind_kph[idx]
        rad <- w$wind_dir_deg[idx] * pi / 180
        wind_sin <- sin(rad); wind_cos <- cos(rad)
      }
    }

    tz <- VENUE_TZ[as.character(g$venue_id)]
    local_time <- with_tz(g$gameDate, if (is.na(tz)) "UTC" else tz)
    local_hour <- as.integer(format(local_time, "%H"))
    dow <- as.integer(format(local_time, "%u")) - 1L  # Monday = 0, like Python

    row <- list(
      gamePk = g$gamePk, officialDate = date, season = season,
      venue_id = g$venue_id,
      home_abbr = g$home_abbr, away_abbr = g$away_abbr,
      home_team_id = g$home_team_id, away_team_id = g$away_team_id,
      home_winner = as.integer(g$home_winner),
      park_factor = { pv <- unname(pf[as.character(g$venue_id)])
                      if (length(pv) == 0 || is.na(pv)) 1.0 else pv },
      temp_c = temp_c, precip_mm = precip, wind_kph = wind_kph,
      wind_sin = wind_sin, wind_cos = wind_cos,
      is_night = as.integer(local_hour >= 17),
      dow = dow,
      interleague = as.integer((g$home_team_id %in% AL_IDS) != (g$away_team_id %in% AL_IDS)),
      division_game = as.integer(same_division(g$home_team_id, g$away_team_id)),
      home_streak = hs$streak, away_streak = as_$streak,
      home_games_played = h_snap$games_played,
      away_games_played = a_snap$games_played
    )
    for (prefix in c("home", "away")) {
      snap <- if (prefix == "home") h_snap else a_snap
      sea <- if (prefix == "home") h_sea else a_sea
      row[[paste0(prefix, "_win_pct_L10")]] <- snap$win_pct_L10
      row[[paste0(prefix, "_rundiff_L10")]] <- snap$rundiff_L10
      row[[paste0(prefix, "_rs_g_L10")]] <- snap$rs_g_L10
      row[[paste0(prefix, "_ra_g_L10")]] <- snap$ra_g_L10
      row[[paste0(prefix, "_bullpen_ra_g_L10")]] <- snap$bullpen_ra_g_L10
      row[[paste0(prefix, "_win_pct_season")]] <- sea$win_pct_season
      row[[paste0(prefix, "_rundiff_g_season")]] <- sea$rundiff_g_season
    }
    row$home_home_win_pct <- h_sea$home_win_pct
    row$away_away_win_pct <- a_sea$away_win_pct
    for (prefix in c("home", "away")) {
      bat <- if (prefix == "home") h_bat else a_bat
      line <- if (prefix == "home") h_line else a_line
      for (k in names(bat)) row[[paste0(prefix, "_", k)]] <- bat[[k]]
      for (k in names(line)) row[[paste0(prefix, "_", k)]] <- line[[k]]
    }
    for (prefix in c("home", "away")) {
      pf_ <- if (prefix == "home") hpf else apf
      for (k in names(pf_)) row[[paste0(prefix, "_", k)]] <- pf_[[k]]
    }
    if (is_sept) sept_rows[[length(sept_rows) + 1]] <- row
    else train_rows[[length(train_rows) + 1]] <- row

    if (!is_sept) {
      # update state with this game's result (after snapshotting features)
      team_update(hs, as.integer(g$home_winner), g$home_score, g$away_score,
                  if (exists(paste(g$gamePk, g$home_team_id, sep = "|"), envir = starter_er, inherits = FALSE))
                    get(paste(g$gamePk, g$home_team_id, sep = "|"), envir = starter_er) else 0,
                  TRUE)
      team_update(as_, as.integer(!g$home_winner), g$away_score, g$home_score,
                  if (exists(paste(g$gamePk, g$away_team_id, sep = "|"), envir = starter_er, inherits = FALSE))
                    get(paste(g$gamePk, g$away_team_id, sep = "|"), envir = starter_er) else 0,
                  FALSE)
      # update batting state (team + per-batter) with this game's lines
      for (side in list(list(tid = g$home_team_id, state = hs, opp_hand = h_opp_hand, is_home = TRUE),
                        list(tid = g$away_team_id, state = as_, opp_hand = a_opp_hand, is_home = FALSE))) {
        bkey <- paste(g$gamePk, side$tid, sep = "|")
        if (exists(bkey, envir = bat_by_game, inherits = FALSE)) {
          team_bat_update(side$state, get(bkey, envir = bat_by_game),
                          side$opp_hand, side$is_home, season)
        }
      }
      rkey <- as.character(g$gamePk)
      if (exists(rkey, envir = bat_rows_by_game, inherits = FALSE)) {
        for (br in get(rkey, envir = bat_rows_by_game)) {
          st <- get_or_create_state(player_states, br$batter_id, new_player_state)
          player_update(st, br$date, br$sums, br$opp_hand, br$is_home, br$season)
        }
      }
    }
    if (i %% 1000 == 0) message(sprintf("  ... %d games processed", i))
  }

  rows_to_df <- function(rows) {
    # Build a data.frame from a list of identically-shaped named lists,
    # preserving the Python column order.
    cols <- names(rows[[1]])
    df <- as.data.frame(
      lapply(cols, function(cn) {
        vals <- lapply(rows, function(r) r[[cn]])
        if (is.character(vals[[1]])) vapply(vals, function(v) v, character(1))
        else vapply(vals, function(v) as.numeric(v), numeric(1))
      }),
      stringsAsFactors = FALSE)
    names(df) <- cols
    df
  }

  train <- rows_to_df(train_rows)
  sept <- rows_to_df(sept_rows)
  write.csv(train, file.path(DATA_DIR, "features_train_r.csv"),
            row.names = FALSE, quote = FALSE, na = "")
  write.csv(sept, file.path(DATA_DIR, "features_sept_r.csv"),
            row.names = FALSE, quote = FALSE, na = "")
  message(sprintf("features_train_r.csv: %d games (%s..%s)",
                  nrow(train), min(train$officialDate), max(train$officialDate)))
  message(sprintf("features_sept_r.csv: %d games (%s..%s)",
                  nrow(sept), min(sept$officialDate), max(sept$officialDate)))
  message(sprintf("September home win rate (actual): %.3f", mean(sept$home_winner)))
  message(sprintf("Training home win rate: %.3f", mean(train$home_winner)))
  message(sprintf("Missing weather rows (train): %d | (sept): %d",
                  sum(is.na(train$temp_c)), sum(is.na(sept$temp_c))))
  message(sprintf("Missing starters (train): %d | (sept): %d",
                  sum(train$home_sp_missing) + sum(train$away_sp_missing),
                  sum(sept$home_sp_missing) + sum(sept$away_sp_missing)))
  for (nm in c("train", "sept")) {
    df <- if (nm == "train") train else sept
    message(sprintf(paste0("Hitter coverage (%s): lineup_missing mean %.3f home / %.3f away; ",
                           "lineup BvP PA mean %.1f home / %.1f away; ",
                           "BvP missing share %.3f / %.3f; ",
                           "team bat vs-hand games %.1f / %.1f"),
                    nm, mean(df$home_lineup_missing), mean(df$away_lineup_missing),
                    mean(df$home_lineup_bvp_pa_prior), mean(df$away_lineup_bvp_pa_prior),
                    mean(df$home_lineup_bvp_missing), mean(df$away_lineup_bvp_missing),
                    mean(df$home_bat_vs_hand_n), mean(df$away_bat_vs_hand_n)))
  }
  message(sprintf("New NaNs (train): %d | (sept): %d",
                  sum(is.na(train)), sum(is.na(sept))))

  # Verification vs the Python outputs, when present: same columns, same
  # rows, and the largest absolute numeric difference per file.
  for (pair in list(list("features_train.csv", train, "train"),
                    list("features_sept.csv", sept, "sept"))) {
    ppath <- file.path(DATA_DIR, pair[[1]])
    if (!file.exists(ppath)) next
    py <- read.csv(ppath, stringsAsFactors = FALSE)
    rdf <- pair[[2]]
    if (!identical(names(py), names(rdf))) {
      message(sprintf("COMPARE %s: COLUMN NAMES DIFFER (py %d cols, R %d cols)",
                      pair[[1]], ncol(py), ncol(rdf)))
      next
    }
    if (nrow(py) != nrow(rdf) || any(py$gamePk != rdf$gamePk)) {
      message(sprintf("COMPARE %s: ROW ORDER/COUNT DIFFERS", pair[[1]]))
      next
    }
    num_cols <- names(py)[vapply(py, is.numeric, logical(1))]
    maxdiff <- 0; worst <- ""
    for (cn in num_cols) {
      d <- max(abs(py[[cn]] - rdf[[cn]]), na.rm = TRUE)
      if (is.finite(d) && d > maxdiff) { maxdiff <- d; worst <- cn }
    }
    na_py <- sum(is.na(py)); na_r <- sum(is.na(rdf))
    message(sprintf("COMPARE %s: max abs numeric diff %.3g (worst: %s); NA count py=%d R=%d",
                    pair[[1]], maxdiff, worst, na_py, na_r))
  }
  invisible(list(train = train, sept = sept))
}

build()
