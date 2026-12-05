#!/usr/bin/env Rscript
# fetch_mlb_data.R — pull MLB game, team, and player-level data from the
# free MLB Stats API (https://statsapi.mlb.com/api/v1). No API key needed:
# these are public endpoints.
#
# What it fetches
#   * Regular-season schedules, month by month, 2024-03 .. 2026-09, with
#     teams, scores, probable starting pitchers, and ballparks.
#   * A game log for every distinct probable starting pitcher (one row per
#     start: innings, earned runs, hits, strikeouts, walks, batters faced).
#
# What it writes (relative to this script's directory)
#   data/games.csv          - one row per completed regular-season game
#   data/pitcher_starts.csv - one row per start by a probable pitcher
#   data/pitcher_logs/      - cached raw game-log JSON, one file per
#                             pitcher-season, so re-runs skip fetched pitchers
#
# Leakage discipline (Wyatt's rule, enforced downstream in feature building,
# not here — this script only fetches raw data):
#   * September 2026 predictions must use NO September 2026 data and NO
#     full-season ("yearly") 2026 aggregates. Features for September games
#     are trailing windows frozen at August 31, 2026, built from
#     pre-September game logs only.
#
# Usage:
#   Rscript fetch_mlb_data.R
#   (from the repo root, or anywhere — outputs land next to this script)
# Requires: httr, jsonlite (install.packages(c("httr", "jsonlite")))

suppressPackageStartupMessages({
  library(httr)
  library(jsonlite)
})

BASE_URL <- "https://statsapi.mlb.com/api/v1"
SCRIPT_DIR <- dirname(sys.frame(1)$ofile %||% normalizePath("fetch_mlb_data.R"))
if (!dir.exists(SCRIPT_DIR)) SCRIPT_DIR <- getwd()
DATA_DIR <- file.path(SCRIPT_DIR, "data")
LOGS_DIR <- file.path(DATA_DIR, "pitcher_logs")
dir.create(LOGS_DIR, recursive = TRUE, showWarnings = FALSE)

`%||%` <- function(a, b) if (is.null(a)) b else a

# GET with retries and a polite User-Agent -----------------------------------
mlb_get <- function(path, query = list(), retries = 5) {
  url <- paste0(BASE_URL, path)
  for (i in seq_len(retries)) {
    resp <- tryCatch(
      GET(url, query = query,
          user_agent("mlb-prediction-research/1.0 (R)"),
          timeout(30)),
      error = function(e) NULL
    )
    if (!is.null(resp) && status_code(resp) == 200) {
      return(fromJSON(content(resp, as = "text", encoding = "UTF-8"),
                      simplifyVector = FALSE))
    }
    Sys.sleep(1 * i)
  }
  stop("GET failed after ", retries, " tries: ", url, " ",
       paste(names(query), query, sep = "=", collapse = "&"))
}

# "5.2" (5 innings + 2 outs) -> 17 outs ---------------------------------------
ip_to_outs <- function(ip) {
  if (is.null(ip) || is.na(ip)) return(0L)
  parts <- strsplit(as.character(ip), ".", fixed = TRUE)[[1]]
  if (length(parts) == 2) as.integer(parts[1]) * 3L + as.integer(parts[2])
  else as.integer(parts[1]) * 3L
}

# Schedules, month by month ---------------------------------------------------
fetch_schedules <- function(first_year = 2024, first_month = 3,
                            last_year = 2026, last_month = 9) {
  games <- list()
  y <- first_year; m <- first_month
  repeat {
    start <- sprintf("%04d-%02d-01", y, m)
    # last day of month, robustly:
    first_next <- if (m == 12) as.Date(sprintf("%04d-01-01", y + 1))
                  else as.Date(sprintf("%04d-%02d-01", y, m + 1))
    end <- format(first_next - 1, "%Y-%m-%d")
    d <- mlb_get("/schedule", list(
      sportId = 1, startDate = start, endDate = end,
      gameType = "R", hydrate = "team,probablePitcher,venue"
    ))
    for (day in d$dates) {
      for (g in day$games) {
        if (is.null(g$status$statusCode) || g$status$statusCode != "F") next
        t <- g$teams
        away_pp <- t$away$probablePitcher %||% list()
        home_pp <- t$home$probablePitcher %||% list()
        games[[length(games) + 1]] <- data.frame(
          gamePk            = g$gamePk,
          gameDate          = g$gameDate,      # scheduled first pitch, UTC ISO
          officialDate      = g$officialDate,
          season            = as.integer(g$season),
          gameType          = g$gameType,
          venue_id          = g$venue$id,
          venue_name        = g$venue$name,
          away_team_id      = t$away$team$id,
          away_abbr         = t$away$team$abbreviation,
          away_name         = t$away$team$name,
          away_score        = t$away$score %||% NA_integer_,
          away_winner       = isTRUE(t$away$isWinner),
          away_pitcher_id   = away_pp$id %||% NA_integer_,
          away_pitcher_name = away_pp$fullName %||% NA_character_,
          home_team_id      = t$home$team$id,
          home_abbr         = t$home$team$abbreviation,
          home_name         = t$home$team$name,
          home_score        = t$home$score %||% NA_integer_,
          home_winner       = isTRUE(t$home$isWinner),
          home_pitcher_id   = home_pp$id %||% NA_integer_,
          home_pitcher_name = home_pp$fullName %||% NA_character_,
          stringsAsFactors = FALSE
        )
      }
    }
    message(sprintf("  %s..%s: %d games so far", start, end, length(games)))
    if (y == last_year && m == last_month) break
    if (m == 12) { y <- y + 1; m <- 1 } else { m <- m + 1 }
  }
  do.call(rbind, games)
}

# Pitcher game logs, one row per start ----------------------------------------
fetch_pitcher_starts <- function(games) {
  # distinct probable pitchers -> seasons they pitched in
  pitchers <- list()
  add_pitcher <- function(pid, season) {
    if (is.na(pid)) return()
    key <- as.character(pid)
    pitchers[[key]] <<- sort(unique(c(pitchers[[key]] %||% integer(), season)))
  }
  for (i in seq_len(nrow(games))) {
    add_pitcher(games$away_pitcher_id[i], games$season[i])
    add_pitcher(games$home_pitcher_id[i], games$season[i])
  }
  message(sprintf("Distinct probable pitchers: %d; pitcher-season fetches: %d",
                  length(pitchers), sum(lengths(pitchers))))

  starts <- list()
  n <- 0L
  for (pid in sort(as.integer(names(pitchers)))) {
    for (season in pitchers[[as.character(pid)]]) {
      cache <- file.path(LOGS_DIR, sprintf("%d_%d.json", pid, season))
      if (file.exists(cache)) {
        d <- fromJSON(cache, simplifyVector = FALSE)
      } else {
        d <- mlb_get(sprintf("/people/%d/stats", pid),
                     list(stats = "gameLog", season = season, group = "pitching"))
        writeLines(toJSON(d, auto_unbox = TRUE, pretty = TRUE), cache)
        Sys.sleep(0.05)
      }
      splits <- d$stats[[1]]$splits %||% list()
      for (sp in splits) {
        st <- sp$stat
        if (is.null(st$gamesStarted) || st$gamesStarted != 1) next
        starts[[length(starts) + 1]] <- data.frame(
          pitcher_id    = pid,
          season        = season,
          date          = sp$date,
          gamePk        = sp$game$gamePk %||% NA_integer_,
          team_id       = sp$team$id %||% NA_integer_,
          opponent_id   = sp$opponent$id %||% NA_integer_,
          isHome        = sp$isHome %||% NA,
          outs          = ip_to_outs(st$inningsPitched),
          earned_runs   = st$earnedRuns %||% 0,
          runs          = st$runs %||% 0,
          hits          = st$hits %||% 0,
          strikeouts    = st$strikeOuts %||% 0,
          walks         = st$baseOnBalls %||% 0,
          batters_faced = st$battersFaced %||% 0,
          stringsAsFactors = FALSE
        )
      }
      n <- n + 1L
      if (n %% 200 == 0) message(sprintf("  pitcher-season logs fetched: %d", n))
    }
  }
  do.call(rbind, starts)
}

# Run --------------------------------------------------------------------------
games <- fetch_schedules()
games <- games[order(games$officialDate, games$gamePk), ]
write.csv(games, file.path(DATA_DIR, "games.csv"), row.names = FALSE)
message(sprintf("games.csv: %d games (%s .. %s)",
                nrow(games), min(games$officialDate), max(games$officialDate)))
print(table(games$season))
sept26 <- games$officialDate >= "2026-09-01" & games$officialDate <= "2026-09-27"
message(sprintf("September 2026 games: %d", sum(sept26)))
message(sprintf("missing probable pitchers: %d of %d",
                sum(is.na(games$away_pitcher_id)) + sum(is.na(games$home_pitcher_id)),
                2 * nrow(games)))

starts <- fetch_pitcher_starts(games)
starts <- starts[order(starts$date, starts$pitcher_id), ]
write.csv(starts, file.path(DATA_DIR, "pitcher_starts.csv"), row.names = FALSE)
message(sprintf("pitcher_starts.csv: %d starts", nrow(starts)))
