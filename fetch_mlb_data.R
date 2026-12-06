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
#   * Hitter data (Dec 2026): per-game boxscores -> hitter_logs.csv and
#     lineups.csv; batSide / pitchHand for every batter and probable
#     starting pitcher -> people.csv; batter-vs-pitcher history (per-season
#     splits only) -> bvp.csv.
#
# What it writes (relative to this script's directory)
#   data/games.csv          - one row per completed regular-season game
#   data/pitcher_starts.csv - one row per start by a probable pitcher
#   data/pitcher_logs/      - cached raw game-log JSON, one file per
#                             pitcher-season, so re-runs skip fetched pitchers
#   data/hitter_logs.csv    - one row per batter appearance in a game
#   data/lineups.csv        - starting 9 per team per game (boxscore battingOrder)
#   data/people.csv         - batSide / pitchHand / name for every batter and
#                             probable starting pitcher encountered
#   data/bvp.csv            - batter-vs-pitcher history, one row per
#                             (batter, pitcher, season) from the vsPlayer
#                             endpoint (per-season splits only)
#   data/bvp_attempted.csv  - every (batter, pitcher) pair already attempted,
#                             so re-runs skip pairs with no history too
#
# Leakage discipline (Wyatt's rule, enforced downstream in feature building,
# not here — this script only fetches raw data):
#   * September 2026 predictions must use NO September 2026 data and NO
#     full-season ("yearly") 2026 aggregates. Features for September games
#     are trailing windows frozen at August 31, 2026, built from
#     pre-September game logs only.
#   * vsPlayer ignores season/startDate params on the TOTAL split (it returns
#     the career total through the present day), but the per-season splits in
#     the second stats block ARE per season. Only per-season splits are
#     stored here (the vsPlayerTotal block is skipped); build_features.R
#     uses only seasons strictly BEFORE the target game's season.
#   * The stats endpoint's sitCodes param is ignored for season stats and
#     statSplits returns no splits (probed 2026-12-06), so there is NO cheap
#     true PA-level platoon split in the API. Platoon splits in this project
#     are STARTER-HANDEDNESS proxies (see build_features.R).
#
# Resume behaviour: every stage reads its existing output file and only
# fetches what is missing. Boxscores are checkpointed every 500 games,
# BvP every 2000 pairs.
#
# Parallelism: boxscore / people / BvP fetches use parallel::mclapply
# (base R, fork-based, Linux) with 8-16 workers when available, falling
# back to sequential lapply. Each chunk is processed and checkpointed
# before the next starts.
#
# Usage:
#   Rscript fetch_mlb_data.R [mode]
#   mode: all (default) | mlb | boxscores | people | bvp
#   (from the repo root, or anywhere — outputs land next to this script)
# Requires: httr, jsonlite

suppressPackageStartupMessages({
  library(httr)
  library(jsonlite)
})

# The container default locale is POSIX/C, under which R escapes non-ASCII
# bytes as <U+XXXX> when writing CSVs. Player names carry accents (José,
# Jesús, López, ...), so force a UTF-8 locale when one is available; without
# this, games.csv / people.csv would contain literal <U+00E9> escapes.
tryCatch(invisible(Sys.setlocale("LC_CTYPE", "C.utf8")),
         error = function(e) NULL)

SCRIPT_DIR <- (function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f)) dirname(normalizePath(sub("^--file=", "", f[1])))
  else getwd()
})()
DATA_DIR <- file.path(SCRIPT_DIR, "data")
LOGS_DIR <- file.path(DATA_DIR, "pitcher_logs")
dir.create(LOGS_DIR, recursive = TRUE, showWarnings = FALSE)

BASE_URL <- "https://statsapi.mlb.com/api/v1"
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
    if (!is.null(resp)) {
      if (status_code(resp) == 200) {
        return(fromJSON(content(resp, as = "text", encoding = "UTF-8"),
                        simplifyVector = FALSE))
      }
      if (status_code(resp) == 429) Sys.sleep(5 * i)  # rate-limited: back off
    }
    Sys.sleep(1 * i)
  }
  stop("GET failed after ", retries, " tries: ", url, " ",
       paste(names(query), query, sep = "=", collapse = "&"))
}

# Parallel map with a sequential fallback (mclapply needs fork; Windows and
# constrained environments fall back to lapply).
par_lapply <- function(X, FUN, cores) {
  if (length(cores) == 0 || is.na(cores)) cores <- 1L
  if (cores > 1 && requireNamespace("parallel", quietly = TRUE)) {
    out <- tryCatch(
      parallel::mclapply(X, FUN, mc.cores = cores, mc.preschedule = FALSE),
      error = function(e) {
        message("mclapply failed (", conditionMessage(e), "); falling back to lapply")
        NULL
      })
    if (!is.null(out)) return(out)
  }
  lapply(X, FUN)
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

# --- hitter fetching (port of fetch_hitters.py) ------------------------------
BAT_FIELDS <- c("atBats", "hits", "doubles", "triples", "homeRuns", "runs",
                "baseOnBalls", "hitByPitch", "strikeOuts", "sacFlies",
                "plateAppearances", "totalBases", "rbi")

extract_boxscore <- function(game_pk, d) {
  # Return list(hitter_rows, lineup_rows) data.frames for one boxscore list.
  hitter_rows <- list(); lineup_rows <- list()
  for (side in c("home", "away")) {
    t <- d$teams[[side]]
    team_id <- t$team$id
    order <- t$battingOrder %||% list()
    for (slot in seq_along(order)) {
      lineup_rows[[length(lineup_rows) + 1]] <- data.frame(
        gamePk = game_pk, team_id = team_id, side = side,
        slot = slot, batter_id = as.integer(order[[slot]]),
        stringsAsFactors = FALSE)
    }
    for (pid in t$batters %||% list()) {
      p <- t$players[[paste0("ID", pid)]]
      if (is.null(p)) next
      st <- (p$stats %||% list())$batting %||% list()
      if (length(st) == 0) next
      row <- list(gamePk = game_pk, team_id = team_id, side = side,
                  batter_id = as.integer(pid),
                  batting_order = p$battingOrder %||% NA_integer_,
                  is_starter = as.integer(pid %in% unlist(order)))
      for (f in BAT_FIELDS) row[[f]] <- as.integer(st[[f]] %||% 0)
      hitter_rows[[length(hitter_rows) + 1]] <- as.data.frame(row, stringsAsFactors = FALSE)
    }
  }
  list(h = if (length(hitter_rows)) do.call(rbind, hitter_rows) else NULL,
       l = if (length(lineup_rows)) do.call(rbind, lineup_rows) else NULL)
}

fetch_one_boxscore <- function(pk) {
  # Returns list(h, l) or NULL on failure (logged by the caller).
  d <- tryCatch(mlb_get(sprintf("/game/%d/boxscore", pk)),
                error = function(e) NULL)
  if (is.null(d)) return(NULL)
  tryCatch(extract_boxscore(pk, d), error = function(e) NULL)
}

fetch_boxscores <- function(game_pks) {
  done_path <- file.path(DATA_DIR, "hitter_logs.csv")
  line_path <- file.path(DATA_DIR, "lineups.csv")
  done_pks <- integer()
  if (file.exists(done_path)) {
    done_pks <- unique(read.csv(done_path, colClasses = c(gamePk = "integer"))$gamePk)
    message(sprintf("resuming: %d gamePks already in hitter_logs.csv", length(done_pks)))
  }
  # Deviation from fetch_hitters.py, deliberate: games.csv holds 8 duplicated
  # gamePks; the Python version would submit each duplicate twice on a fresh
  # run. unique() here keeps the fetched files deduped, as they already are.
  todo <- setdiff(unique(as.integer(game_pks)), done_pks)
  message(sprintf("boxscores to fetch: %d of %d games", length(todo), length(unique(game_pks))))
  if (length(todo) == 0) return(invisible(NULL))
  cores <- min(8L, parallel::detectCores(logical = TRUE))
  n_done <- 0L
  for (chunk_start in seq(1, length(todo), by = 500)) {
    chunk <- todo[chunk_start:min(chunk_start + 499, length(todo))]
    res <- par_lapply(chunk, fetch_one_boxscore, cores)
    failed <- chunk[vapply(res, is.null, logical(1))]
    for (pk in failed) message(sprintf("  FAILED gamePk %d", pk))
    ok <- res[!vapply(res, is.null, logical(1))]
    new_h <- do.call(rbind, lapply(ok, function(x) x$h))
    new_l <- do.call(rbind, lapply(ok, function(x) x$l))
    if (!is.null(new_h) && nrow(new_h) > 0) {
      old_h <- if (file.exists(done_path)) read.csv(done_path, stringsAsFactors = FALSE) else NULL
      new_h <- rbind(old_h, new_h)
      new_h <- new_h[order(new_h$gamePk, new_h$team_id, new_h$batter_id), ]
      write.csv(new_h, done_path, row.names = FALSE, quote = FALSE, na = "")
    }
    if (!is.null(new_l) && nrow(new_l) > 0) {
      old_l <- if (file.exists(line_path)) read.csv(line_path, stringsAsFactors = FALSE) else NULL
      new_l <- rbind(old_l, new_l)
      new_l <- new_l[order(new_l$gamePk, new_l$team_id, new_l$slot), ]
      write.csv(new_l, line_path, row.names = FALSE, quote = FALSE, na = "")
    }
    n_done <- n_done + length(chunk)
    message(sprintf("  boxscores fetched: %d/%d", n_done, length(todo)))
  }
  h <- read.csv(done_path, stringsAsFactors = FALSE)
  l <- read.csv(line_path, stringsAsFactors = FALSE)
  message(sprintf("hitter_logs.csv: %d batter appearances (%d games)",
                  nrow(h), length(unique(h$gamePk))))
  message(sprintf("lineups.csv: %d lineup slots (%d games)",
                  nrow(l), length(unique(l$gamePk))))
  invisible(NULL)
}

fetch_one_person <- function(pid) {
  d <- tryCatch(mlb_get(sprintf("/people/%d", pid)), error = function(e) NULL)
  if (is.null(d) || length(d$people) == 0) return(NULL)
  p <- d$people[[1]]
  data.frame(person_id = pid,
             fullName = p$fullName %||% NA_character_,
             batSide = (p$batSide %||% list())$code %||% NA_character_,
             pitchHand = (p$pitchHand %||% list())$code %||% NA_character_,
             primaryPosition = (p$primaryPosition %||% list())$abbreviation %||% NA_character_,
             stringsAsFactors = FALSE)
}

fetch_people <- function(ids) {
  path <- file.path(DATA_DIR, "people.csv")
  done <- integer()
  if (file.exists(path)) {
    done <- read.csv(path, colClasses = c(person_id = "integer"))$person_id
  }
  todo <- sort(setdiff(as.integer(ids), done))
  message(sprintf("people to fetch: %d (have %d)", length(todo), length(done)))
  if (length(todo) == 0) return(invisible(NULL))
  cores <- min(8L, parallel::detectCores(logical = TRUE))
  for (chunk_start in seq(1, length(todo), by = 500)) {
    chunk <- todo[chunk_start:min(chunk_start + 499, length(todo))]
    res <- par_lapply(chunk, fetch_one_person, cores)
    failed <- chunk[vapply(res, is.null, logical(1))]
    for (pid in failed) message(sprintf("  FAILED people %d", pid))
    ok <- res[!vapply(res, is.null, logical(1))]
    if (length(ok) > 0) {
      new <- do.call(rbind, ok)
      old <- if (file.exists(path)) read.csv(path, stringsAsFactors = FALSE) else NULL
      new <- rbind(old, new)
      new <- new[order(new$person_id), ]
      new <- new[!duplicated(new$person_id), ]
      write.csv(new, path, row.names = FALSE, quote = FALSE, na = "")
    }
    message(sprintf("  people fetched: %d/%d", min(chunk_start + 499, length(todo)), length(todo)))
  }
  message(sprintf("people.csv: %d people", nrow(read.csv(path))))
  invisible(NULL)
}

fetch_one_bvp <- function(pair) {
  # pair: c(batter_id, pitcher_id). Returns list(rows, attempted=TRUE) or NULL.
  b <- pair[1]; p <- pair[2]
  d <- tryCatch(mlb_get(sprintf("/people/%d/stats", b),
                        list(stats = "vsPlayer", opposingPlayerId = p)),
                error = function(e) NULL)
  if (is.null(d)) return(NULL)
  rows <- list()
  for (st in d$stats %||% list()) {
    if (is.null(st$type$displayName) || st$type$displayName != "vsPlayer") next  # skip vsPlayerTotal (career total, leaks)
    for (sp in st$splits %||% list()) {
      s <- sp$stat %||% list()
      pa <- as.integer(s$plateAppearances %||% 0)
      if (pa == 0 && as.integer(s$atBats %||% 0) == 0) next
      rows[[length(rows) + 1]] <- data.frame(
        batter_id = b, pitcher_id = p, season = as.integer(sp$season),
        plateAppearances = pa, atBats = as.integer(s$atBats %||% 0),
        hits = as.integer(s$hits %||% 0), doubles = as.integer(s$doubles %||% 0),
        triples = as.integer(s$triples %||% 0), homeRuns = as.integer(s$homeRuns %||% 0),
        baseOnBalls = as.integer(s$baseOnBalls %||% 0),
        hitByPitch = as.integer(s$hitByPitch %||% 0),
        sacFlies = as.integer(s$sacFlies %||% 0),
        strikeOuts = as.integer(s$strikeOuts %||% 0),
        totalBases = as.integer(s$totalBases %||% 0),
        runs = as.integer(s$runs %||% 0), rbi = as.integer(s$rbi %||% 0),
        stringsAsFactors = FALSE)
    }
  }
  list(rows = if (length(rows)) do.call(rbind, rows) else NULL)
}

fetch_bvp <- function(pairs) {
  # pairs: data.frame with batter_id, pitcher_id columns (or a list of pairs).
  path <- file.path(DATA_DIR, "bvp.csv")
  attempted_path <- file.path(DATA_DIR, "bvp_attempted.csv")
  done_keys <- character()
  if (file.exists(path)) {
    old <- read.csv(path, colClasses = c(batter_id = "integer", pitcher_id = "integer"))
    done_keys <- c(done_keys, paste(old$batter_id, old$pitcher_id, sep = "|"))
  }
  if (file.exists(attempted_path)) {
    att <- read.csv(attempted_path, colClasses = c(batter_id = "integer", pitcher_id = "integer"))
    done_keys <- c(done_keys, paste(att$batter_id, att$pitcher_id, sep = "|"))
  }
  all_keys <- paste(pairs$batter_id, pairs$pitcher_id, sep = "|")
  todo_idx <- which(!all_keys %in% done_keys)
  todo <- pairs[todo_idx, , drop = FALSE]
  message(sprintf("BvP pairs to fetch: %d (have %d)", nrow(todo), length(unique(done_keys))))
  if (nrow(todo) == 0) return(invisible(NULL))
  cores <- min(16L, parallel::detectCores(logical = TRUE))
  n_done <- 0L
  for (chunk_start in seq(1, nrow(todo), by = 2000)) {
    chunk <- todo[chunk_start:min(chunk_start + 1999, nrow(todo)), , drop = FALSE]
    pair_list <- lapply(seq_len(nrow(chunk)), function(i) c(chunk$batter_id[i], chunk$pitcher_id[i]))
    res <- par_lapply(pair_list, fetch_one_bvp, cores)
    failed <- chunk[vapply(res, is.null, logical(1)), , drop = FALSE]
    for (i in seq_len(nrow(failed))) {
      message(sprintf("  FAILED BvP %d vs %d", failed$batter_id[i], failed$pitcher_id[i]))
    }
    ok <- res[!vapply(res, is.null, logical(1))]
    new_rows <- do.call(rbind, lapply(ok, function(x) x$rows))
    # checkpoint attempted pairs so a resume skips no-history pairs too
    att_new <- data.frame(batter_id = chunk$batter_id, pitcher_id = chunk$pitcher_id)
    att_old <- if (file.exists(attempted_path)) read.csv(attempted_path, stringsAsFactors = FALSE) else NULL
    att_all <- unique(rbind(att_old, att_new))
    write.csv(att_all, attempted_path, row.names = FALSE, quote = FALSE, na = "")
    if (!is.null(new_rows) && nrow(new_rows) > 0) {
      old <- if (file.exists(path)) read.csv(path, stringsAsFactors = FALSE) else NULL
      new_rows <- rbind(old, new_rows)
      new_rows <- new_rows[order(new_rows$batter_id, new_rows$pitcher_id, new_rows$season), ]
      write.csv(new_rows, path, row.names = FALSE, quote = FALSE, na = "")
    }
    n_done <- n_done + nrow(chunk)
    message(sprintf("  BvP fetched: %d/%d", n_done, nrow(todo)))
  }
  message(sprintf("bvp.csv: %d pair-season rows",
                  if (file.exists(path)) nrow(read.csv(path)) else 0))
  invisible(NULL)
}

# ------------------------------------------------------------------- stages --
run_mlb <- function() {
  games <- fetch_schedules()
  games <- games[order(games$officialDate, games$gamePk), ]
  # Write booleans as True/False (Python format) so pandas reads them back
  # as booleans; quote=FALSE / na="" match the Python CSV writer.
  games$away_winner <- ifelse(games$away_winner, "True", "False")
  games$home_winner <- ifelse(games$home_winner, "True", "False")
  write.csv(games, file.path(DATA_DIR, "games.csv"), row.names = FALSE,
            quote = FALSE, na = "")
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
  starts$isHome <- ifelse(is.na(starts$isHome), NA_character_,
                          ifelse(starts$isHome, "True", "False"))
  write.csv(starts, file.path(DATA_DIR, "pitcher_starts.csv"), row.names = FALSE,
            quote = FALSE, na = "")
  message(sprintf("pitcher_starts.csv: %d starts", nrow(starts)))
  invisible(games)
}

run_hitters <- function(mode = "all") {
  games <- read.csv(file.path(DATA_DIR, "games.csv"), stringsAsFactors = FALSE)
  if (mode %in% c("all", "boxscores")) {
    fetch_boxscores(games$gamePk)
  }
  if (mode %in% c("all", "people")) {
    hl <- read.csv(file.path(DATA_DIR, "hitter_logs.csv"), stringsAsFactors = FALSE)
    ids <- unique(c(hl$batter_id,
                    games$home_pitcher_id[!is.na(games$home_pitcher_id)],
                    games$away_pitcher_id[!is.na(games$away_pitcher_id)]))
    fetch_people(ids)
  }
  if (mode %in% c("all", "bvp")) {
    lin <- read.csv(file.path(DATA_DIR, "lineups.csv"), stringsAsFactors = FALSE)
    games_by_pk <- games[!duplicated(games$gamePk), ]  # games.csv has 8 dup gamePks
    idx <- match(lin$gamePk, games_by_pk$gamePk)
    opp <- ifelse(lin$side == "home",
                  games_by_pk$away_pitcher_id[idx],
                  games_by_pk$home_pitcher_id[idx])
    pairs_df <- unique(data.frame(batter_id = lin$batter_id,
                                  pitcher_id = opp)[!is.na(opp), ])
    rownames(pairs_df) <- NULL
    message(sprintf("distinct lineup-batter vs opposing-SP pairs: %d", nrow(pairs_df)))
    fetch_bvp(pairs_df)
  }
  invisible(NULL)
}

# --------------------------------------------------------------------- main --
mode <- if (length(commandArgs(trailingOnly = TRUE)) >= 1) commandArgs(trailingOnly = TRUE)[1] else "all"
if (mode %in% c("all", "mlb")) run_mlb()
if (mode %in% c("all", "boxscores", "people", "bvp")) run_hitters(mode)
