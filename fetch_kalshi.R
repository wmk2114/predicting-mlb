#!/usr/bin/env Rscript
# fetch_kalshi.R — Kalshi market prices for September 2026 MLB games, as
# close to first pitch as possible.
#
# Source: Kalshi public Trade API (no auth needed for public market data),
#   https://api.elections.kalshi.com/trade-api/v2
# Series: KXMLBGAME ("Professional Baseball Game"). Each event has two
# markets, one per team ("<Team> wins").
#
# Price definition (documented, reproducible): for each market, pull
# 1-minute candlesticks from the historical endpoint (all September 2026
# markets settled before Kalshi's historical cutoff of 2026-10-06T00:00:00Z)
# over the window [first_pitch - 3h, first_pitch] and take the LAST candle
# with end_period_ts <= first_pitch_ts. Price = that candle's trade-price
# close if a trade occurred, else its previous price, else the midpoint of
# the yes bid/ask close. First pitch is proxied by the MLB schedule's
# gameDate (scheduled start, UTC); the actual first pitch can differ by a
# few minutes for delays.
#
# Market-implied probability = price (dollars per $1 payout).
#
# API notes (learned by probing, Dec 2026):
#   - The live /markets endpoint only serves recent events; settled events
#     older than the live window return an empty list and must be fetched
#     from /historical/markets instead. This script tries historical first
#     for September events, falling back to live.
#   - Candlesticks for settled markets live under
#     /historical/markets/{ticker}/candlesticks when the market settled
#     before the /historical/cutoff market_settled_ts (2026-10-06T00:00:00Z
#     here); otherwise the live /series/KXMLBGAME/markets/{ticker}/
#     candlesticks route applies.
#
# Responses are cached under data/kalshi_markets/ and data/kalshi_candles/
# so re-runs resume instead of re-fetching. Candle caches are keyed by
# (market, first-pitch window): two September games can share one Kalshi
# market (suspended games listed twice in the MLB schedule), and their first
# pitches differ by hours, so a ticker-only cache would serve one game's
# window to the other. See fetch_candles().
#
# Output: data/kalshi_prices.csv, one row per September regular-season game
# that could be matched to a Kalshi event, with a coverage report.
#
# This is a line-for-line port of fetch_kalshi.py.
#
# Usage:  Rscript fetch_kalshi.R
# Requires: httr, jsonlite, lubridate

suppressPackageStartupMessages({
  library(httr)
  library(jsonlite)
  library(lubridate)
})

SCRIPT_DIR <- (function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f)) dirname(normalizePath(sub("^--file=", "", f[1])))
  else getwd()
})()
DATA_DIR <- file.path(SCRIPT_DIR, "data")
dir.create(file.path(DATA_DIR, "kalshi_markets"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(DATA_DIR, "kalshi_candles"), recursive = TRUE, showWarnings = FALSE)

BASE_URL <- "https://api.elections.kalshi.com/trade-api/v2"
ET <- "America/New_York"

kalshi_get <- function(path, query = list(), retries = 5) {
  url <- paste0(BASE_URL, path)
  for (i in seq_len(retries)) {
    resp <- tryCatch(
      GET(url, query = query,
          user_agent("mlb-prediction-research/1.0 (R)"), timeout(30)),
      error = function(e) NULL
    )
    if (!is.null(resp) && status_code(resp) == 200) {
      return(fromJSON(content(resp, as = "text", encoding = "UTF-8"),
                      simplifyVector = FALSE))
    }
    Sys.sleep(1 * i)
  }
  stop("GET failed after ", retries, " tries: ", url)
}

# Kalshi event-title team strings -> MLB abbreviations
TITLE_TEAM_TO_ABBR <- c(
  "Chicago C" = "CHC", "Chicago WS" = "CWS", "New York Y" = "NYY",
  "New York M" = "NYM", "Los Angeles D" = "LAD", "Los Angeles A" = "LAA",
  "Athletics" = "ATH", "Arizona" = "AZ", "Atlanta" = "ATL",
  "Baltimore" = "BAL", "Boston" = "BOS", "Cincinnati" = "CIN",
  "Cleveland" = "CLE", "Colorado" = "COL", "Detroit" = "DET",
  "Houston" = "HOU", "Kansas City" = "KC", "Miami" = "MIA",
  "Milwaukee" = "MIL", "Minnesota" = "MIN", "Philadelphia" = "PHI",
  "Pittsburgh" = "PIT", "San Diego" = "SD", "San Francisco" = "SF",
  "Seattle" = "SEA", "St. Louis" = "STL", "Tampa Bay" = "TB",
  "Texas" = "TEX", "Toronto" = "TOR", "Washington" = "WSH",
  "Sacramento" = "ATH", "A's" = "ATH"
)

parse_event_title <- function(title) {
  # 'Detroit vs Minnesota', 'Game 2: Chicago C vs San Diego',
  # 'Baltimore vs New York Y (Game 1)', 'Chicago C vs Boston: Game 1'
  # -> c(away_abbr, home_abbr). Title lists away vs home.
  t <- trimws(title %||% "")
  t <- sub("^Game \\d+:\\s*", "", t, perl = TRUE)
  t <- sub("\\s*\\(Game \\d+\\)\\s*$", "", t, perl = TRUE)
  t <- sub(":\\s*Game \\d+\\s*$", "", t, perl = TRUE)
  m <- regmatches(t, regexec("^(.+) vs (.+)$", t, perl = TRUE))[[1]]
  if (length(m) < 3) return(c(NA_character_, NA_character_))
  # NOTE: [[ on a named atomic vector ERRORS for a missing name in R, so
  # use single-bracket indexing (returns NA for a missing name).
  away <- unname(TITLE_TEAM_TO_ABBR[trimws(m[2])])
  home <- unname(TITLE_TEAM_TO_ABBR[trimws(m[3])])
  c(away, home)
}
`%||%` <- function(a, b) if (is.null(a)) b else a

fetch_september_events <- function() {
  # Paginate settled KXMLBGAME events, newest first, until before Sep 2026.
  events <- list(); cursor <- NULL; scanned <- 0L
  repeat {
    params <- list(series_ticker = "KXMLBGAME", status = "settled", limit = 200)
    if (!is.null(cursor)) params$cursor <- cursor
    d <- kalshi_get("/events", params)
    evs <- d$events %||% list()
    scanned <- scanned + length(evs)
    for (e in evs) {
      t <- e$event_ticker %||% ""
      m <- regmatches(t, regexec("-26(SEP|OCT|AUG)(\\d{2})", t, perl = TRUE))[[1]]
      if (length(m) < 3) next
      mon <- m[2]; day <- as.integer(m[3])
      if (mon == "SEP" && day >= 1 && day <= 27) events[[length(events) + 1]] <- e
    }
    if (length(evs) > 0) {
      oldest <- evs[[length(evs)]]$event_ticker %||% ""
      if (grepl("-26(AUG|JUL|JUN|MAY|APR|MAR|FEB|JAN)", oldest, perl = TRUE)) break
    }
    cursor <- d$cursor
    if (is.null(cursor) || scanned > 5000) break
    Sys.sleep(0.1)
  }
  message(sprintf("scanned %d settled events; September 1-27 events: %d",
                  scanned, length(events)))
  events
}

get_markets <- function(event_ticker) {
  # Markets for an event (cached). Historical endpoint first: the live
  # /markets endpoint only serves recent events and returns empty for old
  # settled ones.
  cache_path <- file.path(DATA_DIR, "kalshi_markets", paste0(event_ticker, ".json"))
  if (file.exists(cache_path)) {
    return(fromJSON(cache_path, simplifyVector = FALSE))
  }
  d <- kalshi_get("/historical/markets", list(event_ticker = event_ticker))
  mkts <- d$markets %||% list()
  if (length(mkts) == 0) {
    d <- kalshi_get("/markets", list(event_ticker = event_ticker))
    mkts <- d$markets %||% list()
  }
  writeLines(toJSON(mkts, auto_unbox = TRUE, pretty = TRUE), cache_path)
  mkts
}

fetch_candles <- function(market_ticker, first_pitch_ts, settled_ts, cutoff_ts) {
  # 1-minute candles for a market over [first_pitch-3h, first_pitch].
  # Cached per (market, window): two September games can share one Kalshi
  # market (a suspended game listed twice in the MLB schedule, e.g. gamePks
  # 824784/824785 share KXMLBGAME-26SEP231835TORBAL, first pitches 5h apart;
  # 823489/823491 share KXMLBGAME-26SEP251905BALNYY), so a cache keyed by
  # ticker alone would serve one game's window to the other. The windowed
  # file is the authoritative cache. A legacy per-ticker file is reused only
  # when its candles actually cover this window (last candle within 2 min of
  # first pitch, first candle no later than ~3h before it); otherwise a fresh
  # fetch is made and stored under the windowed name. This keeps prices
  # identical to the Python run, which fetched each game's own window
  # (concurrently) in its original run.
  start_ts <- first_pitch_ts - 3 * 3600
  windowed_path <- file.path(DATA_DIR, "kalshi_candles",
                             sprintf("%s_%d.json", market_ticker, first_pitch_ts))
  if (file.exists(windowed_path)) {
    return(fromJSON(windowed_path, simplifyVector = FALSE))
  }
  legacy_path <- file.path(DATA_DIR, "kalshi_candles", paste0(market_ticker, ".json"))
  if (file.exists(legacy_path)) {
    d <- fromJSON(legacy_path, simplifyVector = FALSE)
    ends <- vapply(d$candlesticks %||% list(),
                   function(c) as.numeric(c$end_period_ts), numeric(1))
    if (length(ends) > 0 && max(ends) <= first_pitch_ts &&
        max(ends) >= first_pitch_ts - 120 &&
        min(ends) <= first_pitch_ts - 3 * 3600 + 600) {
      return(d)
    }
    # legacy file covers a different window: fall through to a fresh fetch
  }
  if (settled_ts < cutoff_ts) {  # settled before Kalshi's historical cutoff
    url <- sprintf("/historical/markets/%s/candlesticks", market_ticker)
  } else {
    url <- sprintf("/series/KXMLBGAME/markets/%s/candlesticks", market_ticker)
  }
  d <- kalshi_get(url, list(start_ts = start_ts, end_ts = first_pitch_ts,
                            period_interval = 1))
  writeLines(toJSON(d, auto_unbox = TRUE, pretty = TRUE), windowed_path)
  d
}

price_from_candles <- function(d) {
  # Last candle's price: trade close, else previous trade, else bid/ask mid.
  candles <- d$candlesticks %||% list()
  if (length(candles) == 0) return(list(price = NA_real_, end_ts = NA_real_, source = "no_candles"))
  last <- candles[[length(candles)]]
  end_ts <- last$end_period_ts
  price <- last$price %||% list()
  # Mirror Python's `price.get("close") or price.get("previous")`: a 0 close
  # is falsy and falls through to previous.
  close <- price$close
  p <- close
  if (is.null(p) || length(p) == 0 || is.na(p) || p == 0) p <- price$previous
  source <- if (!is.null(close)) "trade_close" else "trade_previous"
  if (is.null(p) || length(p) == 0 || is.na(p)) {
    bid <- (last$yes_bid %||% list())$close
    ask <- (last$yes_ask %||% list())$close
    if (!is.null(bid) && !is.null(ask)) {
      p <- (as.numeric(bid) + as.numeric(ask)) / 2
      source <- "bid_ask_mid"
    }
  }
  if (is.null(p) || length(p) == 0 || is.na(p)) {
    return(list(price = NA_real_, end_ts = end_ts, source = "no_price"))
  }
  list(price = as.numeric(p), end_ts = end_ts, source = source)
}

# --- main -------------------------------------------------------------------
games <- read.csv(file.path(DATA_DIR, "games.csv"), stringsAsFactors = FALSE)
games$gameDate <- as.POSIXct(games$gameDate, format = "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
sept <- games[games$officialDate >= "2026-09-01" & games$officialDate <= "2026-09-27", ]
message(sprintf("September regular-season games in MLB data: %d", nrow(sept)))
gameDate_et <- with_tz(sept$gameDate, ET)
sept$et_date <- format(gameDate_et, "%Y-%m-%d")

events <- fetch_september_events()

by_key <- new.env(hash = TRUE, parent = emptyenv())
for (e in events) {
  t <- e$event_ticker %||% ""
  m <- regmatches(t, regexec("-26SEP(\\d{2})(\\d{4})", t, perl = TRUE))[[1]]
  if (length(m) < 3) next
  day <- as.integer(m[2]); hhmm <- m[3]
  ab <- parse_event_title(e$title %||% "")
  away <- ab[1]; home <- ab[2]
  if (is.na(away) || is.na(home)) {
    message(sprintf("  !! could not parse title: %s %s", e$title %||% "", t))
    next
  }
  key <- paste(sprintf("2026-09-%02d", day), away, home, sep = "|")
  cur <- if (exists(key, envir = by_key, inherits = FALSE)) get(key, envir = by_key) else list()
  cur[[length(cur) + 1]] <- list(hhmm = hhmm, event = e)
  assign(key, cur, envir = by_key)
}

cutoff <- kalshi_get("/historical/cutoff")
settled_cutoff <- as.numeric(as.POSIXct(cutoff$market_settled_ts,
                                        format = "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"))
message(sprintf("Kalshi historical cutoff (market_settled_ts): %s",
                cutoff$market_settled_ts))

# Match games to events and build the candle-fetch job list.
rows <- list(); unmatched <- integer()
for (i in seq_len(nrow(sept))) {
  g <- sept[i, ]
  key <- paste(g$et_date, g$away_abbr, g$home_abbr, sep = "|")
  cands <- if (exists(key, envir = by_key, inherits = FALSE)) get(key, envir = by_key) else list()
  if (length(cands) == 0) {
    unmatched <- c(unmatched, g$gamePk)
    next
  }
  sched_hhmm <- format(gameDate_et[i], "%H%M")
  dists <- vapply(cands, function(c) abs(as.integer(c$hhmm) - as.integer(sched_hhmm)), numeric(1))
  ev <- cands[[which.min(dists)]]$event
  mkts <- get_markets(ev$event_ticker)
  # by_team: ticker's last hyphen-separated token is the team abbreviation
  by_team <- list()
  for (mk in mkts) by_team[[sub(".*-", "", mk$ticker)]] <- mk
  first_pitch_ts <- as.numeric(g$gameDate)
  # or_na: as.data.frame drops NULL list elements, so normalise to NA first.
  or_na <- function(x) if (is.null(x)) NA_character_ else x
  row <- list(gamePk = g$gamePk, officialDate = g$officialDate,
              away_abbr = g$away_abbr, home_abbr = g$home_abbr,
              event_ticker = ev$event_ticker,
              home_market = or_na((by_team[[g$home_abbr]] %||% list())$ticker),
              away_market = or_na((by_team[[g$away_abbr]] %||% list())$ticker),
              home_result = or_na((by_team[[g$home_abbr]] %||% list())$result),
              away_result = or_na((by_team[[g$away_abbr]] %||% list())$result),
              first_pitch_ts = first_pitch_ts)
  for (side in c("home", "away")) {
    abbr <- g[[paste0(side, "_abbr")]]
    mk <- by_team[[abbr]]
    if (!is.null(mk)) {
      settled_ts <- as.numeric(as.POSIXct(mk$close_time,
                                          format = "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"))
      d <- fetch_candles(mk$ticker, first_pitch_ts, settled_ts, settled_cutoff)
      pr <- price_from_candles(d)
      row[[paste0(side, "_price")]] <- pr$price
      row[[paste0(side, "_price_source")]] <- pr$source
      row[[paste0(side, "_price_ts")]] <- pr$end_ts
    } else {
      row[[paste0(side, "_price")]] <- NA_real_
      row[[paste0(side, "_price_source")]] <- "no_market"
      row[[paste0(side, "_price_ts")]] <- NA_real_
    }
  }
  pts <- row$home_price_ts
  if (is.null(pts) || is.na(pts)) pts <- row$away_price_ts
  row$minutes_before_first_pitch <- if (!is.null(pts) && !is.na(pts)) (first_pitch_ts - pts) / 60 else NA_real_
  row$first_pitch_ts <- NULL
  rows[[length(rows) + 1]] <- row
}
message(sprintf("matched %d games to Kalshi events; %d unmatched",
                length(rows), length(unmatched)))

out <- do.call(rbind, lapply(rows, function(r) as.data.frame(r, stringsAsFactors = FALSE)))
# Keep Python's column order: home_price, home_price_source, home_price_ts,
# away_price, away_price_source, away_price_ts, minutes_before_first_pitch
out <- out[, c("gamePk", "officialDate", "away_abbr", "home_abbr", "event_ticker",
               "home_market", "away_market", "home_result", "away_result",
               "home_price", "home_price_source", "home_price_ts",
               "away_price", "away_price_source", "away_price_ts",
               "minutes_before_first_pitch")]
write.csv(out, file.path(DATA_DIR, "kalshi_prices.csv"), row.names = FALSE, na = "")
message(sprintf("\nkalshi_prices.csv: %d games matched of %d September games",
                nrow(out), nrow(sept)))
message(sprintf("unmatched games (no Kalshi event): %d -> %s",
                length(unmatched), paste(head(unmatched, 10), collapse = ", ")))
message(sprintf("markets with no usable price: %d",
                sum(is.na(out$home_price)) + sum(is.na(out$away_price))))
print(table(out$home_price_source))
if (nrow(out)) {
  print(summary(out$minutes_before_first_pitch))
}
