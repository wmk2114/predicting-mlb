#!/usr/bin/env Rscript
# fetch_weather.R — hourly weather at first-pitch time for every MLB ballpark.
#
# Source: Open-Meteo Archive API (free, no key):
#   https://archive-api.open-meteo.com/v1/archive
# One call per venue for 2024-01-01..2026-09-27, hourly temperature,
# precipitation, wind speed and wind direction, in UTC so it joins directly
# to the MLB gameDate.
#
# Venue coordinates are the well-known public locations of the 30 parks
# plus former homes and special-event parks used 2024-2026.
#
# Output: data/weather/{venue_id}.csv
#   time_utc,temp_c,precip_mm,wind_kph,wind_dir_deg
#
# This is a line-for-line port of fetch_weather.py. Existing files are
# skipped (cached), so re-runs resume instead of re-fetching.
#
# Usage:  Rscript fetch_weather.R
# Requires: httr, jsonlite

suppressPackageStartupMessages({
  library(httr)
  library(jsonlite)
})

SCRIPT_DIR <- (function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- grep("^--file=", args, value = TRUE)
  if (length(f)) dirname(normalizePath(sub("^--file=", "", f[1])))
  else getwd()
})()
DATA_DIR <- file.path(SCRIPT_DIR, "data", "weather")
dir.create(DATA_DIR, recursive = TRUE, showWarnings = FALSE)

BASE_URL <- "https://archive-api.open-meteo.com/v1/archive"

# venue_id -> list(name, lat, lon, tz). Coordinates: public locations of the parks.
VENUES <- list(
  "2529" = list("Sutter Health Park", 38.5816, -121.5187, "America/Los_Angeles"),
  "4705" = list("Truist Park", 33.8908, -84.4675, "America/New_York"),
  "15"   = list("Chase Field", 33.4453, -112.0667, "America/Phoenix"),
  "2"    = list("Oriole Park at Camden Yards", 39.2839, -76.6217, "America/New_York"),
  "3"    = list("Fenway Park", 42.3467, -71.0972, "America/New_York"),
  "17"   = list("Wrigley Field", 41.9484, -87.6553, "America/Chicago"),
  "2602" = list("Great American Ball Park", 39.0975, -84.5063, "America/New_York"),
  "5"    = list("Progressive Field", 41.4962, -81.6852, "America/New_York"),
  "19"   = list("Coors Field", 39.7561, -104.9942, "America/Denver"),
  "4"    = list("Rate Field", 41.8300, -87.6339, "America/Chicago"),
  "2394" = list("Comerica Park", 42.3390, -83.0485, "America/Detroit"),
  "2392" = list("Daikin Park", 29.7572, -95.3555, "America/Chicago"),
  "7"    = list("Kauffman Stadium", 39.0517, -94.4803, "America/Chicago"),
  "1"    = list("Angel Stadium", 33.8003, -117.8827, "America/Los_Angeles"),
  "22"   = list("Dodger Stadium", 34.0739, -118.2400, "America/Los_Angeles"),
  "4169" = list("loanDepot park", 25.7781, -80.2197, "America/New_York"),
  "32"   = list("American Family Field", 43.0283, -87.9711, "America/Chicago"),
  "3312" = list("Target Field", 44.9817, -93.2778, "America/Chicago"),
  "3289" = list("Citi Field", 40.7571, -73.8458, "America/New_York"),
  "3313" = list("Yankee Stadium", 40.8296, -73.9262, "America/New_York"),
  "2681" = list("Citizens Bank Park", 39.9057, -75.1664, "America/New_York"),
  "31"   = list("PNC Park", 40.4469, -80.0057, "America/New_York"),
  "2680" = list("Petco Park", 32.7073, -117.1566, "America/Los_Angeles"),
  "680"  = list("T-Mobile Park", 47.5914, -122.3325, "America/Los_Angeles"),
  "2395" = list("Oracle Park", 37.7786, -122.3893, "America/Los_Angeles"),
  "2889" = list("Busch Stadium", 38.6226, -90.1928, "America/Chicago"),
  "12"   = list("Tropicana Field", 27.7683, -82.6534, "America/New_York"),
  "5325" = list("Globe Life Field", 32.7473, -97.0812, "America/Chicago"),
  "14"   = list("Rogers Centre", 43.6414, -79.3894, "America/Toronto"),
  "3309" = list("Nationals Park", 38.8731, -77.0074, "America/New_York"),
  # Additional venues used 2024-2026: former homes and special-event parks.
  "10"   = list("Oakland Coliseum", 37.7516, -122.2005, "America/Los_Angeles"),
  "2397" = list("Tokyo Dome", 35.7056, 139.7519, "Asia/Tokyo"),
  "2523" = list("George M. Steinbrenner Field", 27.9808, -82.4003, "America/New_York"),
  "2735" = list("Journey Bank Ballpark", 41.2380, -76.9842, "America/New_York"),
  "3949" = list("Rickwood Field", 33.5036, -86.8536, "America/Chicago"),
  "5150" = list("Gocheok Sky Dome", 37.4982, 126.8671, "Asia/Seoul"),
  "5340" = list("Estadio Alfredo Harp Helu", 19.4066, -99.0919, "America/Mexico_City"),
  "5355" = list("Las Vegas Ballpark", 36.1636, -115.2956, "America/Los_Angeles"),
  "5381" = list("London Stadium", 51.5386, -0.0165, "Europe/London"),
  "5445" = list("Field of Dreams", 42.4967, -90.9789, "America/Chicago"),
  "6130" = list("Bristol Motor Speedway", 36.5167, -82.2539, "America/New_York")
)

# venue_id -> tz string (used by build_features.R for local hour / day of week)
VENUE_TZ <- vapply(VENUES, function(v) v[[4]], character(1))

for (vid in sort(as.integer(names(VENUES)))) {
  v <- VENUES[[as.character(vid)]]
  name <- v[[1]]; lat <- v[[2]]; lon <- v[[3]]
  out <- file.path(DATA_DIR, sprintf("%d.csv", vid))
  if (file.exists(out)) {
    message(sprintf("  %d %s: cached", vid, name))
    next
  }
  resp <- GET(BASE_URL, query = list(
    latitude = lat, longitude = lon,
    start_date = "2024-01-01", end_date = "2026-09-27",
    hourly = "temperature_2m,precipitation,wind_speed_10m,wind_direction_10m",
    timezone = "UTC"
  ), user_agent("mlb-prediction-research/1.0 (R)"), timeout(120))
  stop_for_status(resp)
  h <- fromJSON(content(resp, as = "text", encoding = "UTF-8"))$hourly
  df <- data.frame(
    time_utc = h$time,  # "2024-01-01T00:00" in the API; Python wrote "2024-01-01 00:00:00"
    temp_c = h$temperature_2m,
    precip_mm = h$precipitation,
    wind_kph = h$wind_speed_10m,
    wind_dir_deg = h$wind_direction_10m,
    stringsAsFactors = FALSE
  )
  # Normalise the timestamp to the Python format "YYYY-MM-DD HH:MM:SS" so the
  # R and Python weather files are interchangeable.
  df$time_utc <- format(as.POSIXct(df$time_utc, format = "%Y-%m-%dT%H:%M", tz = "UTC"),
                        "%Y-%m-%d %H:%M:%S")
  write.csv(df, out, row.names = FALSE)
  message(sprintf("  %d %s: %d hourly rows", vid, name, nrow(df)))
  Sys.sleep(0.5)
}
message("weather fetch done")
