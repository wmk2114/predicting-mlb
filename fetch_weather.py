#!/usr/bin/env python3
"""Fetch hourly weather at first-pitch time for every MLB ballpark.

Source: Open-Meteo Archive API (free, no key):
  https://archive-api.open-meteo.com/v1/archive
One call per venue for 2024-01-01..2026-09-27, hourly temperature, precipitation,
wind speed and wind direction, in UTC so it joins directly to the MLB gameDate.

Venue coordinates are the well-known public locations of the 30 parks.
Output: data/weather/{venue_id}.csv
"""
import os, time
import requests
import pandas as pd

BASE = "https://archive-api.open-meteo.com/v1/archive"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "weather")
os.makedirs(DATA, exist_ok=True)

# venue_id -> (name, lat, lon, tz). Coordinates: public locations of the parks.
VENUES = {
    2529: ("Sutter Health Park", 38.5816, -121.5187, "America/Los_Angeles"),
    4705: ("Truist Park", 33.8908, -84.4675, "America/New_York"),
    15: ("Chase Field", 33.4453, -112.0667, "America/Phoenix"),
    2: ("Oriole Park at Camden Yards", 39.2839, -76.6217, "America/New_York"),
    3: ("Fenway Park", 42.3467, -71.0972, "America/New_York"),
    17: ("Wrigley Field", 41.9484, -87.6553, "America/Chicago"),
    2602: ("Great American Ball Park", 39.0975, -84.5063, "America/New_York"),
    5: ("Progressive Field", 41.4962, -81.6852, "America/New_York"),
    19: ("Coors Field", 39.7561, -104.9942, "America/Denver"),
    4: ("Rate Field", 41.8300, -87.6339, "America/Chicago"),
    2394: ("Comerica Park", 42.3390, -83.0485, "America/Detroit"),
    2392: ("Daikin Park", 29.7572, -95.3555, "America/Chicago"),
    7: ("Kauffman Stadium", 39.0517, -94.4803, "America/Chicago"),
    1: ("Angel Stadium", 33.8003, -117.8827, "America/Los_Angeles"),
    22: ("Dodger Stadium", 34.0739, -118.2400, "America/Los_Angeles"),
    4169: ("loanDepot park", 25.7781, -80.2197, "America/New_York"),
    32: ("American Family Field", 43.0283, -87.9711, "America/Chicago"),
    3312: ("Target Field", 44.9817, -93.2778, "America/Chicago"),
    3289: ("Citi Field", 40.7571, -73.8458, "America/New_York"),
    3313: ("Yankee Stadium", 40.8296, -73.9262, "America/New_York"),
    2681: ("Citizens Bank Park", 39.9057, -75.1664, "America/New_York"),
    31: ("PNC Park", 40.4469, -80.0057, "America/New_York"),
    2680: ("Petco Park", 32.7073, -117.1566, "America/Los_Angeles"),
    680: ("T-Mobile Park", 47.5914, -122.3325, "America/Los_Angeles"),
    2395: ("Oracle Park", 37.7786, -122.3893, "America/Los_Angeles"),
    2889: ("Busch Stadium", 38.6226, -90.1928, "America/Chicago"),
    12: ("Tropicana Field", 27.7683, -82.6534, "America/New_York"),
    5325: ("Globe Life Field", 32.7473, -97.0812, "America/Chicago"),
    14: ("Rogers Centre", 43.6414, -79.3894, "America/Toronto"),
    3309: ("Nationals Park", 38.8731, -77.0074, "America/New_York"),
    # Additional venues used 2024-2026: former homes and special-event parks.
    10: ("Oakland Coliseum", 37.7516, -122.2005, "America/Los_Angeles"),
    2397: ("Tokyo Dome", 35.7056, 139.7519, "Asia/Tokyo"),
    2523: ("George M. Steinbrenner Field", 27.9808, -82.4003, "America/New_York"),
    2735: ("Journey Bank Ballpark", 41.2380, -76.9842, "America/New_York"),
    3949: ("Rickwood Field", 33.5036, -86.8536, "America/Chicago"),
    5150: ("Gocheok Sky Dome", 37.4982, 126.8671, "Asia/Seoul"),
    5340: ("Estadio Alfredo Harp Helu", 19.4066, -99.0919, "America/Mexico_City"),
    5355: ("Las Vegas Ballpark", 36.1636, -115.2956, "America/Los_Angeles"),
    5381: ("London Stadium", 51.5386, -0.0165, "Europe/London"),
    5445: ("Field of Dreams", 42.4967, -90.9789, "America/Chicago"),
    6130: ("Bristol Motor Speedway", 36.5167, -82.2539, "America/New_York"),
}

if __name__ == "__main__":
    for vid, (name, lat, lon, tz) in sorted(VENUES.items()):
        out = os.path.join(DATA, f"{vid}.csv")
        if os.path.exists(out):
            print(f"  {vid} {name}: cached", flush=True)
            continue
        r = requests.get(BASE, params={
            "latitude": lat, "longitude": lon,
            "start_date": "2024-01-01", "end_date": "2026-09-27",
            "hourly": "temperature_2m,precipitation,wind_speed_10m,wind_direction_10m",
            "timezone": "UTC",
        }, timeout=120)
        r.raise_for_status()
        h = r.json()["hourly"]
        df = pd.DataFrame({
            "time_utc": pd.to_datetime(h["time"]),
            "temp_c": h["temperature_2m"],
            "precip_mm": h["precipitation"],
            "wind_kph": h["wind_speed_10m"],
            "wind_dir_deg": h["wind_direction_10m"],
        })
        df.to_csv(out, index=False)
        print(f"  {vid} {name}: {len(df)} hourly rows", flush=True)
        time.sleep(0.5)
    print("weather fetch done")
