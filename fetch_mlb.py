#!/usr/bin/env python3
"""Fetch MLB game data from the free MLB Stats API (no key required).

Outputs:
  data/games.csv          - one row per completed regular-season game, 2024-03-01..2026-09-27
  data/pitcher_starts.csv - one row per start (gamesStarted==1) from each probable
                            pitcher's game log, for the seasons they pitched in.

Leakage note: this script only FETCHES raw data. Leakage discipline is enforced
in build_features.py (point-in-time features; September features frozen Aug 31).
"""
import json, os, time, sys
from datetime import date
import requests

BASE = "https://statsapi.mlb.com/api/v1"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)
os.makedirs(os.path.join(DATA, "pitcher_logs"), exist_ok=True)

S = requests.Session()
S.headers.update({"User-Agent": "mlb-prediction-research/1.0"})

def get(url, params=None, retries=5):
    for i in range(retries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            time.sleep(1.0 * (i + 1))
        except requests.RequestException:
            time.sleep(1.0 * (i + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url} {params}")

def fetch_schedules():
    """Month-by-month schedule fetch for regular-season games."""
    games = []
    y, m = 2024, 3
    while (y, m) <= (2026, 9):
        start = f"{y:04d}-{m:02d}-01"
        if m == 12:
            end, ny, nm = f"{y:04d}-12-31", y + 1, 1
        else:
            import calendar
            end = f"{y:04d}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"
            ny, nm = y, m + 1
        d = get(f"{BASE}/schedule", params={
            "sportId": 1, "startDate": start, "endDate": end,
            "gameType": "R", "hydrate": "team,probablePitcher,venue",
        })
        for day in d.get("dates", []):
            for g in day.get("games", []):
                if g.get("status", {}).get("statusCode") != "F":
                    continue  # only completed games
                t = g["teams"]
                games.append({
                    "gamePk": g["gamePk"],
                    "gameDate": g["gameDate"],          # scheduled first pitch, UTC ISO
                    "officialDate": g["officialDate"],
                    "season": g["season"],
                    "gameType": g["gameType"],
                    "venue_id": g["venue"]["id"],
                    "venue_name": g["venue"]["name"],
                    "away_team_id": t["away"]["team"]["id"],
                    "away_abbr": t["away"]["team"]["abbreviation"],
                    "away_name": t["away"]["team"]["name"],
                    "away_score": t["away"].get("score"),
                    "away_winner": bool(t["away"].get("isWinner")),
                    "away_pitcher_id": (t["away"].get("probablePitcher") or {}).get("id"),
                    "away_pitcher_name": (t["away"].get("probablePitcher") or {}).get("fullName"),
                    "home_team_id": t["home"]["team"]["id"],
                    "home_abbr": t["home"]["team"]["abbreviation"],
                    "home_name": t["home"]["team"]["name"],
                    "home_score": t["home"].get("score"),
                    "home_winner": bool(t["home"].get("isWinner")),
                    "home_pitcher_id": (t["home"].get("probablePitcher") or {}).get("id"),
                    "home_pitcher_name": (t["home"].get("probablePitcher") or {}).get("fullName"),
                })
        print(f"  {start}..{end}: {len(games)} games so far", flush=True)
        y, m = ny, nm
    return games

def ip_to_outs(ip_str):
    """'5.2' -> 17 outs (5 innings + 2 outs)."""
    if ip_str is None:
        return 0
    s = str(ip_str)
    if "." in s:
        whole, frac = s.split(".")
        return int(whole) * 3 + int(frac)
    return int(s) * 3

def fetch_pitcher_logs(games):
    """Game logs for every distinct probable pitcher, per season pitched."""
    pitchers = {}  # pitcher_id -> set(seasons)
    for g in games:
        for pid_key, season in (("away_pitcher_id", g["season"]), ("home_pitcher_id", g["season"])):
            pid = g.get(pid_key)
            if pid:
                pitchers.setdefault(int(pid), set()).add(int(season))
    print(f"Distinct probable pitchers: {len(pitchers)}; pitcher-season fetches: "
          f"{sum(len(v) for v in pitchers.values())}", flush=True)
    starts = []
    n = 0
    for pid, seasons in sorted(pitchers.items()):
        for season in sorted(seasons):
            cache = os.path.join(DATA, "pitcher_logs", f"{pid}_{season}.json")
            if os.path.exists(cache):
                with open(cache) as f:
                    d = json.load(f)
            else:
                d = get(f"{BASE}/people/{pid}/stats",
                        params={"stats": "gameLog", "season": season, "group": "pitching"})
                with open(cache, "w") as f:
                    json.dump(d, f)
                time.sleep(0.05)
            for sp in d.get("stats", [{}])[0].get("splits", []):
                st = sp["stat"]
                if st.get("gamesStarted") != 1:
                    continue
                starts.append({
                    "pitcher_id": pid,
                    "season": season,
                    "date": sp["date"],
                    "gamePk": sp.get("game", {}).get("gamePk"),
                    "team_id": sp.get("team", {}).get("id"),
                    "opponent_id": sp.get("opponent", {}).get("id"),
                    "isHome": sp.get("isHome"),
                    "outs": ip_to_outs(st.get("inningsPitched")),
                    "earned_runs": st.get("earnedRuns", 0),
                    "runs": st.get("runs", 0),
                    "hits": st.get("hits", 0),
                    "strikeouts": st.get("strikeOuts", 0),
                    "walks": st.get("baseOnBalls", 0),
                    "batters_faced": st.get("battersFaced", 0),
                })
            n += 1
            if n % 200 == 0:
                print(f"  pitcher-season logs fetched: {n}", flush=True)
    return starts

if __name__ == "__main__":
    import pandas as pd
    games = fetch_schedules()
    gdf = pd.DataFrame(games)
    gdf = gdf.sort_values(["officialDate", "gamePk"]).reset_index(drop=True)
    gdf.to_csv(os.path.join(DATA, "games.csv"), index=False)
    print(f"games.csv: {len(gdf)} games "
          f"({gdf.officialDate.min()} .. {gdf.officialDate.max()})")
    print("by season:\n", gdf.groupby("season").size().to_string())
    print("September 2026 games:", int(((gdf.officialDate >= "2026-09-01") & (gdf.officialDate <= "2026-09-27")).sum()))
    print("missing probable pitchers:",
          int(gdf.away_pitcher_id.isna().sum() + gdf.home_pitcher_id.isna().sum()),
          "of", 2 * len(gdf))
    starts = fetch_pitcher_logs(games)
    sdf = pd.DataFrame(starts).sort_values(["date", "pitcher_id"]).reset_index(drop=True)
    sdf.to_csv(os.path.join(DATA, "pitcher_starts.csv"), index=False)
    print(f"pitcher_starts.csv: {len(sdf)} starts")
