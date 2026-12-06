#!/usr/bin/env python3
"""Fetch hitter data from the free MLB Stats API (no key required).

Outputs (all under data/):
  data/hitter_logs.csv - one row per batter appearance in a game, 2024-2026
                         (extracted from /game/{gamePk}/boxscore; the raw
                         boxscore JSON, ~190 KB/game, is NOT cached - the
                         extracted CSVs are the cache, so re-runs resume
                         by gamePk instead of re-fetching everything).
  data/lineups.csv     - starting 9 per team per game (boxscore battingOrder)
  data/people.csv      - batSide / pitchHand / name for every batter and
                         probable starting pitcher encountered
  data/bvp.csv         - batter-vs-pitcher history, one row per
                         (batter, pitcher, season) from the vsPlayer
                         endpoint (per-season splits; see leakage note)

Leakage note: this script only FETCHES raw data. Leakage discipline is
enforced in build_features.py. Two API facts matter there:
  * vsPlayer ignores season/startDate params on the TOTAL split (it returns
    the career total through the present day), but the per-season splits in
    the second stats block ARE per season. build_features.py therefore uses
    only seasons strictly BEFORE the target game's season for BvP features
    (2024-25 only for 2026 games, incl. September) - never the total, never
    the current season. That is leakage-free but coarse: in-season 2026
    matchups are not reflected.
  * The stats endpoint's sitCodes param is ignored for season stats and
    statSplits returns no splits (probed 2026-12-06), so there is NO cheap
    true PA-level platoon split (batter vs LHP / pitcher vs LHB) in the
    API. The only PA-level source is the per-game live feed
    (/api/v1.1/game/{gamePk}/feed/live, ~815 KB/game, ~6 GB for 7,285
    games), which is not a cheap fetch. Platoon splits in this project are
    therefore STARTER-HANDEDNESS proxies (see build_features.py): a
    batter's/game's batting is bucketed by the opposing STARTING pitcher's
    hand, and pitcher-vs-hand splits are built by aggregating the BvP
    pairs by batter batSide. Both are labelled as proxies, not true splits.
"""
import json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

BASE = "https://statsapi.mlb.com/api/v1"
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)

_local = threading.local()

def session():
    if not getattr(_local, "s", None):
        s = requests.Session()
        s.headers.update({"User-Agent": "mlb-prediction-research/1.0"})
        _local.s = s
    return _local.s

def get(url, params=None, retries=5):
    for i in range(retries):
        try:
            r = session().get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                time.sleep(5 * (i + 1))
                continue
            time.sleep(1.0 * (i + 1))
        except requests.RequestException:
            time.sleep(1.0 * (i + 1))
    raise RuntimeError(f"GET failed after {retries} tries: {url} {params}")

BAT_FIELDS = ["atBats", "hits", "doubles", "triples", "homeRuns", "runs",
              "baseOnBalls", "hitByPitch", "strikeOuts", "sacFlies",
              "plateAppearances", "totalBases", "rbi"]

def extract_boxscore(game_pk, d):
    """Return (hitter_rows, lineup_rows) for one boxscore dict."""
    hitter_rows, lineup_rows = [], []
    for side in ("home", "away"):
        t = d["teams"][side]
        team_id = t["team"]["id"]
        order = t.get("battingOrder") or []
        for slot, batter_id in enumerate(order, start=1):
            lineup_rows.append({"gamePk": game_pk, "team_id": team_id,
                                "side": side, "slot": slot,
                                "batter_id": int(batter_id)})
        for pid in t.get("batters", []):
            p = t["players"].get(f"ID{pid}")
            if p is None:
                continue
            st = (p.get("stats") or {}).get("batting") or {}
            if not st:
                continue
            row = {"gamePk": game_pk, "team_id": team_id, "side": side,
                   "batter_id": int(pid),
                   "batting_order": p.get("battingOrder"),
                   "is_starter": int(pid in order)}
            for f in BAT_FIELDS:
                row[f] = int(st.get(f) or 0)
            hitter_rows.append(row)
    return hitter_rows, lineup_rows

def fetch_boxscores(games):
    import pandas as pd
    done_path = os.path.join(DATA, "hitter_logs.csv")
    done_pks = set()
    if os.path.exists(done_path):
        old = pd.read_csv(done_path, usecols=["gamePk"])
        done_pks = set(old["gamePk"].astype(int))
        print(f"resuming: {len(done_pks)} gamePks already in hitter_logs.csv")
    todo = [g for g in games if int(g) not in done_pks]
    print(f"boxscores to fetch: {len(todo)} of {len(games)} games")
    hitter_rows, lineup_rows = [], []
    n = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(get, f"{BASE}/game/{pk}/boxscore"): pk for pk in todo}
        for fut in as_completed(futs):
            pk = futs[fut]
            try:
                d = fut.result()
            except Exception as e:
                print(f"  FAILED gamePk {pk}: {e}", flush=True)
                continue
            hr, lr = extract_boxscore(pk, d)
            hitter_rows.extend(hr)
            lineup_rows.extend(lr)
            n += 1
            if n % 500 == 0:
                print(f"  boxscores fetched: {n}/{len(todo)}", flush=True)
    import pandas as pd
    new_h = pd.DataFrame(hitter_rows)
    new_l = pd.DataFrame(lineup_rows)
    if os.path.exists(done_path):
        old_h = pd.read_csv(done_path)
        new_h = pd.concat([old_h, new_h], ignore_index=True)
        lp = os.path.join(DATA, "lineups.csv")
        old_l = pd.read_csv(lp) if os.path.exists(lp) else pd.DataFrame()
        new_l = pd.concat([old_l, new_l], ignore_index=True)
    new_h = new_h.sort_values(["gamePk", "team_id", "batter_id"]).reset_index(drop=True)
    new_l = new_l.sort_values(["gamePk", "team_id", "slot"]).reset_index(drop=True)
    new_h.to_csv(done_path, index=False)
    new_l.to_csv(os.path.join(DATA, "lineups.csv"), index=False)
    print(f"hitter_logs.csv: {len(new_h)} batter appearances "
          f"({new_h['gamePk'].nunique()} games)")
    print(f"lineups.csv: {len(new_l)} lineup slots "
          f"({new_l['gamePk'].nunique()} games)")
    return new_h, new_l

def fetch_people(ids):
    import pandas as pd
    path = os.path.join(DATA, "people.csv")
    done = set()
    if os.path.exists(path):
        done = set(pd.read_csv(path, usecols=["person_id"])["person_id"].astype(int))
    todo = sorted(set(int(i) for i in ids) - done)
    print(f"people to fetch: {len(todo)} (have {len(done)})")
    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(get, f"{BASE}/people/{pid}"): pid for pid in todo}
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                d = fut.result()
            except Exception as e:
                print(f"  FAILED people {pid}: {e}", flush=True)
                continue
            p = d["people"][0]
            rows.append({"person_id": pid,
                         "fullName": p.get("fullName"),
                         "batSide": (p.get("batSide") or {}).get("code"),
                         "pitchHand": (p.get("pitchHand") or {}).get("code"),
                         "primaryPosition": (p.get("primaryPosition") or {}).get("abbreviation")})
    if rows:
        new = pd.DataFrame(rows)
        if os.path.exists(path):
            new = pd.concat([pd.read_csv(path), new], ignore_index=True)
        new = new.sort_values("person_id").drop_duplicates("person_id").reset_index(drop=True)
        new.to_csv(path, index=False)
    print(f"people.csv: {len(pd.read_csv(path))} people")
    return pd.read_csv(path)

def fetch_bvp(pairs):
    """pairs: iterable of (batter_id, pitcher_id). One vsPlayer call per pair;
    stores one row per (batter, pitcher, season) from the per-season splits.
    The career-total split is deliberately NOT stored (it ignores the season
    param and would leak future matchups)."""
    import pandas as pd
    path = os.path.join(DATA, "bvp.csv")
    attempted_path = os.path.join(DATA, "bvp_attempted.csv")
    done = set()
    if os.path.exists(path):
        old = pd.read_csv(path, usecols=["batter_id", "pitcher_id"])
        done = set(zip(old["batter_id"].astype(int), old["pitcher_id"].astype(int)))
    if os.path.exists(attempted_path):
        att = pd.read_csv(attempted_path, usecols=["batter_id", "pitcher_id"])
        done |= set(zip(att["batter_id"].astype(int), att["pitcher_id"].astype(int)))
    todo = sorted(set((int(b), int(p)) for b, p in pairs) - done)
    print(f"BvP pairs to fetch: {len(todo)} (have {len(done)})")
    rows = []
    attempted = []
    n = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(get, f"{BASE}/people/{b}/stats",
                          params={"stats": "vsPlayer", "opposingPlayerId": p}): (b, p)
                for b, p in todo}
        for fut in as_completed(futs):
            b, p = futs[fut]
            n += 1
            attempted.append({"batter_id": b, "pitcher_id": p})
            if n % 2000 == 0:
                print(f"  BvP fetched: {n}/{len(todo)}", flush=True)
                # checkpoint attempted pairs so a resume skips no-history pairs too
                att_df = pd.DataFrame(attempted)
                if os.path.exists(attempted_path):
                    att_df = pd.concat([pd.read_csv(attempted_path), att_df], ignore_index=True)
                att_df.drop_duplicates().to_csv(attempted_path, index=False)
                attempted = []
                # checkpoint BvP rows too (the full fetch is ~90k pairs; a crash
                # must not lose an hour of rows)
                if rows:
                    _bvp = pd.DataFrame(rows)
                    if os.path.exists(path):
                        _bvp = pd.concat([pd.read_csv(path), _bvp], ignore_index=True)
                    _bvp.sort_values(["batter_id", "pitcher_id", "season"]).to_csv(path, index=False)
                    rows = []
            try:
                d = fut.result()
            except Exception as e:
                print(f"  FAILED BvP {b} vs {p}: {e}", flush=True)
                continue
            for st in d.get("stats", []):
                if st.get("type", {}).get("displayName") != "vsPlayer":
                    continue  # skip vsPlayerTotal (career total, leaks)
                for sp in st.get("splits", []):
                    s = sp.get("stat") or {}
                    pa = int(s.get("plateAppearances") or 0)
                    if pa == 0 and int(s.get("atBats") or 0) == 0:
                        continue
                    rows.append({
                        "batter_id": b, "pitcher_id": p,
                        "season": int(sp["season"]),
                        "plateAppearances": pa,
                        "atBats": int(s.get("atBats") or 0),
                        "hits": int(s.get("hits") or 0),
                        "doubles": int(s.get("doubles") or 0),
                        "triples": int(s.get("triples") or 0),
                        "homeRuns": int(s.get("homeRuns") or 0),
                        "baseOnBalls": int(s.get("baseOnBalls") or 0),
                        "hitByPitch": int(s.get("hitByPitch") or 0),
                        "sacFlies": int(s.get("sacFlies") or 0),
                        "strikeOuts": int(s.get("strikeOuts") or 0),
                        "totalBases": int(s.get("totalBases") or 0),
                        "runs": int(s.get("runs") or 0),
                        "rbi": int(s.get("rbi") or 0),
                    })
    if rows:
        new = pd.DataFrame(rows)
        if os.path.exists(path):
            new = pd.concat([pd.read_csv(path), new], ignore_index=True)
        new = new.sort_values(["batter_id", "pitcher_id", "season"]).reset_index(drop=True)
        new.to_csv(path, index=False)
    if attempted:
        att_df = pd.DataFrame(attempted)
        if os.path.exists(attempted_path):
            att_df = pd.concat([pd.read_csv(attempted_path), att_df], ignore_index=True)
        att_df.drop_duplicates().to_csv(attempted_path, index=False)
    print(f"bvp.csv: {len(pd.read_csv(path)) if os.path.exists(path) else 0} pair-season rows")

if __name__ == "__main__":
    import pandas as pd
    games = pd.read_csv(os.path.join(DATA, "games.csv"))
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "boxscores"):
        fetch_boxscores(list(games["gamePk"].astype(int)))
    if mode in ("all", "people"):
        hl = pd.read_csv(os.path.join(DATA, "hitter_logs.csv"))
        ids = set(hl["batter_id"].astype(int))
        ids |= set(games["home_pitcher_id"].dropna().astype(int))
        ids |= set(games["away_pitcher_id"].dropna().astype(int))
        fetch_people(ids)
    if mode in ("all", "bvp"):
        lin = pd.read_csv(os.path.join(DATA, "lineups.csv"))
        gmap = games.drop_duplicates("gamePk").set_index("gamePk")  # games.csv has 8 dup gamePks
        pairs = set()
        for _, r in lin.iterrows():
            g = gmap.loc[int(r["gamePk"])]
            opp_pitcher = g["away_pitcher_id"] if r["side"] == "home" else g["home_pitcher_id"]
            if pd.notna(opp_pitcher):
                pairs.add((int(r["batter_id"]), int(opp_pitcher)))
        print(f"distinct lineup-batter vs opposing-SP pairs: {len(pairs)}")
        fetch_bvp(pairs)
