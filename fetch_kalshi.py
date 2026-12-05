#!/usr/bin/env python3
"""Fetch Kalshi market prices for September 2026 MLB games, as close to first
pitch as possible.

Source: Kalshi public Trade API (no auth needed for public market data),
  https://api.elections.kalshi.com/trade-api/v2
Series: KXMLBGAME ("Professional Baseball Game"). Each event has two markets,
one per team ("<Team> wins").

Price definition (documented, reproducible): for each market, pull 1-minute
candlesticks from the historical endpoint (all September 2026 markets settled
before Kalshi's historical cutoff of 2026-10-06T00:00:00Z) over the window
[first_pitch - 3h, first_pitch] and take the LAST candle with
end_period_ts <= first_pitch_ts. Price = that candle's trade-price close if a
trade occurred, else its previous price, else the midpoint of the yes bid/ask
close. First pitch is proxied by the MLB schedule's gameDate (scheduled start,
UTC); the actual first pitch can differ by a few minutes for delays.

Market-implied probability = price (dollars per $1 payout).

API notes (learned by probing, Dec 2026):
  - The live /markets endpoint only serves recent events; settled events older
    than the live window return an empty list and must be fetched from
    /historical/markets instead. This script tries historical first for
    September events, falling back to live.
  - Candlesticks for settled markets live under /historical/markets/{ticker}/
    candlesticks when the market settled before the /historical/cutoff
    market_settled_ts (2026-10-06T00:00:00Z here); otherwise the live
    /series/KXMLBGAME/markets/{ticker}/candlesticks route applies.

Responses are cached under data/kalshi_markets/ and data/kalshi_candles/ so
re-runs resume instead of re-fetching. Candle fetches run in a thread pool.

Output: data/kalshi_prices.csv, one row per September regular-season game that
could be matched to a Kalshi event, with a coverage report printed at the end.
"""
import json, os, re, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import requests
import pandas as pd

BASE = "https://api.elections.kalshi.com/trade-api/v2"
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
ET = ZoneInfo("America/New_York")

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


# Kalshi event-title team strings -> MLB abbreviations
TITLE_TEAM_TO_ABBR = {
    "Chicago C": "CHC", "Chicago WS": "CWS", "New York Y": "NYY", "New York M": "NYM",
    "Los Angeles D": "LAD", "Los Angeles A": "LAA", "Athletics": "ATH",
    "Arizona": "AZ", "Atlanta": "ATL", "Baltimore": "BAL", "Boston": "BOS",
    "Cincinnati": "CIN", "Cleveland": "CLE", "Colorado": "COL", "Detroit": "DET",
    "Houston": "HOU", "Kansas City": "KC", "Miami": "MIA", "Milwaukee": "MIL",
    "Minnesota": "MIN", "Philadelphia": "PHI", "Pittsburgh": "PIT",
    "San Diego": "SD", "San Francisco": "SF", "Seattle": "SEA",
    "St. Louis": "STL", "Tampa Bay": "TB", "Texas": "TEX", "Toronto": "TOR",
    "Washington": "WSH", "Sacramento": "ATH", "A's": "ATH",
}


def parse_event_title(title):
    """'Detroit vs Minnesota', 'Game 2: Chicago C vs San Diego',
    'Baltimore vs New York Y (Game 1)', 'Chicago C vs Boston: Game 1'
    -> (away_abbr, home_abbr). Title lists away vs home."""
    t = (title or "").strip()
    t = re.sub(r"^Game \d+:\s*", "", t)          # leading 'Game N: '
    t = re.sub(r"\s*\(Game \d+\)\s*$", "", t)    # trailing ' (Game N)'
    t = re.sub(r":\s*Game \d+\s*$", "", t)       # trailing ': Game N'
    m = re.match(r"(.+) vs (.+)$", t)
    if not m:
        return None, None
    return TITLE_TEAM_TO_ABBR.get(m.group(1).strip()), TITLE_TEAM_TO_ABBR.get(m.group(2).strip())


def fetch_september_events():
    """Paginate settled KXMLBGAME events, newest first, until before Sep 2026."""
    events, cursor, scanned = [], None, 0
    while True:
        params = {"series_ticker": "KXMLBGAME", "status": "settled", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        d = get(f"{BASE}/events", params=params)
        evs = d.get("events", [])
        scanned += len(evs)
        for e in evs:
            t = e.get("event_ticker", "")
            m = re.search(r"-26(SEP|OCT|AUG)(\d{2})", t)
            if not m:
                continue
            mon, day = m.group(1), int(m.group(2))
            if mon == "SEP" and 1 <= day <= 27:
                events.append(e)
        if evs:
            oldest = evs[-1].get("event_ticker", "")
            if re.search(r"-26(AUG|JUL|JUN|MAY|APR|MAR|FEB|JAN)", oldest):
                break
        cursor = d.get("cursor")
        if not cursor or scanned > 5000:
            break
        time.sleep(0.1)
    print(f"scanned {scanned} settled events; September 1-27 events: {len(events)}", flush=True)
    return events


def get_markets(event_ticker):
    """Markets for an event (cached). Historical endpoint first: the live
    /markets endpoint only serves recent events and returns empty for old
    settled ones."""
    cache_dir = os.path.join(DATA, "kalshi_markets")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, event_ticker + ".json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    d = get(f"{BASE}/historical/markets", params={"event_ticker": event_ticker})
    mkts = d.get("markets", [])
    if not mkts:
        d = get(f"{BASE}/markets", params={"event_ticker": event_ticker})
        mkts = d.get("markets", [])
    with open(cache_path, "w") as f:
        json.dump(mkts, f)
    return mkts


def fetch_candles(market_ticker, first_pitch_ts, settled_ts, cutoff_ts):
    """1-minute candles for a market over [first_pitch-3h, first_pitch].
    Cached per market; returns the raw response dict."""
    cache_dir = os.path.join(DATA, "kalshi_candles")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, market_ticker + ".json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    start_ts = first_pitch_ts - 3 * 3600
    if settled_ts < cutoff_ts:  # settled before Kalshi's historical cutoff
        url = f"{BASE}/historical/markets/{market_ticker}/candlesticks"
    else:
        url = f"{BASE}/series/KXMLBGAME/markets/{market_ticker}/candlesticks"
    d = get(url, params={"start_ts": start_ts, "end_ts": first_pitch_ts, "period_interval": 1})
    with open(cache_path, "w") as f:
        json.dump(d, f)
    return d


def price_from_candles(d):
    """Last candle's price: trade close, else previous trade, else bid/ask mid."""
    candles = d.get("candlesticks", [])
    if not candles:
        return None, None, "no_candles"
    last = candles[-1]
    end_ts = last["end_period_ts"]
    price = last.get("price", {}) or {}
    p = price.get("close") or price.get("previous")
    source = "trade_close" if price.get("close") is not None else "trade_previous"
    if p is None:
        bid = (last.get("yes_bid") or {}).get("close")
        ask = (last.get("yes_ask") or {}).get("close")
        if bid is not None and ask is not None:
            p = (float(bid) + float(ask)) / 2
            source = "bid_ask_mid"
    if p is None:
        return None, end_ts, "no_price"
    return float(p), end_ts, source


if __name__ == "__main__":
    games = pd.read_csv(os.path.join(DATA, "games.csv"), parse_dates=["gameDate"])
    sept = games[(games.officialDate >= "2026-09-01") & (games.officialDate <= "2026-09-27")].copy()
    print(f"September regular-season games in MLB data: {len(sept)}")
    sept["gameDate_et"] = sept["gameDate"].dt.tz_convert(ET)
    sept["et_date"] = sept["gameDate_et"].dt.strftime("%Y-%m-%d")

    events = fetch_september_events()
    from collections import defaultdict
    by_key = defaultdict(list)
    for e in events:
        t = e["event_ticker"]
        m = re.search(r"-26SEP(\d{2})(\d{4})", t)
        if not m:
            continue
        day, hhmm = int(m.group(1)), m.group(2)
        away, home = parse_event_title(e.get("title"))
        if not away or not home:
            print("  !! could not parse title:", e.get("title"), t, flush=True)
            continue
        by_key[(f"2026-09-{day:02d}", away, home)].append((hhmm, e))

    cutoff = get(f"{BASE}/historical/cutoff")
    settled_cutoff = int(datetime.fromisoformat(
        cutoff["market_settled_ts"].replace("Z", "+00:00")).timestamp())
    print("Kalshi historical cutoff (market_settled_ts):", cutoff["market_settled_ts"])

    # Match games to events and build the candle-fetch job list.
    jobs, rows, unmatched = [], [], []
    for _, g in sept.iterrows():
        key = (g["et_date"], g["away_abbr"], g["home_abbr"])
        cands = by_key.get(key, [])
        if not cands:
            unmatched.append(int(g["gamePk"]))
            continue
        sched_hhmm = g["gameDate_et"].strftime("%H%M")
        cands.sort(key=lambda c: abs(int(c[0]) - int(sched_hhmm)))
        hhmm, ev = cands[0]
        mkts = get_markets(ev["event_ticker"])
        by_team = {mk["ticker"].rsplit("-", 1)[-1]: mk for mk in mkts}
        first_pitch_ts = int(g["gameDate"].timestamp())
        row = {"gamePk": int(g["gamePk"]), "officialDate": g["officialDate"],
               "away_abbr": g["away_abbr"], "home_abbr": g["home_abbr"],
               "event_ticker": ev["event_ticker"],
               "home_market": by_team.get(g["home_abbr"], {}).get("ticker"),
               "away_market": by_team.get(g["away_abbr"], {}).get("ticker"),
               "home_result": by_team.get(g["home_abbr"], {}).get("result"),
               "away_result": by_team.get(g["away_abbr"], {}).get("result"),
               "_first_pitch_ts": first_pitch_ts}
        for side, abbr in (("home", g["home_abbr"]), ("away", g["away_abbr"])):
            mk = by_team.get(abbr)
            if mk:
                settled_ts = int(datetime.fromisoformat(
                    mk["close_time"].replace("Z", "+00:00")).timestamp())
                jobs.append((mk["ticker"], first_pitch_ts, settled_ts, row, side))
        rows.append(row)
    print(f"matched {len(rows)} games to Kalshi events; {len(unmatched)} unmatched; "
          f"{len(jobs)} candle fetches queued", flush=True)

    # Fetch candles in parallel (cached responses are skipped).
    def run_job(job):
        ticker, fp_ts, settled_ts, row, side = job
        d = fetch_candles(ticker, fp_ts, settled_ts, settled_cutoff)
        price, end_ts, source = price_from_candles(d)
        return (id(row), side, price, end_ts, source)

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(run_job, jobs))
    print(f"candle fetches done: {len(results)}", flush=True)

    by_row_side = {(r[0], r[1]): (r[2], r[3], r[4]) for r in results}
    missing_price = 0
    for row in rows:
        for side in ("home", "away"):
            price, end_ts, source = by_row_side.get((id(row), side), (None, None, "no_market"))
            row[f"{side}_price"] = price
            row[f"{side}_price_source"] = source
            row[f"{side}_price_ts"] = end_ts
            if price is None:
                missing_price += 1
        pts = row.get("home_price_ts") if row.get("home_price_ts") is not None else row.get("away_price_ts")
        if pts is not None:
            row["minutes_before_first_pitch"] = (row["_first_pitch_ts"] - pts) / 60.0
        del row["_first_pitch_ts"]

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA, "kalshi_prices.csv"), index=False)
    print(f"\nkalshi_prices.csv: {len(out)} games matched of {len(sept)} September games")
    print(f"unmatched games (no Kalshi event): {len(unmatched)} -> {unmatched[:10]}")
    print(f"markets with no usable price: {missing_price}")
    if len(out):
        print("price source counts:\n", out["home_price_source"].value_counts().to_string())
        if "minutes_before_first_pitch" in out.columns:
            print("minutes before first pitch (home price):\n",
                  out["minutes_before_first_pitch"].describe().to_string())
        else:
            print("no usable first-pitch prices were found")
