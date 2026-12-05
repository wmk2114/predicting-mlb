#!/usr/bin/env python3
"""Build point-in-time features for MLB games with strict leakage discipline.

LEAKAGE RULES (per the project brief, enforced here):
  1. No September 2026 game data anywhere in training or in September features.
     For September games, ALL trailing/state features are FROZEN at the state
     after the last game of August 31, 2026. September games never update state.
  2. No full-season 2026 aggregates as features. Every "season-to-date"
     feature is computed only from games strictly before the target game
     (training games) or on/before Aug 31, 2026 (September games).
  3. Training-game features are point-in-time: computed from data strictly
     before each training game (chronological pass; state updates only after
     the game's features are snapshotted).
  4. Park factor uses 2024-2025 data only (no 2026 data at all).
  5. Dropped features: rest days / days since last start. For a September
     game these would require September dates; frozen values would be stale
     and misleading, so they are excluded entirely rather than fudged.
  6. Weather at first pitch and day/night are properties of the game itself
     (known at first pitch), not of other games, so they are used as-is.

Outputs:
  data/features_train.csv - games with officialDate <= 2026-08-31, with target
  data/features_sept.csv  - games 2026-09-01..27, frozen Aug-31 features, with target
"""
import os, math
from collections import deque
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")

FREEZE_DATE = "2026-08-31"   # last date whose games may inform September features
SEPT_START = "2026-09-01"
SEPT_END = "2026-09-27"

# League-average starter fallbacks (used only when a pitcher has no prior starts).
LG_ERA, LG_WHIP, LG_K9, LG_IP = 4.30, 1.30, 8.5, 5.3

# MLB team IDs by league/division (Stats API ids).
AL_IDS = {108, 110, 111, 114, 116, 117, 118, 133, 136, 139, 140, 141, 142, 145, 147}
DIVISION_OF = {}
for _div, _ids in {
    "ALE": {110, 111, 147, 139, 141}, "ALC": {145, 114, 116, 118, 142},
    "ALW": {133, 117, 108, 136, 140}, "NLE": {144, 146, 121, 143, 120},
    "NLC": {112, 113, 158, 134, 138}, "NLW": {109, 115, 119, 135, 137},
}.items():
    for _i in _ids:
        DIVISION_OF[_i] = _div



def load_weather():
    """venue_id -> DataFrame indexed by UTC hour with weather columns."""
    wdir = os.path.join(DATA, "weather")
    out = {}
    for f in os.listdir(wdir):
        if f.endswith(".csv"):
            vid = int(f[:-4])
            df = pd.read_csv(os.path.join(wdir, f), parse_dates=["time_utc"])
            df = df.set_index("time_utc").sort_index()
            out[vid] = df
    return out


def pitcher_start_lists(starts):
    """pitcher_id -> DataFrame of starts sorted by date (with cumulative sums)."""
    from collections import defaultdict
    d = defaultdict(list)
    for _, r in starts.iterrows():
        d[int(r["pitcher_id"])].append(r)
    out = {}
    for pid, rows in d.items():
        df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        df["cum_outs"] = df["outs"].cumsum()
        df["cum_er"] = df["earned_runs"].cumsum()
        df["cum_h"] = df["hits"].cumsum()
        df["cum_bb"] = df["walks"].cumsum()
        df["cum_so"] = df["strikeouts"].cumsum()
        df["cum_bf"] = df["batters_faced"].cumsum()
        out[pid] = df
    return out


def pitcher_features(pdict, pid, cutoff_date):
    """Trailing-5-start and season-to-date stats for a pitcher, using only
    starts with date <= cutoff_date. Returns dict of features."""
    if pid is None or (isinstance(pid, float) and math.isnan(pid)) or int(pid) not in pdict:
        return {"sp_era_L5": LG_ERA, "sp_whip_L5": LG_WHIP, "sp_k9_L5": LG_K9,
                "sp_ip_L5": LG_IP, "sp_era_season": LG_ERA, "sp_whip_season": LG_WHIP,
                "sp_n_starts": 0, "sp_missing": 1}
    df = pdict[int(pid)]
    sub = df[df["date"] <= cutoff_date]
    if len(sub) == 0:
        return {"sp_era_L5": LG_ERA, "sp_whip_L5": LG_WHIP, "sp_k9_L5": LG_K9,
                "sp_ip_L5": LG_IP, "sp_era_season": LG_ERA, "sp_whip_season": LG_WHIP,
                "sp_n_starts": 0, "sp_missing": 1}
    last5 = sub.tail(5)
    outs5 = last5["outs"].sum()
    ip5 = outs5 / 3.0
    era5 = 9 * last5["earned_runs"].sum() / ip5 if ip5 > 0 else LG_ERA
    whip5 = (last5["hits"].sum() + last5["walks"].sum()) / ip5 if ip5 > 0 else LG_WHIP
    k9_5 = 9 * last5["strikeouts"].sum() / ip5 if ip5 > 0 else LG_K9
    ip_gs = ip5 / len(last5)
    tot_outs = sub["outs"].sum()
    tot_ip = tot_outs / 3.0
    era_s = 9 * sub["earned_runs"].sum() / tot_ip if tot_ip > 0 else LG_ERA
    whip_s = (sub["hits"].sum() + sub["walks"].sum()) / tot_ip if tot_ip > 0 else LG_WHIP
    return {"sp_era_L5": era5, "sp_whip_L5": whip5, "sp_k9_L5": k9_5,
            "sp_ip_L5": ip_gs, "sp_era_season": era_s, "sp_whip_season": whip_s,
            "sp_n_starts": len(sub), "sp_missing": 0}


class TeamState:
    """Rolling per-team state, updated only with completed games in date order."""
    def __init__(self):
        self.last10 = deque(maxlen=10)   # (won, rs, ra, starter_er_against, is_home)
        self.w = self.l = self.rs = self.ra = 0
        self.home_w = self.home_l = self.away_w = self.away_l = 0
        self.streak = 0

    def snapshot(self):
        n = len(self.last10)
        if n == 0:
            return {"win_pct_L10": 0.5, "rundiff_L10": 0.0, "rs_g_L10": 4.5,
                    "ra_g_L10": 4.5, "bullpen_ra_g_L10": 4.0, "games_played": 0}
        won = sum(x[0] for x in self.last10)
        rs = sum(x[1] for x in self.last10)
        ra = sum(x[2] for x in self.last10)
        starter_er = sum(x[3] for x in self.last10)
        return {"win_pct_L10": won / n, "rundiff_L10": (rs - ra) / n,
                "rs_g_L10": rs / n, "ra_g_L10": ra / n,
                "bullpen_ra_g_L10": max(ra - starter_er, 0) / n,
                "games_played": self.w + self.l}

    def season(self):
        gp = self.w + self.l
        hgp = self.home_w + self.home_l
        agp = self.away_w + self.away_l
        return {
            "win_pct_season": self.w / gp if gp else 0.5,
            "rundiff_g_season": (self.rs - self.ra) / gp if gp else 0.0,
            "home_win_pct": self.home_w / hgp if hgp else 0.5,
            "away_win_pct": self.away_w / agp if agp else 0.5,
        }

    def update(self, won, rs, ra, starter_er_against, is_home):
        self.last10.append((won, rs, ra, starter_er_against, is_home))
        if won:
            self.w += 1
            self.streak = self.streak + 1 if self.streak > 0 else 1
        else:
            self.l += 1
            self.streak = self.streak - 1 if self.streak < 0 else -1
        self.rs += rs
        self.ra += ra
        if is_home:
            self.home_w += won
            self.home_l += (not won)
        else:
            self.away_w += won
            self.away_l += (not won)


def park_factors(games):
    """Park run factor from 2024-2025 games only: (runs/game at park) /
    (league runs/game). Values near 1.0 are neutral; >1 favors hitters."""
    g = games[games["season"].isin([2024, 2025])].copy()
    g["total_runs"] = g["home_score"] + g["away_score"]
    lg = g["total_runs"].mean()
    pf = g.groupby("venue_id")["total_runs"].mean() / lg
    return pf.to_dict(), lg


def build():
    games = pd.read_csv(os.path.join(DATA, "games.csv"), parse_dates=["gameDate"])
    games = games.sort_values(["officialDate", "gameDate", "gamePk"]).reset_index(drop=True)
    starts = pd.read_csv(os.path.join(DATA, "pitcher_starts.csv"))
    pdict = pitcher_start_lists(starts)
    weather = load_weather()

    # starter earned runs per (gamePk, team) for the bullpen proxy
    starter_er = {}
    for _, r in starts.iterrows():
        starter_er[(int(r["gamePk"]), int(r["team_id"]))] = int(r["earned_runs"])

    pf, lg_runs = park_factors(games)
    print(f"league runs/game 2024-25: {lg_runs:.2f}; park factors for {len(pf)} venues")

    from fetch_weather import VENUES as VENUE_INFO
    tz_of = {vid: info[3] for vid, info in VENUE_INFO.items()}

    states = {}  # team_id -> TeamState
    frozen = None  # snapshot of states at end of Aug 31, 2026
    train_rows, sept_rows = [], []

    for _, g in games.iterrows():
        date = g["officialDate"]
        if date > SEPT_END:
            continue
        is_sept = date >= SEPT_START
        if is_sept and frozen is None:
            # first September game: freeze a deep copy of current state
            import copy
            frozen = copy.deepcopy(states)
        use_states = frozen if is_sept else states
        # NOTE: for training games the pitcher cutoff must be strictly BEFORE the
        # game. Pitcher starts are dated by day; a pitcher cannot start twice in
        # a day, so starts with date <= game date and < game date coincide,
        # except for a doubleheader where the same pitcher could theoretically
        # appear in game 1 and start game 2 (essentially never). We use the day
        # before the game date for training to be strictly point-in-time, and
        # <= Aug 31 for September.

        hs = use_states.setdefault(int(g["home_team_id"]), TeamState())
        as_ = use_states.setdefault(int(g["away_team_id"]), TeamState())
        h_snap, a_snap = hs.snapshot(), as_.snapshot()
        h_sea, a_sea = hs.season(), as_.season()

        if is_sept:
            hpf = pitcher_features(pdict, g["home_pitcher_id"], FREEZE_DATE)
            apf = pitcher_features(pdict, g["away_pitcher_id"], FREEZE_DATE)
        else:
            # strictly before this game: use the day before the game date
            prev_day = (pd.to_datetime(date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            hpf = pitcher_features(pdict, g["home_pitcher_id"], prev_day)
            apf = pitcher_features(pdict, g["away_pitcher_id"], prev_day)

        # weather at first pitch hour (UTC, tz-naive to match the weather files)
        wdf = weather.get(int(g["venue_id"]))
        hour = g["gameDate"].tz_convert("UTC").tz_localize(None).floor("h")
        temp_c = precip = wind_kph = wind_sin = wind_cos = np.nan
        if wdf is not None and hour in wdf.index:
            w = wdf.loc[hour]
            temp_c, precip, wind_kph = w["temp_c"], w["precip_mm"], w["wind_kph"]
            rad = np.radians(w["wind_dir_deg"])
            wind_sin, wind_cos = np.sin(rad), np.cos(rad)

        from zoneinfo import ZoneInfo
        local_hour = g["gameDate"].tz_convert(ZoneInfo(tz_of[int(g["venue_id"])]))
        row = {
            "gamePk": int(g["gamePk"]), "officialDate": date, "season": int(g["season"]),
            "venue_id": int(g["venue_id"]),
            "home_abbr": g["home_abbr"], "away_abbr": g["away_abbr"],
            "home_team_id": int(g["home_team_id"]), "away_team_id": int(g["away_team_id"]),
            "home_winner": int(g["home_winner"]),
            "park_factor": pf.get(int(g["venue_id"]), 1.0),
            "temp_c": temp_c, "precip_mm": precip, "wind_kph": wind_kph,
            "wind_sin": wind_sin, "wind_cos": wind_cos,
            "is_night": int(local_hour.hour >= 17),
            "dow": local_hour.dayofweek,
            "interleague": int((int(g["home_team_id"]) in AL_IDS) != (int(g["away_team_id"]) in AL_IDS)),
            "division_game": int(DIVISION_OF.get(int(g["home_team_id"])) == DIVISION_OF.get(int(g["away_team_id"]))),
            "home_streak": hs.streak, "away_streak": as_.streak,
            "home_games_played": h_snap["games_played"],
            "away_games_played": a_snap["games_played"],
        }
        for prefix, snap, sea in (("home", h_snap, h_sea), ("away", a_snap, a_sea)):
            row[f"{prefix}_win_pct_L10"] = snap["win_pct_L10"]
            row[f"{prefix}_rundiff_L10"] = snap["rundiff_L10"]
            row[f"{prefix}_rs_g_L10"] = snap["rs_g_L10"]
            row[f"{prefix}_ra_g_L10"] = snap["ra_g_L10"]
            row[f"{prefix}_bullpen_ra_g_L10"] = snap["bullpen_ra_g_L10"]
            row[f"{prefix}_win_pct_season"] = sea["win_pct_season"]
            row[f"{prefix}_rundiff_g_season"] = sea["rundiff_g_season"]
        row["home_home_win_pct"] = h_sea["home_win_pct"]
        row["away_away_win_pct"] = a_sea["away_win_pct"]
        for prefix, pf_ in (("home", hpf), ("away", apf)):
            for k, v in pf_.items():
                row[f"{prefix}_{k}"] = v
        (train_rows if not is_sept else sept_rows).append(row)

        if not is_sept:
            # update state with this game's result (after snapshotting features)
            hs.update(int(g["home_winner"]), int(g["home_score"]), int(g["away_score"]),
                      starter_er.get((int(g["gamePk"]), int(g["home_team_id"])), 0), True)
            as_.update(int(not g["home_winner"]), int(g["away_score"]), int(g["home_score"]),
                       starter_er.get((int(g["gamePk"]), int(g["away_team_id"])), 0), False)

    train = pd.DataFrame(train_rows)
    sept = pd.DataFrame(sept_rows)
    train.to_csv(os.path.join(DATA, "features_train.csv"), index=False)
    sept.to_csv(os.path.join(DATA, "features_sept.csv"), index=False)
    print(f"features_train.csv: {len(train)} games ({train.officialDate.min()}..{train.officialDate.max()})")
    print(f"features_sept.csv: {len(sept)} games ({sept.officialDate.min()}..{sept.officialDate.max()})")
    print("September home win rate (actual):", round(sept["home_winner"].mean(), 3))
    print("Training home win rate:", round(train["home_winner"].mean(), 3))
    print("Missing weather rows (train):", int(train["temp_c"].isna().sum()),
          "| (sept):", int(sept["temp_c"].isna().sum()))
    print("Missing starters (train):", int(train["home_sp_missing"].sum() + train["away_sp_missing"].sum()),
          "| (sept):", int(sept["home_sp_missing"].sum() + sept["away_sp_missing"].sum()))

if __name__ == "__main__":
    build()
