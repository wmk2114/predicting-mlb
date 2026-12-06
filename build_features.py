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

  HITTER FEATURES (added Dec 2026) - leakage rules for the new features:
  7. Team trailing batting, lineup trailing OPS, batter season-to-date and
     trailing-window (last-10-games, last-30-days) aggregates, and all
     platoon / home-away splits are computed in the same chronological
     point-in-time pass: a game's features are snapshotted from state built
     only from earlier games, then state is updated with that game.
     For September games the whole hitter state (team batting state AND
     per-batter state) is FROZEN at the end of Aug 31, 2026 - September
     games never update it, exactly like the existing team/pitcher state.
  8. Lineup COMPOSITION (which 9 batters start) for a game comes from that
     game's own boxscore, but is a pre-game known - like the probable
     pitcher - and is used only to select whose (frozen / prior) trailing
     stats to aggregate. No batting performance from the target game itself
     ever enters its own features.
  9. Batter-vs-pitcher (BvP) history uses ONLY seasons strictly before the
     target game's season (2024-25 only for every 2026 game, Sept included):
     the vsPlayer endpoint's career-total split ignores the season param
     and would leak, so it is never stored or used; only its per-season
     splits are used, filtered to prior seasons. In-season 2026 matchups
     are therefore NOT reflected - a deliberate, conservative choice.
 10. Platoon splits are STARTER-HANDEDNESS PROXIES, not true PA-level
     splits (see notes in fetch_hitters.py): the API exposes no cheap
     true batter-vs-LHP / pitcher-vs-LHB split (sitCodes is ignored,
     statSplits returns nothing, and the PA-level live feed is ~815 KB
     per game). A batter's "vs LHP/RHP" bucket is the games he played
     when the opposing STARTING pitcher threw L/R; a pitcher's
     "vs LHB/RHB" OPS-allowed is aggregated from BvP pair histories
     grouped by batter batSide, prior seasons only. Both are labelled
     as proxies in the feature names/comments below.
 11. OPS PROXY formula (from basic counting stats only; the API's own
     'ops' field is not used, so the formula is reproducible from the
     stored logs): singles = H - 2B - 3B - HR; TB = 1B + 2*2B + 3*3B
     + 4*HR; OBP = (H + BB + HBP) / (AB + BB + HBP + SF);
     SLG = TB / AB; OPS = OBP + SLG. Undefined (AB == 0 or the OBP
     denominator == 0) -> league-average OPS (LG_OPS) after shrinkage.
     Shrinkage: shrunk_OPS = (OPS * PA + LG_OPS * PRIOR_PA) / (PA +
     PRIOR_PA), with PRIOR_PA = 20 for trailing-10-game windows,
     50 for season-to-date, 30 for BvP histories. A batter with no
     prior PA gets LG_OPS and is counted in the lineup_missing share.
 12. Park factors stay 2024-2025 only (unchanged).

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
# League-average OPS proxy (approx. MLB 2024-25, from the fetched hitter logs;
# recomputed in the leakage checks, ~0.71-0.73). Used as the shrinkage prior
# and as the fallback for batters/pitchers with no prior plate appearances.
LG_OPS = 0.720
# Shrinkage prior weights (in PA) for OPS-proxy estimates.
PRIOR_PA_L10, PRIOR_PA_SEASON, PRIOR_PA_BVP = 20, 50, 30

BAT_SUM_FIELDS = ["atBats", "hits", "doubles", "triples", "homeRuns", "runs",
                  "baseOnBalls", "hitByPitch", "strikeOuts", "sacFlies",
                  "plateAppearances", "totalBases"]


def ops_proxy(s):
    """OPS proxy from summed counting stats (see header rule 11).
    Returns None when undefined (no AB or no OBP denominator)."""
    ab = s.get("atBats", 0)
    if ab <= 0:
        return None
    denom = ab + s.get("baseOnBalls", 0) + s.get("hitByPitch", 0) + s.get("sacFlies", 0)
    if denom <= 0:
        return None
    singles = s.get("hits", 0) - s.get("doubles", 0) - s.get("triples", 0) - s.get("homeRuns", 0)
    tb = singles + 2 * s.get("doubles", 0) + 3 * s.get("triples", 0) + 4 * s.get("homeRuns", 0)
    obp = (s.get("hits", 0) + s.get("baseOnBalls", 0) + s.get("hitByPitch", 0)) / denom
    return obp + tb / ab


def shrink_ops(ops, pa, prior_pa):
    """Shrink an OPS estimate toward LG_OPS; no PA -> LG_OPS exactly."""
    if ops is None or pa <= 0:
        return LG_OPS
    return (ops * pa + LG_OPS * prior_pa) / (pa + prior_pa)


def sum_bat(rows):
    """Sum a list of batting-stat dicts over BAT_SUM_FIELDS."""
    out = {f: 0 for f in BAT_SUM_FIELDS}
    for r in rows:
        for f in BAT_SUM_FIELDS:
            out[f] += int(r.get(f) or 0)
    return out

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


def bvp_prior_by_pitcher(bvp, people):
    """Aggregate BvP pair-season rows into, per pitcher and per target-season
    threshold, the batting sums of left-handed (batSide L) and right-handed
    (batSide R) batters faced in seasons strictly before that threshold.
    Switch hitters (S) are tracked separately and excluded from both L/R
    aggregates. Returns {pitcher_id: {threshold: {'L': sums, 'R': sums}}}.
    This is a TRUE PA-level split (each PA is vs a specific batter), but only
    at prior-season granularity - see header rule 9."""
    bat_side = {}
    if people is not None:
        bat_side = dict(zip(people["person_id"].astype(int), people["batSide"]))
    out = {}
    if bvp is None or len(bvp) == 0:
        return out
    for _, r in bvp.iterrows():
        side = bat_side.get(int(r["batter_id"]))
        if side not in ("L", "R"):
            continue
        pid, season = int(r["pitcher_id"]), int(r["season"])
        sums = {f: int(r[f]) for f in
                ["atBats", "hits", "doubles", "triples", "homeRuns",
                 "baseOnBalls", "hitByPitch", "sacFlies", "plateAppearances"]}
        for thr in (2024, 2025, 2026, 2027):
            if season < thr:
                out.setdefault(pid, {}).setdefault(thr, {"L": {f: 0 for f in sums},
                                                         "R": {f: 0 for f in sums}})
                for f, v in sums.items():
                    out[pid][thr][side][f] += v
    return out


def pitcher_features(pdict, pid, cutoff_date, is_home=None, season=None, bvp_prior=None):
    """Trailing-5-start and season-to-date stats for a pitcher, using only
    starts with date <= cutoff_date. Returns dict of features.

    New split features (Dec 2026):
    - sp_era_loc_L5 / sp_whip_loc_L5: trailing-5 starts at the SAME location
      type as today's game (home starts for a home starter, road starts for
      a road starter), from pitcher_starts.csv isHome. Falls back to the
      overall trailing-5 values when the pitcher has no prior start at that
      location type (sp_loc_missing=1).
    - sp_ops_vs_LHB/RHB_prior: OPS allowed to LHB / RHB, aggregated from
      BvP pair histories grouped by batter batSide, seasons strictly before
      the target game's season only (prior-season granularity), shrunk
      toward LG_OPS with a 100-PA prior. sp_bvp_pa_vs_*_prior is the raw
      prior-season PA behind each estimate (0 = no history, value = LG_OPS).
    """
    base_missing = {"sp_era_L5": LG_ERA, "sp_whip_L5": LG_WHIP, "sp_k9_L5": LG_K9,
                    "sp_ip_L5": LG_IP, "sp_era_season": LG_ERA, "sp_whip_season": LG_WHIP,
                    "sp_n_starts": 0, "sp_missing": 1,
                    "sp_era_loc_L5": LG_ERA, "sp_whip_loc_L5": LG_WHIP,
                    "sp_loc_n_starts": 0, "sp_loc_missing": 1,
                    "sp_ops_vs_LHB_prior": LG_OPS, "sp_ops_vs_RHB_prior": LG_OPS,
                    "sp_bvp_pa_vs_LHB_prior": 0, "sp_bvp_pa_vs_RHB_prior": 0}
    if bvp_prior is not None and pid is not None and not (isinstance(pid, float) and math.isnan(pid)):
        thr = (season or 2026) if season is not None else 2026
        agg = (bvp_prior.get(int(pid)) or {}).get(thr)
        if agg:
            for side, key, pakey in (("L", "sp_ops_vs_LHB_prior", "sp_bvp_pa_vs_LHB_prior"),
                                     ("R", "sp_ops_vs_RHB_prior", "sp_bvp_pa_vs_RHB_prior")):
                sums = agg[side]
                pa = sums.get("plateAppearances", 0)
                base_missing[pakey] = pa
                base_missing[key] = shrink_ops(ops_proxy(sums), pa, 100)
    if pid is None or (isinstance(pid, float) and math.isnan(pid)) or int(pid) not in pdict:
        return base_missing
    df = pdict[int(pid)]
    sub = df[df["date"] <= cutoff_date]
    if len(sub) == 0:
        return base_missing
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
    out = {"sp_era_L5": era5, "sp_whip_L5": whip5, "sp_k9_L5": k9_5,
           "sp_ip_L5": ip_gs, "sp_era_season": era_s, "sp_whip_season": whip_s,
           "sp_n_starts": len(sub), "sp_missing": 0}
    out.update({k: base_missing[k] for k in
                ("sp_ops_vs_LHB_prior", "sp_ops_vs_RHB_prior",
                 "sp_bvp_pa_vs_LHB_prior", "sp_bvp_pa_vs_RHB_prior")})
    if is_home is None:
        out.update({"sp_era_loc_L5": era5, "sp_whip_loc_L5": whip5,
                    "sp_loc_n_starts": len(sub), "sp_loc_missing": 0})
    else:
        loc = sub[sub["isHome"] == bool(is_home)].tail(5)
        if len(loc) == 0:
            out.update({"sp_era_loc_L5": era5, "sp_whip_loc_L5": whip5,
                        "sp_loc_n_starts": 0, "sp_loc_missing": 1})
        else:
            ip_loc = loc["outs"].sum() / 3.0
            out.update({"sp_era_loc_L5": 9 * loc["earned_runs"].sum() / ip_loc if ip_loc > 0 else LG_ERA,
                        "sp_whip_loc_L5": (loc["hits"].sum() + loc["walks"].sum()) / ip_loc if ip_loc > 0 else LG_WHIP,
                        "sp_loc_n_starts": len(loc), "sp_loc_missing": 0})
    return out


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

    # --- team batting state (Dec 2026) ---
    # Per-game team batting sums are kept in trailing-10 deques, split by
    # opposing STARTING pitcher's hand (L/R starter proxy, header rule 10)
    # and by location (home/away games). Season batting sums reset each
    # season (unlike the win/loss season() above, which is cumulative across
    # seasons in the original code and is left untouched).
    def _bat_init(self):
        if not hasattr(self, "bat_last10"):
            self.bat_last10 = deque(maxlen=10)
            self.bat_vs_hand = {"L": deque(maxlen=10), "R": deque(maxlen=10)}
            self.bat_loc = {"home": deque(maxlen=10), "away": deque(maxlen=10)}
            self.bat_season = {}  # season -> summed batting stats

    def bat_snapshot(self, season, opp_hand, is_home):
        self._bat_init()
        def _ops(rows, prior_pa):
            s = sum_bat(rows)
            return shrink_ops(ops_proxy(s), s["plateAppearances"], prior_pa)
        def _ops_or_lg(rows, prior_pa):
            return _ops(rows, prior_pa) if rows else LG_OPS
        rows = list(self.bat_last10)
        hand_rows = list(self.bat_vs_hand.get(opp_hand, [])) if opp_hand in ("L", "R") else []
        loc_rows = list(self.bat_loc["home" if is_home else "away"])
        s_all = sum_bat(rows)
        s_sea = self.bat_season.get(season, {f: 0 for f in BAT_SUM_FIELDS})
        return {
            "bat_ops_L10": _ops_or_lg(rows, PRIOR_PA_L10),
            "bat_hr_g_L10": s_all["homeRuns"] / len(rows) if rows else 0.0,
            "bat_bb_g_L10": s_all["baseOnBalls"] / len(rows) if rows else 0.0,
            "bat_k_g_L10": s_all["strikeOuts"] / len(rows) if rows else 0.0,
            "bat_hits_g_L10": s_all["hits"] / len(rows) if rows else 0.0,
            "bat_ops_season": shrink_ops(ops_proxy(s_sea), s_sea["plateAppearances"], PRIOR_PA_SEASON),
            # split matched to TODAY's opposing starter hand / location;
            # falls back to the overall trailing-10 OPS when the split is empty
            "bat_ops_vs_hand_L10": _ops(hand_rows, PRIOR_PA_L10) if hand_rows else _ops_or_lg(rows, PRIOR_PA_L10),
            "bat_vs_hand_n": len(hand_rows),
            "bat_ops_loc_L10": _ops(loc_rows, PRIOR_PA_L10) if loc_rows else _ops_or_lg(rows, PRIOR_PA_L10),
            "bat_loc_n": len(loc_rows),
        }

    def bat_update(self, sums, opp_hand, is_home, season):
        self._bat_init()
        self.bat_last10.append(sums)
        if opp_hand in ("L", "R"):
            self.bat_vs_hand[opp_hand].append(sums)
        self.bat_loc["home" if is_home else "away"].append(sums)
        cur = self.bat_season.setdefault(season, {f: 0 for f in BAT_SUM_FIELDS})
        for f in BAT_SUM_FIELDS:
            cur[f] += int(sums.get(f) or 0)


class PlayerBatState:
    """Rolling per-batter state, updated only with completed games in date
    order. Trailing windows: last 10 batting games (PA > 0 only), last 30
    days, season-to-date (resets each season), plus starter-hand and
    home/away split deques (last 10 games in that bucket)."""
    def __init__(self):
        self.last10 = deque(maxlen=10)          # (date, sums, opp_hand, is_home)
        self.last30d = deque(maxlen=30)         # same tuples, up to 30 games
        self.vs_hand = {"L": deque(maxlen=10), "R": deque(maxlen=10)}
        self.loc = {"home": deque(maxlen=10), "away": deque(maxlen=10)}
        self.season = None
        self.season_sums = {f: 0 for f in BAT_SUM_FIELDS}

    def snapshot(self, target_date, opp_hand, is_home, season=None):
        rows = list(self.last10)
        cutoff30 = (pd.to_datetime(target_date) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        rows30 = [r for r in list(self.last30d) if r[0] > cutoff30]
        hand_rows = [r[1] for r in rows if r[2] == opp_hand] if opp_hand in ("L", "R") else []
        loc_rows = [r[1] for r in rows if r[3] == ("home" if is_home else "away")]
        def _ops(rs, prior_pa):
            s = sum_bat(rs)
            return shrink_ops(ops_proxy(s), s["plateAppearances"], prior_pa)
        base = _ops([r[1] for r in rows], PRIOR_PA_L10)
        return {
            "ops_L10": base,
            "ops_L30d": _ops([r[1] for r in rows30], PRIOR_PA_L10),
            # season-to-date only if the batter has played THIS season;
            # otherwise his stored sums belong to a prior season -> LG_OPS
            "ops_season": shrink_ops(ops_proxy(self.season_sums),
                                     self.season_sums["plateAppearances"], PRIOR_PA_SEASON)
            if self.season == season else LG_OPS,
            "ops_vs_hand_L10": _ops(hand_rows, PRIOR_PA_L10) if hand_rows else base,
            "ops_loc_L10": _ops(loc_rows, PRIOR_PA_L10) if loc_rows else base,
            "pa_L10": sum(r[1]["plateAppearances"] for r in rows),
            "n_games_L10": len(rows),
        }

    def update(self, date, sums, opp_hand, is_home, season):
        if int(sums.get("plateAppearances") or 0) <= 0:
            return  # a 0-PA appearance is not a batting game
        if self.season != season:
            self.season = season
            self.season_sums = {f: 0 for f in BAT_SUM_FIELDS}
        self.last10.append((date, sums, opp_hand, "home" if is_home else "away"))
        self.last30d.append((date, sums, opp_hand, "home" if is_home else "away"))
        if opp_hand in ("L", "R"):
            self.vs_hand[opp_hand].append(sums)
        self.loc["home" if is_home else "away"].append(sums)
        for f in BAT_SUM_FIELDS:
            self.season_sums[f] += int(sums.get(f) or 0)


def park_factors(games):
    """Park run factor from 2024-2025 games only: (runs/game at park) /
    (league runs/game). Values near 1.0 are neutral; >1 favors hitters."""
    g = games[games["season"].isin([2024, 2025])].copy()
    g["total_runs"] = g["home_score"] + g["away_score"]
    lg = g["total_runs"].mean()
    pf = g.groupby("venue_id")["total_runs"].mean() / lg
    return pf.to_dict(), lg


def load_hitter_data(games):
    """Load the fetched hitter files and index them for the chronological pass.

    Returns (bat_by_game, bat_rows_by_game, lineups, pitch_hand, bat_side,
             bvp_by_pair, bvp_prior) where:
      bat_by_game[(gamePk, team_id)]      - summed batting stats for a team-game
      bat_rows_by_game[gamePk]            - [(batter_id, team_id, sums, is_home,
                                              opp_hand, season, date), ...]
      lineups[(gamePk, team_id)]          - [(slot, batter_id), ...] starting 9
      pitch_hand / bat_side               - {person_id: 'L'/'R'/'S'/None}
      bvp_by_pair[(batter, pitcher)]      - [(season, sums), ...] prior seasons
      bvp_prior                           - see bvp_prior_by_pitcher()
    Missing files are tolerated (all hitter features fall back to LG_OPS /
    league averages with missing flags) so the builder still runs, but a
    warning is printed - the full feature set needs fetch_hitters.py output.
    """
    import pandas as pd
    # games.csv contains 8 duplicated gamePk rows (pre-existing, from the
    # schedule fetch); the hitter files hold one copy per gamePk, so look up
    # hitter data against deduplicated games. The build loop itself still
    # iterates every games.csv row, as the original pipeline did.
    games_by_pk = games.drop_duplicates("gamePk").set_index("gamePk")
    bat_by_game, bat_rows_by_game, lineups = {}, {}, {}
    pitch_hand, bat_side = {}, {}
    bvp_by_pair, bvp_prior = {}, {}
    people = None
    ppath = os.path.join(DATA, "people.csv")
    if os.path.exists(ppath):
        people = pd.read_csv(ppath)
        pitch_hand = dict(zip(people["person_id"].astype(int), people["pitchHand"]))
        bat_side = dict(zip(people["person_id"].astype(int), people["batSide"]))
    else:
        print("WARNING: data/people.csv missing - pitcher/batter handedness unknown")
    bpath = os.path.join(DATA, "bvp.csv")
    if os.path.exists(bpath):
        bvp = pd.read_csv(bpath)
        for _, r in bvp.iterrows():
            sums = {f: int(r[f]) for f in
                    ["atBats", "hits", "doubles", "triples", "homeRuns",
                     "baseOnBalls", "hitByPitch", "sacFlies", "plateAppearances"]}
            bvp_by_pair.setdefault((int(r["batter_id"]), int(r["pitcher_id"])), []).append(
                (int(r["season"]), sums))
        bvp_prior = bvp_prior_by_pitcher(bvp, people)
        print(f"BvP: {len(bvp_by_pair)} batter-pitcher pairs, "
              f"{len(bvp)} pair-season rows")
    else:
        print("WARNING: data/bvp.csv missing - BvP / pitcher-vs-hand features "
              "fall back to league average")
    hpath = os.path.join(DATA, "hitter_logs.csv")
    if not os.path.exists(hpath):
        print("WARNING: data/hitter_logs.csv missing - team/lineup batting "
              "features fall back to league average")
        return bat_by_game, bat_rows_by_game, lineups, pitch_hand, bat_side, bvp_by_pair, bvp_prior
    hl = pd.read_csv(hpath)
    for _, r in hl.iterrows():
        pk = int(r["gamePk"])
        if pk not in games_by_pk.index:
            continue
        g = games_by_pk.loc[pk]
        is_home = r["side"] == "home"
        opp_pid = g["away_pitcher_id"] if is_home else g["home_pitcher_id"]
        opp_hand = pitch_hand.get(int(opp_pid)) if pd.notna(opp_pid) else None
        sums = {f: int(r[f]) for f in BAT_SUM_FIELDS}
        tid = int(r["team_id"])
        cur = bat_by_game.setdefault((pk, tid), {f: 0 for f in BAT_SUM_FIELDS})
        for f in BAT_SUM_FIELDS:
            cur[f] += sums[f]
        bat_rows_by_game.setdefault(pk, []).append(
            (int(r["batter_id"]), tid, sums, is_home, opp_hand,
             int(g["season"]), g["officialDate"]))
    lpath = os.path.join(DATA, "lineups.csv")
    if os.path.exists(lpath):
        lin = pd.read_csv(lpath)
        for _, r in lin.iterrows():
            lineups.setdefault((int(r["gamePk"]), int(r["team_id"])), []).append(
                (int(r["slot"]), int(r["batter_id"])))
        for k in lineups:
            lineups[k] = sorted(lineups[k])
    print(f"hitter logs: {len(hl)} batter appearances, "
          f"{len(bat_by_game)} team-games, {len(lineups)} lineups")
    return bat_by_game, bat_rows_by_game, lineups, pitch_hand, bat_side, bvp_by_pair, bvp_prior


def lineup_features(lineup, pstates, date, opp_hand, is_home, season,
                    opp_pitcher_id, bvp_by_pair, bat_side):
    """Aggregate a starting 9's prior batting form.

    Per batter (from his PlayerBatState snapshot, all strictly prior games):
      ops_L10 / ops_L30d / ops_season / ops_vs_hand_L10 (starter-hand proxy)
      / ops_loc_L10, each shrunk toward LG_OPS (header rule 11).
    Lineup features are equal-weight means over the 9 starters, split
    top-of-order (slots 1-3) vs bottom-of-order (slots 7-9) for L10 OPS.
    lineup_missing = share of starters with no prior batting game.
    lineup_lhb_share = share of starters who bat left-handed (batSide L;
    switch hitters count in neither L nor R).
    BvP (prior seasons only, header rule 9): per batter, his OPS vs today's
    starting pitcher over seasons < this season, shrunk toward his own
    trailing-10 OPS with a 30-PA prior; lineup_bvp_ops_prior is the
    equal-weight mean over the 9, lineup_bvp_pa_prior the total prior PA,
    lineup_bvp_missing the share of starters with 0 prior PA vs the pitcher.
    A missing lineup (no boxscore) falls back to LG_OPS with missing = 1.
    """
    if not lineup:
        return {"lineup_ops_L10": LG_OPS, "lineup_ops_L30d": LG_OPS,
                "lineup_ops_season": LG_OPS, "lineup_ops_top3_L10": LG_OPS,
                "lineup_ops_bot3_L10": LG_OPS, "lineup_ops_vs_hand_L10": LG_OPS,
                "lineup_ops_loc_L10": LG_OPS, "lineup_lhb_share": 0.0,
                "lineup_missing": 1.0, "lineup_bvp_ops_prior": LG_OPS,
                "lineup_bvp_pa_prior": 0, "lineup_bvp_missing": 1.0}
    snaps, bvp_ops, bvp_pa_total, bvp_missing_n = [], [], 0, 0
    for slot, bid in lineup:
        st = pstates.get(bid)
        snap = st.snapshot(date, opp_hand, is_home, season) if st is not None else \
            {"ops_L10": LG_OPS, "ops_L30d": LG_OPS, "ops_season": LG_OPS,
             "ops_vs_hand_L10": LG_OPS, "ops_loc_L10": LG_OPS, "pa_L10": 0,
             "n_games_L10": 0}
        snaps.append((slot, snap))
        if snap["n_games_L10"] == 0:
            bvp_ops.append(snap["ops_L10"])  # no form at all -> league avg
            bvp_missing_n += 1
            continue
        pa_prior, sums_prior = 0, None
        if opp_pitcher_id is not None and not (isinstance(opp_pitcher_id, float) and math.isnan(opp_pitcher_id)):
            for seas, sums in bvp_by_pair.get((bid, int(opp_pitcher_id)), []):
                if seas < season:
                    pa_prior += sums["plateAppearances"]
                    sums_prior = sums if sums_prior is None else {
                        f: sums_prior[f] + sums[f] for f in sums}
        if pa_prior > 0:
            raw = ops_proxy(sums_prior)
            bvp_ops.append((raw * pa_prior + snap["ops_L10"] * PRIOR_PA_BVP) /
                           (pa_prior + PRIOR_PA_BVP) if raw is not None else snap["ops_L10"])
            bvp_pa_total += pa_prior
        else:
            bvp_ops.append(snap["ops_L10"])
            bvp_missing_n += 1
    def _mean(key, slots=None):
        vals = [s[key] for slot, s in snaps if slots is None or slot in slots]
        return sum(vals) / len(vals) if vals else LG_OPS
    return {
        "lineup_ops_L10": _mean("ops_L10"),
        "lineup_ops_L30d": _mean("ops_L30d"),
        "lineup_ops_season": _mean("ops_season"),
        "lineup_ops_top3_L10": _mean("ops_L10", {1, 2, 3}),
        "lineup_ops_bot3_L10": _mean("ops_L10", {7, 8, 9}),
        "lineup_ops_vs_hand_L10": _mean("ops_vs_hand_L10"),
        "lineup_ops_loc_L10": _mean("ops_loc_L10"),
        "lineup_lhb_share": sum(1 for _, bid in lineup if bat_side.get(bid) == "L") / len(lineup),
        "lineup_missing": sum(1 for _, s in snaps if s["n_games_L10"] == 0) / len(snaps),
        "lineup_bvp_ops_prior": sum(bvp_ops) / len(bvp_ops) if bvp_ops else LG_OPS,
        "lineup_bvp_pa_prior": bvp_pa_total,
        "lineup_bvp_missing": bvp_missing_n / len(snaps),
    }


def build():
    games = pd.read_csv(os.path.join(DATA, "games.csv"), parse_dates=["gameDate"])
    games = games.sort_values(["officialDate", "gameDate", "gamePk"]).reset_index(drop=True)
    starts = pd.read_csv(os.path.join(DATA, "pitcher_starts.csv"))
    pdict = pitcher_start_lists(starts)
    weather = load_weather()
    (bat_by_game, bat_rows_by_game, lineups, pitch_hand, bat_side,
     bvp_by_pair, bvp_prior) = load_hitter_data(games)

    # starter earned runs per (gamePk, team) for the bullpen proxy
    starter_er = {}
    for _, r in starts.iterrows():
        starter_er[(int(r["gamePk"]), int(r["team_id"]))] = int(r["earned_runs"])

    pf, lg_runs = park_factors(games)
    print(f"league runs/game 2024-25: {lg_runs:.2f}; park factors for {len(pf)} venues")

    from fetch_weather import VENUES as VENUE_INFO
    tz_of = {vid: info[3] for vid, info in VENUE_INFO.items()}

    states = {}  # team_id -> TeamState
    player_states = {}  # batter_id -> PlayerBatState
    frozen = None  # snapshot of states at end of Aug 31, 2026
    frozen_players = None  # snapshot of player_states at end of Aug 31, 2026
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
            frozen_players = copy.deepcopy(player_states)
        use_states = frozen if is_sept else states
        use_pstates = frozen_players if is_sept else player_states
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
        season = int(g["season"])
        # opposing starter handedness (starter-hand proxy, header rule 10)
        h_opp_hand = pitch_hand.get(int(g["away_pitcher_id"])) \
            if pd.notna(g["away_pitcher_id"]) else None
        a_opp_hand = pitch_hand.get(int(g["home_pitcher_id"])) \
            if pd.notna(g["home_pitcher_id"]) else None
        h_bat = hs.bat_snapshot(season, h_opp_hand, True)
        a_bat = as_.bat_snapshot(season, a_opp_hand, False)
        h_line = lineup_features(lineups.get((int(g["gamePk"]), int(g["home_team_id"])), []),
                                 use_pstates, date, h_opp_hand, True, season,
                                 g["away_pitcher_id"], bvp_by_pair, bat_side)
        a_line = lineup_features(lineups.get((int(g["gamePk"]), int(g["away_team_id"])), []),
                                 use_pstates, date, a_opp_hand, False, season,
                                 g["home_pitcher_id"], bvp_by_pair, bat_side)

        if is_sept:
            hpf = pitcher_features(pdict, g["home_pitcher_id"], FREEZE_DATE,
                                   is_home=True, season=season, bvp_prior=bvp_prior)
            apf = pitcher_features(pdict, g["away_pitcher_id"], FREEZE_DATE,
                                   is_home=False, season=season, bvp_prior=bvp_prior)
        else:
            # strictly before this game: use the day before the game date
            prev_day = (pd.to_datetime(date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            hpf = pitcher_features(pdict, g["home_pitcher_id"], prev_day,
                                   is_home=True, season=season, bvp_prior=bvp_prior)
            apf = pitcher_features(pdict, g["away_pitcher_id"], prev_day,
                                   is_home=False, season=season, bvp_prior=bvp_prior)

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
        for prefix, bat, line in (("home", h_bat, h_line), ("away", a_bat, a_line)):
            for k, v in bat.items():
                row[f"{prefix}_{k}"] = v
            for k, v in line.items():
                row[f"{prefix}_{k}"] = v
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
            # update batting state (team + per-batter) with this game's lines
            for (tid, state, opp_hand, is_home) in (
                    (int(g["home_team_id"]), hs, h_opp_hand, True),
                    (int(g["away_team_id"]), as_, a_opp_hand, False)):
                sums = bat_by_game.get((int(g["gamePk"]), tid))
                if sums is not None:
                    state.bat_update(sums, opp_hand, is_home, season)
            for (bid, tid, sums, is_home, opp_hand, seas, gdate) in \
                    bat_rows_by_game.get(int(g["gamePk"]), []):
                player_states.setdefault(bid, PlayerBatState()).update(
                    gdate, sums, opp_hand, is_home, seas)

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
    # hitter-feature coverage summary
    for nm, df in (("train", train), ("sept", sept)):
        print(f"Hitter coverage ({nm}): lineup_missing mean "
              f"{df['home_lineup_missing'].mean():.3f} home / {df['away_lineup_missing'].mean():.3f} away; "
              f"lineup BvP PA mean {df['home_lineup_bvp_pa_prior'].mean():.1f} home / "
              f"{df['away_lineup_bvp_pa_prior'].mean():.1f} away; "
              f"BvP missing share {df['home_lineup_bvp_missing'].mean():.3f} / "
              f"{df['away_lineup_bvp_missing'].mean():.3f}; "
              f"team bat vs-hand games {df['home_bat_vs_hand_n'].mean():.1f} / "
              f"{df['away_bat_vs_hand_n'].mean():.1f}")
    print("New NaNs (train):", int(train.isna().sum().sum()),
          "| (sept):", int(sept.isna().sum().sum()))

if __name__ == "__main__":
    build()
