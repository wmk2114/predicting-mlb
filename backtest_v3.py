#!/usr/bin/env python3
"""Strategy-testing harness (v3) for the MLB prediction backtest.

Hypothetical only. No model retraining, no feature changes, no real bets,
no real money. Works only from the existing v2 September predictions
(data/sept_predictions.csv, verified identical to predictions_v2.csv) and
Kalshi first-pitch prices (data/kalshi_prices.csv).

Rules common to every strategy:
  - Each day starts with a fresh $30 pool. Unspent money does NOT roll over.
  - Only the side (home/away YES) whose edge = model_prob - market_price is
    positive after any threshold is bet. A YES contract costs the market
    price P and pays $1 if the team wins, $0 otherwise. Contracts may be
    fractional (same simplification as v2).

Strategies:
  1. Edge-threshold grid (thresholds 0, 1, 2, 3, 5, 7, 10 points) with the
     v2 proportional-to-edge allocation.
  2. Kelly sizing: f* = (p - q) / (1 - q) of the $30 daily pool, at full /
     half / quarter Kelly, per-bet cap $7.50, NO redistribution of capped
     excess (leftover stays unspent). The $30 pool is also a hard daily cap
     on total stakes (candidates processed largest-edge first); without it
     full Kelly would stake >$30 on some days.
  3. Kalshi fees (taker schedule effective July 7, 2026):
     fee = round_UP(0.07 * C * P * (1 - P)) to the next cent, C = contracts,
     P = price in dollars, MLB multiplier 1, no settlement/membership fee.
     Fee is charged on entry regardless of outcome:
     pnl = (win ? contracts * (1 - P) : -stake) - fee.
     The $30 pool covers stakes; fees are deducted from P&L and reported
     separately. A maker-fee sensitivity (0.0175 rate) is also run as a
     lower bound.
  4. Calibration variant: Platt scaling (logistic regression on the logit
     of the model probability), fitted ONLY out-of-sample via day-blocked
     5-fold cross-fitting within September (fit on 4/5 of days, apply to
     the held-out 1/5). Never fit on September and evaluated on the same
     September data.

Statistics per strategy: total P&L (gross and net of fees), ROI on staked,
bets, staked, days with bets, winning days, bet win rate vs mean market
price of bets, max drawdown (on cumulative daily P&L), per-bet P&L SD,
standard error of the total (SD * sqrt(n_bets)), z-score vs zero.

Outputs:
  data/strategy_comparison_py.csv  - one row per strategy tested
  data/bets_v3.csv, data/daily_pnl_v3.csv - per-bet / per-day for the
      RECOMMENDED strategy (configurable via --recommend)
  strategy_results_py.md           - summary (written by hand from output)

Usage:
  python backtest_v3.py [--recommend "prop_t03_taker"] [--out-dir data]
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
POOL = 30.0
KELLY_CAP = 7.50

THRESHOLDS = [0.00, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10]
KELLY_FRACTIONS = [1.0, 0.5, 0.25]
KELLY_THRESHOLDS = [0.00, 0.02, 0.03, 0.05]


# ---------------------------------------------------------------- data ----
def load_data():
    pred = pd.read_csv(os.path.join(DATA, "sept_predictions.csv"))
    kal = pd.read_csv(os.path.join(DATA, "kalshi_prices.csv"))
    df = pred.merge(kal, on=["gamePk", "officialDate", "home_abbr", "away_abbr"],
                    how="left", suffixes=("", "_k"))
    df["edge_home"] = df["model_prob_home"] - df["home_price"]
    df["edge_away"] = df["model_prob_away"] - df["away_price"]
    return df


def verify_v2(df):
    """Check sept_predictions.csv matches predictions_v2.csv exactly."""
    v2 = pd.read_csv(os.path.join(ROOT, "predictions_v2.csv"))
    m = df.merge(v2, on="gamePk", suffixes=("", "_v2"))
    dh = (m["model_prob_home"] - m["model_prob_home_v2"]).abs().max()
    da = (m["model_prob_away"] - m["model_prob_away_v2"]).abs().max()
    assert len(m) == len(df) == len(v2) == 360, "game count mismatch"
    assert dh == 0.0 and da == 0.0, f"prob mismatch: home {dh}, away {da}"
    return True


# -------------------------------------------------------------- fees ------
def taker_fee(contracts, price, rate=0.07):
    """Kalshi taker fee: round_UP(rate * C * P * (1-P)) to the next cent."""
    raw = rate * contracts * price * (1.0 - price)
    # ceil to cent; subtract a tiny epsilon so exact-cent values stay put
    return math.ceil(raw * 100.0 - 1e-9) / 100.0


# -------------------------------------------------------- calibration -----
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def crossfit_platt(df):
    """Day-blocked 5-fold cross-fitted Platt scaling.

    Each side (home/away) of each game is one observation with outcome
    'side won'. Days are assigned to folds round-robin by sorted date, so
    every fold's training set spans the whole month. Returns a copy of df
    with model_prob_home_cf / model_prob_away_cf columns.
    """
    days = sorted(df["officialDate"].unique())
    fold_of_day = {d: i % 5 for i, d in enumerate(days)}

    # side-level frame: prob, won
    sides = []
    for _, g in df.iterrows():
        sides.append({"gamePk": g["gamePk"], "side": "home",
                      "prob": g["model_prob_home"], "won": int(g["home_winner"]),
                      "date": g["officialDate"]})
        sides.append({"gamePk": g["gamePk"], "side": "away",
                      "prob": g["model_prob_away"], "won": int(not g["home_winner"]),
                      "date": g["officialDate"]})
    s = pd.DataFrame(sides)
    s["fold"] = s["date"].map(fold_of_day)
    s["logit"] = logit(s["prob"].to_numpy())
    s["prob_cf"] = np.nan

    coefs = {}
    for fold in range(5):
        tr = s[s["fold"] != fold]
        te = s[s["fold"] == fold]
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(tr[["logit"]], tr["won"])
        s.loc[te.index, "prob_cf"] = lr.predict_proba(te[["logit"]])[:, 1]
        coefs[fold] = (float(lr.intercept_[0]), float(lr.coef_[0][0]))
    assert s["prob_cf"].notna().all()

    piv = s.pivot(index="gamePk", columns="side", values="prob_cf")
    out = df.copy()
    out["model_prob_home_cf"] = out["gamePk"].map(piv["home"])
    out["model_prob_away_cf"] = out["gamePk"].map(piv["away"])
    return out, coefs


# ------------------------------------------------------------ backtest -----
def run_strategy(df, threshold=0.0, sizing="prop", kelly_frac=1.0,
                 fee_mode="none", prob_cols=("model_prob_home", "model_prob_away")):
    """Run one strategy over all days. Returns (bets_df, daily_df).

    sizing: 'prop' (proportional to edge) or 'kelly'.
    fee_mode: 'none' | 'taker' | 'maker' (maker = 0.0175 rate, lower bound).
    """
    ph, pa = prob_cols
    fee_rate = {"none": 0.0, "taker": 0.07, "maker": 0.0175}[fee_mode]
    bets, daily_rows = [], []
    for date, day in df.groupby("officialDate"):
        cands = []
        for _, g in day.iterrows():
            if pd.notna(g["home_price"]):
                edge = g[ph] - g["home_price"]
                if edge > threshold:
                    cands.append({"gamePk": g["gamePk"], "team": g["home_abbr"],
                                  "side": "home", "price": g["home_price"],
                                  "edge": edge, "model_prob": g[ph],
                                  "won": bool(g["home_winner"])})
            if pd.notna(g["away_price"]):
                edge = g[pa] - g["away_price"]
                if edge > threshold:
                    cands.append({"gamePk": g["gamePk"], "team": g["away_abbr"],
                                  "side": "away", "price": g["away_price"],
                                  "edge": edge, "model_prob": g[pa],
                                  "won": bool(not g["home_winner"])})
        total_edge = sum(c["edge"] for c in cands)
        # Kelly sizing is per-bet against the $30 pool, but the pool itself
        # is a hard cap: process candidates largest-edge first and never let
        # the day's total stakes exceed $30 (unconstrained full Kelly would
        # otherwise stake >$30/day - see notes in strategy_results_py.md).
        if sizing == "kelly":
            cands = sorted(cands, key=lambda c: -c["edge"])
        day_staked = day_pnl_gross = day_pnl_net = day_fees = 0.0
        for c in cands:
            if sizing == "prop":
                stake = POOL * c["edge"] / total_edge if total_edge > 0 else 0.0
            elif sizing == "kelly":
                f_star = (c["model_prob"] - c["price"]) / (1.0 - c["price"])
                stake = min(kelly_frac * POOL * f_star, KELLY_CAP,
                            POOL - day_staked)
            else:
                raise ValueError(sizing)
            contracts = stake / c["price"]
            fee = taker_fee(contracts, c["price"], fee_rate) if fee_rate > 0 else 0.0
            pnl_gross = contracts * (1 - c["price"]) if c["won"] else -stake
            pnl_net = pnl_gross - fee
            day_staked += stake
            day_pnl_gross += pnl_gross
            day_pnl_net += pnl_net
            day_fees += fee
            bets.append({"officialDate": date, "gamePk": c["gamePk"], "team": c["team"],
                         "side": c["side"], "model_prob": round(c["model_prob"], 4),
                         "market_price": round(c["price"], 4), "edge": round(c["edge"], 4),
                         "stake": round(stake, 2), "contracts": round(contracts, 2),
                         "won": int(c["won"]), "fee": round(fee, 2),
                         "pnl_gross": round(pnl_gross, 2), "pnl": round(pnl_net, 2)})
        daily_rows.append({"date": date, "games": len(day), "bets": len(cands),
                           "staked": round(day_staked, 2),
                           "pnl_gross": round(day_pnl_gross, 2),
                           "fees": round(day_fees, 2),
                           "pnl": round(day_pnl_net, 2),
                           "unspent": round(POOL - day_staked, 2)})
    return pd.DataFrame(bets), pd.DataFrame(daily_rows)


def max_drawdown(cum_pnl):
    """Peak-to-trough decline of a cumulative P&L series (positive number)."""
    peak = -np.inf
    mdd = 0.0
    for v in cum_pnl:
        peak = max(peak, v)
        mdd = max(mdd, peak - v)
    return mdd


def summarize(name, bets, daily):
    """Full metric set for one strategy."""
    n = len(bets)
    total_net = bets["pnl"].sum() if n else 0.0
    total_gross = bets["pnl_gross"].sum() if n else 0.0
    fees = bets["fee"].sum() if n else 0.0
    staked = bets["stake"].sum() if n else 0.0
    days_with = int((daily["bets"] > 0).sum())
    win_days = int(((daily["bets"] > 0) & (daily["pnl"] > 0)).sum())
    cum = daily["pnl"].cumsum().to_numpy()
    sd = float(bets["pnl"].std(ddof=1)) if n > 1 else 0.0
    se = sd * math.sqrt(n) if n else 0.0
    return {
        "strategy": name,
        "pnl_net": round(total_net, 2),
        "pnl_gross": round(total_gross, 2),
        "fees": round(fees, 2),
        "roi_net_pct": round(100 * total_net / staked, 2) if staked else 0.0,
        "roi_gross_pct": round(100 * total_gross / staked, 2) if staked else 0.0,
        "bets": n,
        "staked": round(staked, 2),
        "days_with_bets": days_with,
        "winning_days": win_days,
        "win_rate": round(float(bets["won"].mean()), 4) if n else 0.0,
        "mean_market_price": round(float(bets["market_price"].mean()), 4) if n else 0.0,
        "max_drawdown": round(max_drawdown(cum), 2),
        "per_bet_sd": round(sd, 4),
        "se_total": round(se, 2),
        "z_score": round(total_net / se, 2) if se else 0.0,
        "best_day": round(float(daily["pnl"].max()), 2),
        "worst_day": round(float(daily["pnl"].min()), 2),
        "unspent": round(float(daily["unspent"].sum()), 2),
    }


# ---------------------------------------------------------------- main -----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recommend", default="calib_prop_t03_taker",
                    help="strategy name whose bets/daily files are saved as bets_v3/daily_pnl_v3")
    ap.add_argument("--out-dir", default=DATA)
    args = ap.parse_args()

    df = load_data()
    verify_v2(df)
    print("Verified: data/sept_predictions.csv == predictions_v2.csv "
          f"(360 games, {df['officialDate'].nunique()} days, "
          f"{int(df['home_price'].notna().sum())} games with Kalshi prices)")

    df_cf, coefs = crossfit_platt(df)
    print("Platt cross-fit coefs (intercept, slope) per fold:",
          {k: (round(a, 3), round(b, 3)) for k, (a, b) in coefs.items()})

    results, store = [], {}

    def add(name, **kw):
        bets, daily = run_strategy(df_cf if kw.pop("calibrated", False) else df, **kw)
        results.append(summarize(name, bets, daily))
        store[name] = (bets, daily)

    # 0. Baseline reproduction (v2: prop, threshold 0, no fees)
    add("baseline_v2_prop_t00_nofee", threshold=0.0, sizing="prop", fee_mode="none")
    # 1. Threshold grid, proportional, no fee and taker fee
    for t in THRESHOLDS:
        tag = f"{int(t * 100):02d}"
        add(f"prop_t{tag}_nofee", threshold=t, sizing="prop", fee_mode="none")
        add(f"prop_t{tag}_taker", threshold=t, sizing="prop", fee_mode="taker")
    # maker-fee sensitivity on the baseline and a mid threshold
    add("prop_t00_maker", threshold=0.0, sizing="prop", fee_mode="maker")
    add("prop_t03_maker", threshold=0.03, sizing="prop", fee_mode="maker")
    # 2. Kelly sizing x thresholds, no fee and taker fee
    for kf in KELLY_FRACTIONS:
        klabel = {1.0: "full", 0.5: "half", 0.25: "quarter"}[kf]
        for t in KELLY_THRESHOLDS:
            tag = f"{int(t * 100):02d}"
            add(f"kelly_{klabel}_t{tag}_nofee", threshold=t, sizing="kelly",
                kelly_frac=kf, fee_mode="none")
            add(f"kelly_{klabel}_t{tag}_taker", threshold=t, sizing="kelly",
                kelly_frac=kf, fee_mode="taker")
    # 4. Calibration variant (cross-fitted Platt) under the best-looking
    #    threshold/sizing rules, no fee and taker fee
    for t, sizing, kf, label in [(0.0, "prop", 1.0, "prop_t00"),
                                 (0.03, "prop", 1.0, "prop_t03"),
                                 (0.05, "prop", 1.0, "prop_t05"),
                                 (0.03, "kelly", 0.5, "kelly_half_t03")]:
        add(f"calib_{label}_nofee", threshold=t, sizing=sizing, kelly_frac=kf,
            fee_mode="none", calibrated=True,
            prob_cols=("model_prob_home_cf", "model_prob_away_cf"))
        add(f"calib_{label}_taker", threshold=t, sizing=sizing, kelly_frac=kf,
            fee_mode="taker", calibrated=True,
            prob_cols=("model_prob_home_cf", "model_prob_away_cf"))

    comp = pd.DataFrame(results)
    comp.to_csv(os.path.join(args.out_dir, "strategy_comparison_py.csv"), index=False)
    print(f"\nWrote {len(comp)} strategy rows to strategy_comparison_py.csv")

    # Recommended strategy files
    if args.recommend not in store:
        raise SystemExit(f"unknown --recommend {args.recommend}; "
                         f"choices: {sorted(store)}")
    bets, daily = store[args.recommend]
    bets.to_csv(os.path.join(args.out_dir, "bets_v3.csv"), index=False)
    daily.to_csv(os.path.join(args.out_dir, "daily_pnl_v3.csv"), index=False)
    print(f"Recommended strategy '{args.recommend}': "
          f"{len(bets)} bets, P&L ${bets['pnl'].sum():+.2f}")
    print("\n" + comp.sort_values("pnl_net", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
