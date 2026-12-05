#!/usr/bin/env python3
"""Hypothetical $30/day betting backtest vs Kalshi first-pitch prices.

Rules (documented in REPORT.md):
  - Each day in September 2026 starts with a fresh $30 pool. Unspent money
    does NOT roll over to the next day.
  - For each game, edge_home = model_prob_home - home YES price;
    edge_away = model_prob_away - away YES price. Only positive edges are bet.
  - The day's $30 is split across that day's positive-edge bets in proportion
    to edge size: stake_i = 30 * edge_i / sum(edges).
  - A YES contract costs the market price (dollars) and pays $1 if the team
    wins, $0 otherwise. Buying stake/price contracts: profit if the team wins
    is stake * (1 - price) / price; if it loses, the stake is lost.
  - No fees, no slippage, no limits, no hedging. Purely hypothetical.

Outputs: data/bets.csv (per game), data/daily_pnl.csv (per day).
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")

if __name__ == "__main__":
    pred = pd.read_csv(os.path.join(DATA, "sept_predictions.csv"))
    kal = pd.read_csv(os.path.join(DATA, "kalshi_prices.csv"))
    df = pred.merge(kal, on=["gamePk", "officialDate", "home_abbr", "away_abbr"],
                    how="left", suffixes=("", "_k"))
    print(f"September games: {len(df)}; with Kalshi prices: "
          f"{int(df['home_price'].notna().sum())}")

    df["edge_home"] = df["model_prob_home"] - df["home_price"]
    df["edge_away"] = df["model_prob_away"] - df["away_price"]

    bets, daily_rows = [], []
    for date, day in df.groupby("officialDate"):
        cands = []
        for _, g in day.iterrows():
            if pd.notna(g["home_price"]) and g["edge_home"] > 0:
                cands.append({"gamePk": g["gamePk"], "team": g["home_abbr"], "side": "home",
                              "price": g["home_price"], "edge": g["edge_home"],
                              "model_prob": g["model_prob_home"],
                              "won": bool(g["home_winner"])})
            if pd.notna(g["away_price"]) and g["edge_away"] > 0:
                cands.append({"gamePk": g["gamePk"], "team": g["away_abbr"], "side": "away",
                              "price": g["away_price"], "edge": g["edge_away"],
                              "model_prob": g["model_prob_away"],
                              "won": bool(not g["home_winner"])})
        total_edge = sum(c["edge"] for c in cands)
        day_staked = day_pnl = 0.0
        for c in cands:
            stake = 30.0 * c["edge"] / total_edge
            contracts = stake / c["price"]
            pnl = contracts * (1 - c["price"]) if c["won"] else -stake
            day_staked += stake
            day_pnl += pnl
            bets.append({"officialDate": date, "gamePk": c["gamePk"], "team": c["team"],
                         "side": c["side"], "model_prob": round(c["model_prob"], 4),
                         "market_price": round(c["price"], 4), "edge": round(c["edge"], 4),
                         "stake": round(stake, 2), "contracts": round(contracts, 2),
                         "won": int(c["won"]), "pnl": round(pnl, 2)})
        daily_rows.append({"date": date, "games": len(day), "bets": len(cands),
                           "staked": round(day_staked, 2), "pnl": round(day_pnl, 2),
                           "unspent": round(30.0 - day_staked, 2)})

    bets_df = pd.DataFrame(bets)
    daily = pd.DataFrame(daily_rows)
    bets_df.to_csv(os.path.join(DATA, "bets.csv"), index=False)
    daily.to_csv(os.path.join(DATA, "daily_pnl.csv"), index=False)

    total_staked = bets_df["stake"].sum()
    total_pnl = bets_df["pnl"].sum()
    print(f"\nBets placed: {len(bets_df)} across {daily['bets'].gt(0).sum()} days")
    print(f"Total staked: ${total_staked:.2f} | Total P&L: ${total_pnl:+.2f}")
    print(f"ROI on staked: {100 * total_pnl / total_staked:+.1f}% "
          f"| ROI on $810 pool (27 x $30): {100 * total_pnl / 810:+.1f}%")
    print(f"Bet win rate: {bets_df['won'].mean():.3f} "
          f"(mean market price of bets: {bets_df['market_price'].mean():.3f})")
    print(f"Best day: {daily.loc[daily['pnl'].idxmax(), 'date']} "
          f"${daily['pnl'].max():+.2f} | Worst day: {daily.loc[daily['pnl'].idxmin(), 'date']} "
          f"${daily['pnl'].min():+.2f}")
    print("\nDaily P&L:\n", daily.to_string(index=False))
    print("\nBiggest wins:\n",
          bets_df.nlargest(5, "pnl")[["officialDate", "team", "market_price", "stake", "pnl"]].to_string(index=False))
    print("\nBiggest losses:\n",
          bets_df.nsmallest(5, "pnl")[["officialDate", "team", "market_price", "stake", "pnl"]].to_string(index=False))
