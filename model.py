#!/usr/bin/env python3
"""Train the home-win probability model and predict September 2026.

Model: XGBoost classifier (gradient boosting) on point-in-time features.
Training data: 2024 + 2025 seasons and 2026-04-01..2026-08-31, all with
features computed strictly from data before each game (see build_features.py).
September 2026 is a pure out-of-sample holdout with features frozen Aug 31.

Validation: fit on games <= 2026-07-31, validate on August 2026 (early
stopping picks the tree count); then refit on all pre-September data with that
tree count and predict September.

Outputs:
  model/xgb_model.json, model/validation_metrics.json, model/sept_metrics.json
  data/sept_predictions.csv, model/feature_importance.csv
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
import xgboost as xgb

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
MODEL = os.path.join(ROOT, "model")
os.makedirs(MODEL, exist_ok=True)

DROP = ["gamePk", "officialDate", "season", "venue_id", "home_abbr", "away_abbr",
        "home_team_id", "away_team_id", "home_winner"]


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log_loss": round(float(log_loss(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4),
            "accuracy": round(float(accuracy_score(y, p > 0.5)), 4),
            "n": int(len(y)), "home_win_rate": round(float(np.mean(y)), 4)}


def calibration(y, p, bins=10):
    out = []
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1]) if i > 0 else (p >= edges[i]) & (p <= edges[i + 1])
        if m.sum() == 0:
            continue
        out.append({"bin": f"{edges[i]:.2f}-{edges[i+1]:.2f}", "n": int(m.sum()),
                    "mean_pred": round(float(p[m].mean()), 3),
                    "actual_rate": round(float(y[m].mean()), 3)})
    return out


if __name__ == "__main__":
    train = pd.read_csv(os.path.join(DATA, "features_train.csv"))
    sept = pd.read_csv(os.path.join(DATA, "features_sept.csv"))
    feats = [c for c in train.columns if c not in DROP]
    print(f"{len(feats)} features; train={len(train)}, sept={len(sept)}")

    val_mask = train["officialDate"] >= "2026-08-01"
    tr, va = train[~val_mask], train[val_mask]
    print(f"validation split: fit on {len(tr)} games (<= Jul 2026), validate on {len(va)} Aug 2026 games")

    clf = xgb.XGBClassifier(n_estimators=2000, max_depth=3, learning_rate=0.04,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=15,
                            reg_lambda=2.0, eval_metric="logloss",
                            tree_method="hist", n_jobs=-1, early_stopping_rounds=50)
    clf.fit(tr[feats], tr["home_winner"], eval_set=[(va[feats], va["home_winner"])], verbose=False)
    best_iter = clf.best_iteration
    print(f"early stopping best iteration: {best_iter}")
    va_pred = clf.predict_proba(va[feats])[:, 1]
    val_metrics = metrics(va["home_winner"].values, va_pred)
    val_metrics["best_iteration"] = int(best_iter)
    val_metrics["calibration"] = calibration(va["home_winner"].values, va_pred)
    print("August 2026 validation:", json.dumps(val_metrics, indent=1))

    # Baselines on the validation slice
    base_rate = tr["home_winner"].mean()
    print("Validation baselines: always-home accuracy:",
          round(float(va["home_winner"].mean()), 4),
          "| constant base-rate log loss:",
          round(float(log_loss(va["home_winner"], np.full(len(va), base_rate))), 4))

    # Final fit on all pre-September data
    final = xgb.XGBClassifier(n_estimators=max(int(best_iter) + 1, 50), max_depth=3,
                              learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                              min_child_weight=15, reg_lambda=2.0, eval_metric="logloss",
                              tree_method="hist", n_jobs=-1)
    final.fit(train[feats], train["home_winner"])
    final.save_model(os.path.join(MODEL, "xgb_model.json"))

    sept_pred = final.predict_proba(sept[feats])[:, 1]
    sept_metrics = metrics(sept["home_winner"].values, sept_pred)
    sept_metrics["calibration"] = calibration(sept["home_winner"].values, sept_pred)
    sept_metrics["features"] = feats
    print("September 2026 holdout:", json.dumps(sept_metrics, indent=1))
    print("September baselines: always-home accuracy:",
          round(float(sept["home_winner"].mean()), 4),
          "| constant train base-rate log loss:",
          round(float(log_loss(sept["home_winner"],
                               np.full(len(sept), train["home_winner"].mean()))), 4),
          "| constant train base-rate brier:",
          round(float(brier_score_loss(sept["home_winner"],
                                       np.full(len(sept), train["home_winner"].mean()))), 4))

    imp = pd.DataFrame({"feature": feats, "gain": final.feature_importances_}
                       ).sort_values("gain", ascending=False)
    imp.to_csv(os.path.join(MODEL, "feature_importance.csv"), index=False)
    print("Top 10 features by gain:\n", imp.head(10).to_string(index=False))

    with open(os.path.join(MODEL, "validation_metrics.json"), "w") as f:
        json.dump(val_metrics, f, indent=2)
    with open(os.path.join(MODEL, "sept_metrics.json"), "w") as f:
        json.dump(sept_metrics, f, indent=2)

    out = sept[["gamePk", "officialDate", "home_abbr", "away_abbr", "home_winner"]].copy()
    out["model_prob_home"] = np.round(sept_pred, 4)
    out["model_prob_away"] = np.round(1 - sept_pred, 4)
    out.to_csv(os.path.join(DATA, "sept_predictions.csv"), index=False)
    print(f"sept_predictions.csv: {len(out)} games; mean model home prob "
          f"{out['model_prob_home'].mean():.3f}")
