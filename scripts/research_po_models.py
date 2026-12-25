from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.indicators import FEATURE_COLUMNS, compute_indicators

CACHE_DIR = Path("data/po_cache")
G10_CURRENCIES = {"EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD"}


def is_g10_fx(name: str) -> bool:
    clean = name.replace(" OTC", "").strip()
    if "/" not in clean:
        return False
    a, b = clean.split("/", 1)
    return a.strip() in G10_CURRENCIES and b.strip() in G10_CURRENCIES


def add_extended_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = compute_indicators(df)
    close = out["close"].astype(float)
    open_ = out["open"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float)
    eps = 1e-12

    # Additional fast oscillators & ATR-normalized returns
    out["rsi_4"] = 100.0 - (100.0 / (1.0 + (
        close.diff().clip(lower=0.0).ewm(alpha=1/4, min_periods=4, adjust=False).mean() /
        (-close.diff().clip(upper=0.0)).ewm(alpha=1/4, min_periods=4, adjust=False).mean().replace(0.0, np.nan)
    ))).fillna(50.0)
    out["rsi_fast_slow"] = out["rsi_7"] - out["rsi_14"]

    atr_pct = out["atr_pct"].replace(0.0, np.nan).fillna(1e-5)
    for n in (1, 2, 3, 5, 10, 20):
        r = close.pct_change(n).fillna(0.0)
        out[f"ret_{n}_atr"] = (r / (atr_pct * np.sqrt(n))).clip(-6.0, 6.0)

    out["accel_1"] = out["ret_1"] - out["ret_1"].shift(1).fillna(0.0)
    out["accel_2"] = out["ret_2"] - out["ret_2"].shift(2).fillna(0.0)
    out["prev_body_ratio"] = out["body_ratio"].shift(1).fillna(0.0)
    out["prev_wick_imbalance"] = out["wick_imbalance"].shift(1).fillna(0.0)

    # Williams %R (14) & CCI (14)
    lo14 = low.rolling(14, min_periods=5).min()
    hi14 = high.rolling(14, min_periods=5).max()
    out["willr_14"] = (-100.0 * (hi14 - close) / (hi14 - lo14).replace(0.0, np.nan)).fillna(-50.0)

    tp = (high + low + close) / 3.0
    tp_ma = tp.rolling(14, min_periods=5).mean()
    tp_md = (tp - tp_ma).abs().rolling(14, min_periods=5).mean().replace(0.0, np.nan)
    out["cci_14"] = ((tp - tp_ma) / (0.015 * tp_md)).fillna(0.0).clip(-300.0, 300.0)

    # Z-score 10 and 50 + BB compression
    ma10 = close.rolling(10, min_periods=3).mean()
    sd10 = close.rolling(10, min_periods=3).std().replace(0.0, np.nan)
    out["zscore_10"] = ((close - ma10) / sd10).fillna(0.0).clip(-4.0, 4.0)

    ma50 = close.rolling(50, min_periods=15).mean()
    sd50 = close.rolling(50, min_periods=15).std().replace(0.0, np.nan)
    out["zscore_50"] = ((close - ma50) / sd50).fillna(0.0).clip(-4.0, 4.0)

    bbw_ma = out["bb_width"].rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    out["bb_squeeze"] = (out["bb_width"] / bbw_ma).fillna(1.0).clip(0.2, 4.0)

    # Range positions
    hi10 = high.rolling(10, min_periods=3).max()
    lo10 = low.rolling(10, min_periods=3).min()
    out["range_pos_10"] = ((close - lo10) / (hi10 - lo10).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)
    hi60 = high.rolling(60, min_periods=15).max()
    lo60 = low.rolling(60, min_periods=15).min()
    out["range_pos_60"] = ((close - lo60) / (hi60 - lo60).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)

    # Tick-volume z-score
    v_ma = vol.rolling(20, min_periods=5).mean()
    v_sd = vol.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    out["vol_z"] = ((vol - v_ma) / v_sd).fillna(0.0).clip(-3.0, 4.0)

    # Cyclical hour-of-day (UTC)
    hour = (out["time"] % 86400) / 86400.0 * 2.0 * math.pi
    out["sin_tod"] = np.sin(hour)
    out["cos_tod"] = np.cos(hour)

    extra_cols = [
        "rsi_4", "rsi_fast_slow",
        "ret_1_atr", "ret_2_atr", "ret_3_atr", "ret_5_atr", "ret_10_atr", "ret_20_atr",
        "accel_1", "accel_2", "prev_body_ratio", "prev_wick_imbalance",
        "willr_14", "cci_14", "zscore_10", "zscore_50", "bb_squeeze",
        "range_pos_10", "range_pos_60", "vol_z", "sin_tod", "cos_tod",
    ]
    all_cols = FEATURE_COLUMNS + extra_cols
    for c in all_cols:
        out[c] = out[c].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out, all_cols


def eval_probs(probs: np.ndarray, y: np.ndarray, group_names: np.ndarray | None = None) -> list[dict[str, Any]]:
    rows = []
    # Two-sided high confidence thresholds
    for th in (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65):
        call_mask = probs >= th
        put_mask = probs <= (1.0 - th)
        mask = call_mask | put_mask
        n = int(mask.sum())
        if n < 20:
            continue
        preds = (probs[mask] >= 0.5).astype(int)
        wins = int((preds == y[mask]).sum())
        wr = wins / n
        pval = float(binomtest(wins, n, 0.5, alternative="greater").pvalue) if n > 0 else 1.0
        rows.append({"th": th, "trades": n, "wins": wins, "wr": round(wr * 100, 2), "pval": round(pval, 5)})
    return rows


def run_tf_experiment(tf: str, horizon: int, asset_group: str, manifest: list[dict]) -> None:
    entries = [m for m in manifest if m["tf"] == tf]
    if asset_group == "g10_fx":
        entries = [m for m in entries if is_g10_fx(m["name"])]
    elif asset_group == "crypto":
        entries = [m for m in entries if "crypto" in m["category"].lower()]

    if not entries:
        return

    train_dfs, val_dfs, test_dfs = [], [], []
    feat_cols: list[str] = []
    gap = horizon + 12

    for m in entries:
        csv_path = CACHE_DIR / tf / f"{m['symbol']}.csv"
        if not csv_path.exists():
            continue
        raw = pd.read_csv(csv_path)
        if len(raw) < 400:
            continue
        fdf, feat_cols = add_extended_features(raw)
        fdf["asset"] = m["name"]
        future = fdf["close"].shift(-horizon)
        # Exclude exact ties cleanly so binary target is crisp
        fdf["target"] = np.where(future > fdf["close"], 1, np.where(future < fdf["close"], 0, -1))
        valid = fdf.iloc[65:-horizon].copy()
        valid = valid[valid["target"] != -1].reset_index(drop=True)
        n = len(valid)
        if n < 250:
            continue
        i1 = int(n * 0.60)
        i2 = int(n * 0.80)
        if i1 < 100 or (i2 - i1 - gap) < 40 or (n - i2 - gap) < 40:
            continue
        train_dfs.append(valid.iloc[:i1])
        val_dfs.append(valid.iloc[i1 + gap : i2])
        test_dfs.append(valid.iloc[i2 + gap :])

    if not train_dfs or not test_dfs:
        return

    tr = pd.concat(train_dfs, ignore_index=True)
    va = pd.concat(val_dfs, ignore_index=True)
    te = pd.concat(test_dfs, ignore_index=True)

    X_tr, y_tr = tr[feat_cols].values, tr["target"].values
    X_va, y_va = va[feat_cols].values, va["target"].values
    X_te, y_te = te[feat_cols].values, te["target"].values

    print(f"\n=== [{tf} h={horizon} ({horizon * (15 if tf=='15s' else 30 if tf=='30s' else 60 if tf=='1m' else 300)}s)] {asset_group} | pairs={len(test_dfs)} | train={len(tr)} val={len(va)} test={len(te)} ===")

    # 1. Logistic Regression (linear baseline)
    lr = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.05, max_iter=500))])
    lr.fit(X_tr, y_tr)
    p_lr = lr.predict_proba(X_te)[:, 1]
    print("  LogReg:", eval_probs(p_lr, y_te))

    # 2. HistGradientBoostingClassifier (lightgbm-equivalent histogram GBDT)
    hgb = HistGradientBoostingClassifier(
        max_iter=600,
        learning_rate=0.02,
        max_leaf_nodes=15,
        max_depth=4,
        min_samples_leaf=80,
        l2_regularization=4.0,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=42,
    )
    hgb.fit(np.vstack([X_tr, X_va[:len(X_va)//2]]), np.concatenate([y_tr, y_va[:len(y_va)//2]]))
    p_lgb = hgb.predict_proba(X_te)[:, 1]
    print("  HGB:", eval_probs(p_lgb, y_te))

    # 3. ExtraTrees + MLP
    et = ExtraTreesClassifier(n_estimators=300, max_depth=8, min_samples_leaf=50, max_features="sqrt", random_state=42, n_jobs=-1)
    et.fit(X_tr, y_tr)
    p_et = et.predict_proba(X_te)[:, 1]
    print("  ExtraTrees:", eval_probs(p_et, y_te))

    # 4. XGBoost (shallow regularized)
    xgbm = xgb.XGBClassifier(
        n_estimators=600,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=60,
        subsample=0.75,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=5.0,
        eval_metric="logloss",
        early_stopping_rounds=40,
        random_state=42,
        n_jobs=-1,
    )
    xgbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    p_xgb = xgbm.predict_proba(X_te)[:, 1]
    print("  XGB:", eval_probs(p_xgb, y_te))

    # 5. Blend (HGB + XGB + ET + LR)
    p_ens = 0.30 * p_lgb + 0.35 * p_xgb + 0.20 * p_et + 0.15 * p_lr
    print("  BLEND:", eval_probs(p_ens, y_te))

    # 5. Classic Reversal rules OOS (RSI7 + BB + Consec)
    r7 = te["rsi_7"].values
    bb = te["bb_pct"].values
    con = te["consec_dir"].values
    for name, c_m, p_m in [
        ("RSI7<=25&BB<=.1", (r7 <= 25) & (bb <= 0.10), (r7 >= 75) & (bb >= 0.90)),
        ("RSI7<=20&BB<=.05", (r7 <= 20) & (bb <= 0.05), (r7 >= 80) & (bb >= 0.95)),
        ("Consec>=4&RSI30", (con <= -4) & (r7 <= 30), (con >= 4) & (r7 >= 70)),
        ("Rule+Blend>=0.53", ((r7 <= 28) & (bb <= 0.15) & (p_ens >= 0.53)), ((r7 >= 72) & (bb >= 0.85) & (p_ens <= 0.47))),
    ]:
        mask = c_m | p_m
        n = int(mask.sum())
        if n >= 15:
            wins = int(((c_m & (y_te == 1)) | (p_m & (y_te == 0))).sum())
            pval = float(binomtest(wins, n, 0.5, alternative="greater").pvalue)
            print(f"  Rule[{name}]: trades={n}, wins={wins}, wr={wins/n*100:.2f}%, p={pval:.5f}")


def main() -> None:
    manifest = json.loads((CACHE_DIR / "manifest.json").read_text(encoding="utf-8"))
    experiments = [
        ("15s", 1, "g10_fx"),
        ("15s", 2, "g10_fx"),
        ("15s", 4, "g10_fx"),
        ("30s", 1, "g10_fx"),
        ("30s", 2, "g10_fx"),
        ("1m", 1, "g10_fx"),
        ("1m", 2, "g10_fx"),
        ("1m", 3, "g10_fx"),
        ("1m", 5, "g10_fx"),
        ("5m", 1, "g10_fx"),
        ("5m", 3, "g10_fx"),
        ("1m", 2, "crypto"),
        ("1m", 3, "crypto"),
        ("5m", 1, "crypto"),
    ]
    for tf, h, grp in experiments:
        run_tf_experiment(tf, h, grp, manifest)


if __name__ == "__main__":
    main()
