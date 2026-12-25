from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.indicators import compute_indicators

warnings.filterwarnings("ignore", category=FutureWarning)

CACHE_DIR = Path("data/po_cache")

SIGNED_COLS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10",
    "ret_1_atr", "ret_2_atr", "ret_3_atr", "ret_5_atr", "ret_10_atr",
    "ema9_dist", "ema21_dist", "ema50_dist",
    "ema9_21_diff", "ema21_50_diff", "ema9_slope", "ema21_slope",
    "rsi_4_c", "rsi_7_c", "rsi_14_c", "rsi_fast_slow", "rsi_delta",
    "macd_norm", "macd_hist_norm", "macd_hist_delta",
    "bb_pct_c", "stoch_k_c", "stoch_d_c", "willr_14_c", "cci_14",
    "zscore_10", "zscore_20", "zscore_50",
    "rp10_c", "rp30_c", "rp60_c",
    "body_ratio", "prev_body_ratio", "wick_imbalance", "prev_wick_imbalance",
    "consec_dir", "accel_1", "accel_2",
    # Signed regime interactions
    "z20_x_er20", "z20_x_ac1", "z20_x_vr4", "ret1_x_volz", "ret3_x_spike",
    "r7_x_er20", "bb_x_ac1", "consec_x_volz",
]

CONTEXT_COLS = [
    "bb_width", "bb_squeeze", "atr_pct", "atr_ratio",
    "vol_ratio", "vol_z", "spike_ratio", "er20", "ac1_30", "vr4", "body_abs_atr",
]

SYM_FEATURES = SIGNED_COLS + CONTEXT_COLS


def build_sym_features(df: pd.DataFrame) -> pd.DataFrame:
    out = compute_indicators(df)
    close = out["close"].astype(float)
    open_ = out["open"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float)

    atr_pct = out["atr_pct"].replace(0.0, np.nan).fillna(1e-5)
    for n in (1, 2, 3, 5, 10):
        out[f"ret_{n}_atr"] = (close.pct_change(n).fillna(0.0) / (atr_pct * np.sqrt(n))).clip(-6.0, 6.0)

    r_delta = close.diff()
    rsi4 = 100.0 - (100.0 / (1.0 + (
        r_delta.clip(lower=0.0).ewm(alpha=1/4, min_periods=4, adjust=False).mean() /
        (-r_delta.clip(upper=0.0)).ewm(alpha=1/4, min_periods=4, adjust=False).mean().replace(0.0, np.nan)
    ))).fillna(50.0)

    out["rsi_4_c"] = rsi4 - 50.0
    out["rsi_7_c"] = out["rsi_7"] - 50.0
    out["rsi_14_c"] = out["rsi_14"] - 50.0
    out["rsi_fast_slow"] = out["rsi_7"] - out["rsi_14"]

    out["bb_pct_c"] = out["bb_pct"] - 0.5
    out["stoch_k_c"] = out["stoch_k"] - 50.0
    out["stoch_d_c"] = out["stoch_d"] - 50.0

    lo14 = low.rolling(14, min_periods=5).min()
    hi14 = high.rolling(14, min_periods=5).max()
    willr = (-100.0 * (hi14 - close) / (hi14 - lo14).replace(0.0, np.nan)).fillna(-50.0)
    out["willr_14_c"] = willr + 50.0

    tp = (high + low + close) / 3.0
    tp_ma = tp.rolling(14, min_periods=5).mean()
    tp_md = (tp - tp_ma).abs().rolling(14, min_periods=5).mean().replace(0.0, np.nan)
    out["cci_14"] = ((tp - tp_ma) / (0.015 * tp_md)).fillna(0.0).clip(-300.0, 300.0)

    ma10 = close.rolling(10, min_periods=3).mean()
    sd10 = close.rolling(10, min_periods=3).std().replace(0.0, np.nan)
    out["zscore_10"] = ((close - ma10) / sd10).fillna(0.0).clip(-4.0, 4.0)
    ma50 = close.rolling(50, min_periods=15).mean()
    sd50 = close.rolling(50, min_periods=15).std().replace(0.0, np.nan)
    out["zscore_50"] = ((close - ma50) / sd50).fillna(0.0).clip(-4.0, 4.0)

    hi10 = high.rolling(10, min_periods=3).max()
    lo10 = low.rolling(10, min_periods=3).min()
    rp10 = ((close - lo10) / (hi10 - lo10).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)
    hi60 = high.rolling(60, min_periods=15).max()
    lo60 = low.rolling(60, min_periods=15).min()
    rp60 = ((close - lo60) / (hi60 - lo60).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)
    out["rp10_c"] = rp10 - 0.5
    out["rp30_c"] = out["range_pos_30"] - 0.5
    out["rp60_c"] = rp60 - 0.5

    out["prev_body_ratio"] = out["body_ratio"].shift(1).fillna(0.0)
    out["prev_wick_imbalance"] = out["wick_imbalance"].shift(1).fillna(0.0)
    out["accel_1"] = out["ret_1"] - out["ret_1"].shift(1).fillna(0.0)
    out["accel_2"] = out["ret_2"] - out["ret_2"].shift(2).fillna(0.0)

    bbw_ma = out["bb_width"].rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    out["bb_squeeze"] = (out["bb_width"] / bbw_ma).fillna(1.0).clip(0.2, 4.0)

    v_ma = vol.rolling(20, min_periods=5).mean()
    v_sd = vol.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    out["vol_z"] = ((vol - v_ma) / v_sd).fillna(0.0).clip(-3.0, 4.0)

    r1 = close.pct_change()
    r4 = close.pct_change(4)
    net = (close - close.shift(20)).abs()
    tot = close.diff().abs().rolling(20).sum().replace(0.0, np.nan)
    out["er20"] = (net / tot).fillna(0.0)
    out["ac1_30"] = r1.rolling(30).corr(r1.shift(1)).fillna(0.0)
    out["vr4"] = (r4.rolling(48).var() / (4.0 * r1.rolling(48).var().replace(0.0, np.nan))).fillna(1.0).clip(0.2, 3.0)
    out["body_abs_atr"] = ((close - open_).abs() / (out["atr"].replace(0.0, np.nan) + 1e-12)).fillna(0.0).clip(0.0, 6.0)

    # Regime interaction terms (strictly signed!)
    out["z20_x_er20"] = out["zscore_20"] * out["er20"]
    out["z20_x_ac1"] = out["zscore_20"] * out["ac1_30"]
    out["z20_x_vr4"] = out["zscore_20"] * (out["vr4"] - 1.0)
    out["ret1_x_volz"] = out["ret_1_atr"] * out["vol_z"]
    out["ret3_x_spike"] = out["ret_3_atr"] * out["spike_ratio"]
    out["r7_x_er20"] = out["rsi_7_c"] * out["er20"]
    out["bb_x_ac1"] = out["bb_pct_c"] * out["ac1_30"]
    out["consec_x_volz"] = out["consec_dir"] * out["vol_z"]

    for c in SYM_FEATURES:
        out[c] = out[c].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out


def flip_X(X: np.ndarray, n_signed: int = len(SIGNED_COLS)) -> np.ndarray:
    Xf = X.copy()
    Xf[:, :n_signed] = -Xf[:, :n_signed]
    return Xf


def sym_predict_proba(model: Any, X: np.ndarray) -> np.ndarray:
    p1 = model.predict_proba(X)[:, 1]
    p2 = model.predict_proba(flip_X(X))[:, 1]
    return 0.5 * (p1 + (1.0 - p2))


def eval_group(name: str, files: list[Path], horizons: list[int]) -> None:
    if not files:
        return
    # Precompute features per file once
    prepared = []
    for f in files:
        df = pd.read_csv(f)
        if len(df) < 400:
            continue
        prepared.append((f.stem, build_sym_features(df)))

    for h in horizons:
        gap = h + 10
        per_asset = []
        for sym, fdf in prepared:
            close = fdf["close"].astype(float)
            fut = close.shift(-h)
            v = fdf.iloc[65:-h].copy()
            v["target"] = np.where(fut.iloc[65:-h] > v["close"], 1, np.where(fut.iloc[65:-h] < v["close"], 0, -1))
            v = v[v["target"] != -1].reset_index(drop=True)
            if len(v) >= 250:
                per_asset.append(v)

        if not per_asset:
            continue

        k_folds = 5
        oof_lr, oof_xgb, oof_hgb, oof_y = [], [], [], []
        fold_accs = []

        for fold in range(k_folds):
            tr_parts, te_parts = [], []
            for v in per_asset:
                n = len(v)
                f0, f1 = int(n * fold / k_folds), int(n * (fold + 1) / k_folds)
                te_parts.append(v.iloc[f0:f1])
                left = v.iloc[: max(0, f0 - gap)]
                right = v.iloc[min(n, f1 + gap) :]
                if len(left): tr_parts.append(left)
                if len(right): tr_parts.append(right)
            tr = pd.concat(tr_parts, ignore_index=True)
            te = pd.concat(te_parts, ignore_index=True)
            X_tr_raw, y_tr_raw = tr[SYM_FEATURES].values, tr["target"].values
            X_te, y_te = te[SYM_FEATURES].values, te["target"].values

            # Strict sign-flip augmentation on train -> ZERO market-drift leakage!
            X_tr = np.vstack([X_tr_raw, flip_X(X_tr_raw)])
            y_tr = np.concatenate([y_tr_raw, 1 - y_tr_raw])

            lr = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.004, max_iter=400))])
            lr.fit(X_tr, y_tr)
            pl = sym_predict_proba(lr, X_te)

            xm = xgb.XGBClassifier(
                n_estimators=220, learning_rate=0.025, max_depth=3,
                min_child_weight=120, subsample=0.75, colsample_bytree=0.7,
                reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1,
            )
            xm.fit(X_tr, y_tr)
            px = sym_predict_proba(xm, X_te)

            hm = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.025, max_depth=3, max_leaf_nodes=8,
                min_samples_leaf=120, l2_regularization=6.0, random_state=42,
            )
            hm.fit(X_tr, y_tr)
            ph = sym_predict_proba(hm, X_te)

            pb = 0.40 * px + 0.35 * ph + 0.25 * pl
            fold_accs.append(round(float(((pb >= 0.5).astype(int) == y_te).mean() * 100), 2))
            oof_lr.append(pl); oof_xgb.append(px); oof_hgb.append(ph); oof_y.append(y_te)

        y_all = np.concatenate(oof_y)
        px_all = np.concatenate(oof_xgb)
        ph_all = np.concatenate(oof_hgb)
        pl_all = np.concatenate(oof_lr)
        pb_all = 0.40 * px_all + 0.35 * ph_all + 0.25 * pl_all

        out_parts = []
        for mn, p in [("LR", pl_all), ("XGB", px_all), ("HGB", ph_all), ("BLD", pb_all)]:
            ps = []
            for th in (0.50, 0.52, 0.54, 0.56, 0.58, 0.60):
                m = (p >= th) | (p <= 1.0 - th)
                cnt = int(m.sum())
                if cnt >= 30:
                    w = int(((p[m] >= 0.5).astype(int) == y_all[m]).sum())
                    pv = float(binomtest(w, cnt, 0.5, alternative="greater").pvalue)
                    ps.append(f"{th}:{w/cnt*100:.1f}%({cnt},p={pv:.3f})")
            if ps:
                out_parts.append(f"{mn}=[{', '.join(ps)}]")
        print(f"[{name:24s} h={h}] assets={len(per_asset):2d} n={len(y_all):5d} folds={fold_accs} | " + " ; ".join(out_parts), flush=True)


def main() -> None:
    extra = json.loads((CACHE_DIR / "extra_manifest.json").read_text(encoding="utf-8")) if (CACHE_DIR / "extra_manifest.json").exists() else []
    extra_syms_by_cat: dict[str, set[str]] = {}
    for row in extra:
        extra_syms_by_cat.setdefault(row["category"], set()).add(row["symbol"])

    g10 = {"EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD"}

    for tf, horizons in [("15s", [1, 2, 4]), ("1m", [1, 2, 3, 5]), ("5m", [1, 2, 3])]:
        all_files = sorted((CACHE_DIR / tf).glob("*.csv"))
        g10_files = [f for f in all_files if len(f.stem) >= 6 and f.stem[:3] in g10 and f.stem[3:6] in g10 and "_otc" in f.stem]
        stock_files = [f for f in all_files if f.stem in extra_syms_by_cat.get("stock", set())]
        comm_files = [f for f in all_files if f.stem in (extra_syms_by_cat.get("commodity", set()) | extra_syms_by_cat.get("index", set()))]
        crypto_otc_files = [f for f in all_files if f.stem in ({"BITB_otc", "ADA-USD_otc", "DOTUSD_otc", "TRX-USD_otc", "MATIC_otc", "TON-USD_otc"} | extra_syms_by_cat.get("cryptocurrency", set()))]

        eval_group(f"PO_{tf}_G10_FX", g10_files, horizons)
        eval_group(f"PO_{tf}_CRYPTO_OTC", crypto_otc_files, horizons)
        eval_group(f"PO_{tf}_STOCKS_OTC", stock_files, horizons)
        eval_group(f"PO_{tf}_COMMOD_IDX", comm_files, horizons)

    # Binance real spot crypto
    bfiles_1m = sorted((CACHE_DIR / "binance").glob("*_1m.csv"))
    bfiles_5m = sorted((CACHE_DIR / "binance").glob("*_5m.csv"))
    eval_group("BINANCE_REAL_1m", bfiles_1m, [1, 2, 3, 5])
    eval_group("BINANCE_REAL_5m", bfiles_5m, [1, 2, 3])


if __name__ == "__main__":
    main()
