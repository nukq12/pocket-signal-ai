from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.research_po_models import add_extended_features, is_g10_fx

CACHE_DIR = Path("data/po_cache")
CRYPTO_STEMS = {"BITB_otc", "ADA-USD_otc", "DOTUSD_otc", "TRX-USD_otc", "MATIC_otc", "TON-USD_otc"}
EXOTIC_STEMS = {"AEDCNY_otc", "EURRUB_otc", "USDBRL_otc", "USDCNH_otc", "ZARUSD_otc", "EURHUF_otc"}

NON_STATIONARY = {"sin_tod", "cos_tod", "ema100_dist", "ema200_dist", "ema50_200_diff"}


def run_purged_cv(tf: str, horizon: int, group: str) -> None:
    files = sorted((CACHE_DIR / tf).glob("*.csv"))
    if group == "G10_FX":
        files = [f for f in files if f.stem not in CRYPTO_STEMS and f.stem not in EXOTIC_STEMS]
    elif group == "EXOTIC_FX":
        files = [f for f in files if f.stem in EXOTIC_STEMS]
    elif group == "CRYPTO_OTC":
        files = [f for f in files if f.stem in CRYPTO_STEMS]

    if not files:
        return

    per_asset = []
    cols_use: list[str] = []
    for f in files:
        df = pd.read_csv(f)
        if len(df) < 500:
            continue
        fdf, all_cols = add_extended_features(df)
        close = fdf["close"].astype(float)
        r1 = close.pct_change()
        net = (close - close.shift(20)).abs()
        tot = close.diff().abs().rolling(20).sum().replace(0, np.nan)
        fdf["er20"] = (net / tot).fillna(0.0)
        fdf["ac1_30"] = r1.rolling(30).corr(r1.shift(1)).fillna(0.0)
        fdf["body_abs_atr"] = (close - fdf["open"].astype(float)).abs() / (fdf["atr"].replace(0, np.nan) + 1e-12)
        fdf["body_abs_atr"] = fdf["body_abs_atr"].fillna(0.0).clip(0.0, 6.0)
        cols_use = [c for c in (all_cols + ["er20", "ac1_30", "body_abs_atr"]) if c not in NON_STATIONARY]

        fut = close.shift(-horizon)
        fdf["target"] = np.where(fut > close, 1, np.where(fut < close, 0, -1))
        v = fdf.iloc[65:-horizon].copy()
        v = v[v["target"] != -1].reset_index(drop=True)
        for c in cols_use:
            v[c] = v[c].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        per_asset.append(v)

    if not per_asset:
        return

    # 5-fold chronological block CV synchronized across all assets in the group
    k_folds = 5
    gap = horizon + 10
    oof_lr, oof_xgb, oof_hgb, oof_y = [], [], [], []
    oof_r7, oof_bb, oof_volz = [], [], []
    fold_stats = []

    for fold in range(k_folds):
        tr_parts, te_parts = [], []
        for v in per_asset:
            n = len(v)
            f0 = int(n * fold / k_folds)
            f1 = int(n * (fold + 1) / k_folds)
            te_parts.append(v.iloc[f0:f1])
            left = v.iloc[: max(0, f0 - gap)]
            right = v.iloc[min(n, f1 + gap) :]
            if len(left):
                tr_parts.append(left)
            if len(right):
                tr_parts.append(right)
        tr = pd.concat(tr_parts, ignore_index=True)
        te = pd.concat(te_parts, ignore_index=True)
        X_tr, y_tr = tr[cols_use].values, tr["target"].values
        X_te, y_te = te[cols_use].values, te["target"].values

        lr = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.005, max_iter=400))])
        lr.fit(X_tr, y_tr)
        pl = lr.predict_proba(X_te)[:, 1]

        xm = xgb.XGBClassifier(
            n_estimators=220,
            learning_rate=0.025,
            max_depth=3,
            min_child_weight=100,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=3.0,
            reg_lambda=8.0,
            random_state=42,
            n_jobs=-1,
        )
        xm.fit(X_tr, y_tr)
        px = xm.predict_proba(X_te)[:, 1]

        hm = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.025,
            max_depth=3,
            max_leaf_nodes=8,
            min_samples_leaf=100,
            l2_regularization=6.0,
            random_state=42,
        )
        hm.fit(X_tr, y_tr)
        ph = hm.predict_proba(X_te)[:, 1]

        pb = 0.40 * px + 0.35 * ph + 0.25 * pl
        fold_acc = float(((pb >= 0.5).astype(int) == y_te).mean() * 100)
        fold_stats.append(round(fold_acc, 2))

        oof_lr.append(pl); oof_xgb.append(px); oof_hgb.append(ph); oof_y.append(y_te)
        oof_r7.append(te["rsi_7"].values); oof_bb.append(te["bb_pct"].values); oof_volz.append(te["vol_z"].values)

    y_all = np.concatenate(oof_y)
    px_all = np.concatenate(oof_xgb)
    ph_all = np.concatenate(oof_hgb)
    pl_all = np.concatenate(oof_lr)
    pb_all = 0.40 * px_all + 0.35 * ph_all + 0.25 * pl_all

    summary = []
    for name, p in [("LR", pl_all), ("XGB", px_all), ("HGB", ph_all), ("BLD", pb_all)]:
        parts = []
        for th in (0.50, 0.52, 0.54, 0.56, 0.58):
            m = (p >= th) | (p <= 1.0 - th)
            cnt = int(m.sum())
            if cnt >= 40:
                w = int(((p[m] >= 0.5).astype(int) == y_all[m]).sum())
                pv = float(binomtest(w, cnt, 0.5, alternative="greater").pvalue)
                parts.append(f"{th}:{w/cnt*100:.1f}%({cnt},p={pv:.3f})")
        summary.append(f"{name}=[{', '.join(parts)}]")
    print(f"[{tf} h={horizon} {group:10s}] n={len(y_all)} folds={fold_stats} -> " + " | ".join(summary))


def main() -> None:
    for tf in ("15s", "30s", "1m"):
        for h in ((1, 2, 4) if tf == "15s" else ((1, 2) if tf == "30s" else (1, 2, 3, 5))):
            for grp in ("G10_FX", "CRYPTO_OTC", "EXOTIC_FX"):
                run_purged_cv(tf, h, grp)


if __name__ == "__main__":
    main()
