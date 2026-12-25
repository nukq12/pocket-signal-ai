from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR
from src.sym_engine import (
    ALL_SIGNED,
    G10_CURRENCIES,
    NO_VOL_FEATS,
    NO_VOL_SIGNED,
    SYM_FEATURES,
    SymmetricEnsemble,
    build_sym_features,
    flip_matrix,
)

warnings.filterwarnings("ignore", category=FutureWarning)

CACHE_DIR = Path("data/po_cache")


def _fit_ensemble(
    X_tr_raw: np.ndarray,
    y_tr_raw: np.ndarray,
    n_signed: int,
    lr_c: float = 0.004,
) -> list[tuple[Any, float]]:
    X_tr = np.vstack([X_tr_raw, flip_matrix(X_tr_raw, n_signed)])
    y_tr = np.concatenate([y_tr_raw, 1 - y_tr_raw])

    lr = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=lr_c, max_iter=500))])
    lr.fit(X_tr, y_tr)

    xm = xgb.XGBClassifier(
        n_estimators=260,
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

    hm = HistGradientBoostingClassifier(
        max_iter=240,
        learning_rate=0.025,
        max_depth=3,
        max_leaf_nodes=8,
        min_samples_leaf=100,
        l2_regularization=6.0,
        random_state=42,
    )
    hm.fit(X_tr, y_tr)

    return [(xm, 0.40), (hm, 0.40), (lr, 0.20)]


def _threshold_curve(probs: np.ndarray, y: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for th in (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68):
        m = (probs >= th) | (probs <= 1.0 - th)
        cnt = int(m.sum())
        if cnt < 25:
            continue
        wins = int(((probs[m] >= 0.5).astype(int) == y[m]).sum())
        wr = wins / cnt
        pv = float(binomtest(wins, cnt, 0.5, alternative="greater").pvalue)
        rows.append({
            "th": th,
            "trades": cnt,
            "wins": wins,
            "wr": round(wr * 100.0, 2),
            "pval": round(pv, 5),
        })
    return rows


def train_and_evaluate_spec(
    group: str,
    tf: str,
    horizon: int,
    files: list[Path],
    use_volume: bool = False,
) -> tuple[str, dict[str, Any]] | None:
    feat_cols = SYM_FEATURES if use_volume else NO_VOL_FEATS
    n_signed = len(ALL_SIGNED) if use_volume else len(NO_VOL_SIGNED)

    prepared = []
    for f in files:
        if not f.exists():
            continue
        df = pd.read_csv(f)
        if len(df) < 350:
            continue
        prepared.append((f.stem, build_sym_features(df)))

    if not prepared:
        return None

    gap = horizon + 10
    per_asset_close, per_asset_next = [], []
    for _, fdf in prepared:
        close = fdf["close"].astype(float)
        opn_next = fdf["open"].astype(float).shift(-1)
        fut = close.shift(-horizon)

        vc = fdf.iloc[65:-horizon].copy()
        fc = fut.iloc[65:-horizon]
        vc["target"] = np.where(fc > vc["close"], 1, np.where(fc < vc["close"], 0, -1))
        vc = vc[vc["target"] != -1].reset_index(drop=True)
        if len(vc) >= 240:
            per_asset_close.append(vc)

        vn = fdf.iloc[65:-horizon].copy()
        en = opn_next.iloc[65:-horizon]
        vn["target"] = np.where(fc > en, 1, np.where(fc < en, 0, -1))
        vn = vn[vn["target"] != -1].reset_index(drop=True)
        if len(vn) >= 240:
            per_asset_next.append(vn)

    if not per_asset_close:
        return None

    k_folds = 5
    oof_c_p, oof_c_y = [], []
    oof_n_p, oof_n_y = [], []

    for fold in range(k_folds):
        # Close-to-close fold
        tr_p, te_p = [], []
        for v in per_asset_close:
            n = len(v); f0, f1 = int(n * fold / k_folds), int(n * (fold + 1) / k_folds)
            te_p.append(v.iloc[f0:f1])
            l, r = v.iloc[: max(0, f0 - gap)], v.iloc[min(n, f1 + gap) :]
            if len(l): tr_p.append(l)
            if len(r): tr_p.append(r)
        tr_c, te_c = pd.concat(tr_p, ignore_index=True), pd.concat(te_p, ignore_index=True)
        ens_c = SymmetricEnsemble(_fit_ensemble(tr_c[feat_cols].values, tr_c["target"].values, n_signed), feat_cols, n_signed, group, tf, horizon)
        oof_c_p.append(ens_c.predict_proba(te_c)[:, 1])
        oof_c_y.append(te_c["target"].values)

        # Next-open-to-close fold (exact -2 execution delay)
        tr_p2, te_p2 = [], []
        for v in per_asset_next:
            n = len(v); f0, f1 = int(n * fold / k_folds), int(n * (fold + 1) / k_folds)
            te_p2.append(v.iloc[f0:f1])
            l, r = v.iloc[: max(0, f0 - gap)], v.iloc[min(n, f1 + gap) :]
            if len(l): tr_p2.append(l)
            if len(r): tr_p2.append(r)
        tr_n, te_n = pd.concat(tr_p2, ignore_index=True), pd.concat(te_p2, ignore_index=True)
        ens_n = SymmetricEnsemble(_fit_ensemble(tr_n[feat_cols].values, tr_n["target"].values, n_signed), feat_cols, n_signed, group, tf, horizon)
        oof_n_p.append(ens_n.predict_proba(te_n)[:, 1])
        oof_n_y.append(te_n["target"].values)

    pc, yc = np.concatenate(oof_c_p), np.concatenate(oof_c_y)
    pn, yn = np.concatenate(oof_n_p), np.concatenate(oof_n_y)
    curve_c = _threshold_curve(pc, yc)
    curve_n = _threshold_curve(pn, yn)

    # Pick honest operating strict_threshold: must beat breakeven on BOTH close and next_open execution
    next_map = {r["th"]: r for r in curve_n}
    def _score_th(r: dict[str, Any]) -> float:
        if r["th"] < 0.54 or r["trades"] < 35:
            return -999.0
        n_wr = float(next_map.get(r["th"], {}).get("wr", r["wr"]))
        if n_wr < 53.5 and r["wr"] < 55.0:
            return -500.0 + n_wr
        effective_wr = 0.6 * r["wr"] + 0.4 * n_wr
        return (effective_wr - 54.0) * float(np.sqrt(min(r["trades"], 600)))

    best_c = max(
        (r for r in curve_c if r["trades"] >= 35),
        key=_score_th,
        default=curve_c[-1] if curve_c else {"th": 0.56, "wr": 50.0, "trades": 0, "pval": 1.0},
    )
    match_n = next_map.get(best_c["th"], {})

    # Train final production model on ALL clean historical data for this asset group
    full_df = pd.concat(per_asset_close, ignore_index=True)
    final_models = _fit_ensemble(full_df[feat_cols].values, full_df["target"].values, n_signed)
    # Use single-threaded inference in uvicorn workers
    for est, _ in final_models:
        if hasattr(est, "n_jobs"):
            est.n_jobs = 1

    key = f"sym_{group}_{tf}_h{horizon}"
    metrics = {
        "label": key,
        "group": group,
        "timeframe": tf,
        "horizon": horizon,
        "use_volume": use_volume,
        "assets": len(per_asset_close),
        "samples": int(len(full_df)),
        "strict_threshold": float(best_c["th"]),
        "oos_wr": float(best_c["wr"]),
        "oos_trades": int(best_c["trades"]),
        "oos_pval": float(best_c["pval"]),
        "next_open_oos_wr": float(match_n.get("wr", best_c["wr"])),
        "next_open_trades": int(match_n.get("trades", 0)),
        "curve_close": curve_c,
        "curve_next_open": curve_n,
    }

    prod_model = SymmetricEnsemble(
        models=final_models,
        feature_cols=feat_cols,
        n_signed=n_signed,
        asset_group=group,
        timeframe=tf,
        horizon=horizon,
        strict_threshold=float(best_c["th"]),
        metrics=metrics,
    )
    joblib.dump(prod_model, MODELS_DIR / f"model_{key}.joblib")
    print(
        f"SAVED {key:26s} | n={len(full_df):5d} | th={best_c['th']:.2f} | "
        f"close={best_c['wr']:.1f}%({best_c['trades']}, p={best_c['pval']:.4f}) | "
        f"next_open={match_n.get('wr', 0.0):.1f}%({match_n.get('trades', 0)})",
        flush=True,
    )
    return key, metrics


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    extra = json.loads((CACHE_DIR / "extra_manifest.json").read_text(encoding="utf-8"))
    by_cat: dict[str, set[str]] = {}
    for e in extra:
        by_cat.setdefault(e["category"], set()).add(e["symbol"])

    crypto_syms = {"BITB_otc", "ADA-USD_otc", "DOTUSD_otc", "TRX-USD_otc", "MATIC_otc", "TON-USD_otc"} | by_cat.get("cryptocurrency", set())
    stock_syms = by_cat.get("stock", set())
    commod_syms = by_cat.get("commodity", set()) | by_cat.get("index", set())

    specs: list[tuple[str, str, int, list[Path], bool]] = []
    for tf, hs in [("15s", [2, 4]), ("1m", [1, 2, 3, 5])]:
        all_files = sorted((CACHE_DIR / tf).glob("*.csv"))
        g10_files = [f for f in all_files if len(f.stem) >= 6 and f.stem[:3] in G10_CURRENCIES and f.stem[3:6] in G10_CURRENCIES and "_otc" in f.stem]
        comm_files = [CACHE_DIR / tf / f"{s}.csv" for s in sorted(commod_syms)]
        cryp_files = [CACHE_DIR / tf / f"{s}.csv" for s in sorted(crypto_syms)]
        stck_files = [CACHE_DIR / tf / f"{s}.csv" for s in sorted(stock_syms)]

        for h in hs:
            specs.append(("commod", tf, h, comm_files, False))
            specs.append(("crypto_otc", tf, h, cryp_files, False))
            specs.append(("stocks_otc", tf, h, stck_files, False))
            if (tf == "15s" and h in (2, 4)) or (tf == "1m" and h in (1, 3)):
                specs.append(("fx_otc", tf, h, g10_files, False))

    # 30s native FX + Crypto
    f30 = sorted((CACHE_DIR / "30s").glob("*.csv"))
    f30_g10 = [f for f in f30 if len(f.stem) >= 6 and f.stem[:3] in G10_CURRENCIES and f.stem[3:6] in G10_CURRENCIES and "_otc" in f.stem]
    specs.append(("fx_otc", "30s", 1, f30_g10, False))

    # 5m Crypto & Commodities
    specs.append(("crypto_otc", "5m", 2, [CACHE_DIR / "5m" / f"{s}.csv" for s in sorted(crypto_syms)], False))
    specs.append(("commod", "5m", 2, [CACHE_DIR / "5m" / f"{s}.csv" for s in sorted(commod_syms)], False))

    # Real Spot Market models (Binance 1m & 5m with real volume)
    b1 = sorted((CACHE_DIR / "binance").glob("*_1m.csv"))
    b5 = sorted((CACHE_DIR / "binance").glob("*_5m.csv"))
    for h in (1, 2, 3, 5):
        specs.append(("real_crypto", "1m", h, b1, True))
    specs.append(("real_crypto", "5m", 1, b5, True))

    calibration: dict[str, Any] = {}
    for group, tf, h, flist, use_vol in specs:
        out = train_and_evaluate_spec(group, tf, h, flist, use_volume=use_vol)
        if out is not None:
            k, met = out
            calibration[k] = met

    (MODELS_DIR / "po_calibration.json").write_text(json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE! Saved {len(calibration)} calibrated models to models/po_calibration.json")


if __name__ == "__main__":
    main()
