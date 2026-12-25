from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .indicators import compute_indicators

# Strictly odd (sign-inverting under vertical chart mirror p -> -p) features
BASE_SIGNED_COLS: list[str] = [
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
    "z20_x_er20", "z20_x_ac1", "z20_x_vr4", "ret3_x_spike",
    "r7_x_er20", "bb_x_ac1",
]

VOL_SIGNED_COLS: list[str] = ["ret1_x_volz", "consec_x_volz"]

BASE_CONTEXT_COLS: list[str] = [
    "bb_width", "bb_squeeze", "atr_pct", "atr_ratio",
    "spike_ratio", "er20", "ac1_30", "vr4", "body_abs_atr",
]

VOL_CONTEXT_COLS: list[str] = ["vol_ratio", "vol_z"]

NO_VOL_SIGNED: list[str] = list(BASE_SIGNED_COLS)
NO_VOL_FEATS: list[str] = BASE_SIGNED_COLS + BASE_CONTEXT_COLS

ALL_SIGNED: list[str] = BASE_SIGNED_COLS + VOL_SIGNED_COLS
SYM_FEATURES: list[str] = ALL_SIGNED + BASE_CONTEXT_COLS + VOL_CONTEXT_COLS

G10_CURRENCIES: set[str] = {"EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD"}


def build_sym_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute sign-symmetric and unsigned regime context features on OHLCV dataframe."""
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
    avg_up = r_delta.clip(lower=0.0).ewm(alpha=1 / 4, min_periods=4, adjust=False).mean()
    avg_dn = (-r_delta.clip(upper=0.0)).ewm(alpha=1 / 4, min_periods=4, adjust=False).mean().replace(0.0, np.nan)
    rsi4 = (100.0 - (100.0 / (1.0 + avg_up / avg_dn))).fillna(50.0)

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

    # Signed regime interaction features (invert under vertical mirror)
    out["z20_x_er20"] = out["zscore_20"] * out["er20"]
    out["z20_x_ac1"] = out["zscore_20"] * out["ac1_30"]
    out["z20_x_vr4"] = out["zscore_20"] * (out["vr4"] - 1.0)
    out["ret3_x_spike"] = out["ret_3_atr"] * out["spike_ratio"]
    out["r7_x_er20"] = out["rsi_7_c"] * out["er20"]
    out["bb_x_ac1"] = out["bb_pct_c"] * out["ac1_30"]
    out["ret1_x_volz"] = out["ret_1_atr"] * out["vol_z"]
    out["consec_x_volz"] = out["consec_dir"] * out["vol_z"]

    for c in SYM_FEATURES:
        out[c] = out[c].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out


def flip_matrix(X: np.ndarray, n_signed: int) -> np.ndarray:
    """Negate only signed directional features to produce vertical chart mirror."""
    Xf = np.array(X, dtype=float, copy=True)
    Xf[:, :n_signed] = -Xf[:, :n_signed]
    return Xf


@dataclass
class SymmetricEnsemble:
    """Calibrated vertically anti-symmetric ensemble (zero directional drift bias)."""

    models: list[tuple[Any, float]]
    feature_cols: list[str]
    n_signed: int
    asset_group: str
    timeframe: str
    horizon: int
    strict_threshold: float = 0.56
    metrics: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, df_or_x: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(df_or_x, pd.DataFrame):
            X = df_or_x[self.feature_cols].values
        else:
            X = np.asarray(df_or_x, dtype=float)
        Xf = flip_matrix(X, self.n_signed)

        total_w = sum(w for _, w in self.models) or 1.0
        p_up = np.zeros(len(X), dtype=float)
        for est, w in self.models:
            if hasattr(est, "n_jobs"):
                est.n_jobs = 1
            p_orig = est.predict_proba(X)[:, 1]
            p_flip = est.predict_proba(Xf)[:, 1]
            # Exact vertical symmetry: P(UP | X) = 0.5 * (p(X) + (1 - p(flip(X))))
            p_sym = 0.5 * (p_orig + (1.0 - p_flip))
            p_up += (w / total_w) * p_sym

        p_up = np.clip(p_up, 0.02, 0.98)
        return np.column_stack([1.0 - p_up, p_up])


def classify_po_asset(pair: str, po_asset: dict[str, Any] | None, is_po_feed: bool) -> str:
    """Route an asset to its specialized empirically validated model family."""
    name = (po_asset or {}).get("name") or pair
    cat = str((po_asset or {}).get("category", "")).lower()
    is_otc = bool((po_asset or {}).get("is_otc", "otc" in name.lower()))

    if not is_po_feed and (cat == "cryptocurrency" or "USDT" in name or not is_otc):
        return "real_crypto"
    if not is_otc and cat == "cryptocurrency":
        return "real_crypto"
    if cat in ("commodity", "index"):
        return "commod"
    if cat == "stock":
        return "stocks_otc"
    if cat == "cryptocurrency" or "crypto" in cat:
        return "crypto_otc"
    return "fx_otc"
