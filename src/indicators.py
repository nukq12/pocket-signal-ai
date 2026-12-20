from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ema9_dist",
    "ema21_dist",
    "ema50_dist",
    "ema100_dist",
    "ema200_dist",
    "ema9_21_diff",
    "ema21_50_diff",
    "ema50_200_diff",
    "ema9_slope",
    "ema21_slope",
    "rsi_7",
    "rsi_14",
    "rsi_delta",
    "macd_norm",
    "macd_hist_norm",
    "macd_hist_delta",
    "bb_pct",
    "bb_width",
    "stoch_k",
    "stoch_d",
    "atr_pct",
    "atr_ratio",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "wick_imbalance",
    "consec_dir",
    "vol_ratio",
    "zscore_20",
    "range_pos_30",
    "spike_ratio",
]


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators and ML features to OHLCV dataframe."""
    out = df.copy()
    close = out["close"].astype(float)
    open_ = out["open"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)

    eps = 1e-12

    # EMAs (including higher-timeframe trend proxies EMA100 & EMA200)
    out["ema9"] = close.ewm(span=9, adjust=False).mean()
    out["ema21"] = close.ewm(span=21, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()
    out["ema100"] = close.ewm(span=100, adjust=False).mean()
    out["ema200"] = close.ewm(span=200, adjust=False).mean()

    out["ema9_dist"] = (close - out["ema9"]) / (close + eps)
    out["ema21_dist"] = (close - out["ema21"]) / (close + eps)
    out["ema50_dist"] = (close - out["ema50"]) / (close + eps)
    out["ema100_dist"] = (close - out["ema100"]) / (close + eps)
    out["ema200_dist"] = (close - out["ema200"]) / (close + eps)
    out["ema9_21_diff"] = (out["ema9"] - out["ema21"]) / (close + eps)
    out["ema21_50_diff"] = (out["ema21"] - out["ema50"]) / (close + eps)
    out["ema50_200_diff"] = (out["ema50"] - out["ema200"]) / (close + eps)
    out["ema9_slope"] = out["ema9"].pct_change(3).fillna(0.0)
    out["ema21_slope"] = out["ema21"].pct_change(5).fillna(0.0)

    # Returns
    for n in (1, 2, 3, 5, 10):
        out[f"ret_{n}"] = close.pct_change(n).fillna(0.0)

    # RSI
    out["rsi_7"] = _rsi(close, 7)
    out["rsi_14"] = _rsi(close, 14)
    out["rsi_delta"] = out["rsi_14"].diff().fillna(0.0)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    out["macd_norm"] = out["macd"] / (close + eps)
    out["macd_hist_norm"] = out["macd_hist"] / (close + eps)
    out["macd_hist_delta"] = out["macd_hist_norm"].diff().fillna(0.0)

    # Bollinger Bands (20, 2)
    bb_mid = close.rolling(20, min_periods=5).mean()
    bb_std = close.rolling(20, min_periods=5).std().fillna(0.0)
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    out["bb_mid"] = bb_mid
    bb_range = (out["bb_upper"] - out["bb_lower"]).replace(0.0, np.nan)
    out["bb_pct"] = ((close - out["bb_lower"]) / bb_range).fillna(0.5).clip(-0.5, 1.5)
    out["bb_width"] = (bb_range / (bb_mid + eps)).fillna(0.0)
    out["zscore_20"] = ((close - bb_mid) / (bb_std.replace(0.0, np.nan))).fillna(0.0).clip(-4.0, 4.0)

    # Stochastic (14, 3)
    low14 = low.rolling(14, min_periods=5).min()
    high14 = high.rolling(14, min_periods=5).max()
    stoch_denom = (high14 - low14).replace(0.0, np.nan)
    out["stoch_k"] = (100.0 * (close - low14) / stoch_denom).fillna(50.0)
    out["stoch_d"] = out["stoch_k"].rolling(3, min_periods=1).mean().fillna(50.0)

    # ATR (14)
    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, min_periods=5, adjust=False).mean()
    atr_long = tr.ewm(alpha=1 / 50, min_periods=10, adjust=False).mean()
    out["atr_pct"] = (out["atr"] / (close + eps)).fillna(0.0)
    out["atr_ratio"] = (out["atr"] / (atr_long + eps)).fillna(1.0).clip(0.2, 4.0)

    # Candle geometry & rejection imbalance
    candle_range = (high - low).replace(0.0, np.nan)
    body = close - open_
    out["body_ratio"] = (body / candle_range).fillna(0.0).clip(-1.0, 1.0)
    upper_wick = high - pd.concat([open_, close], axis=1).max(axis=1)
    lower_wick = pd.concat([open_, close], axis=1).min(axis=1) - low
    out["upper_wick_ratio"] = (upper_wick / candle_range).fillna(0.0).clip(0.0, 1.0)
    out["lower_wick_ratio"] = (lower_wick / candle_range).fillna(0.0).clip(0.0, 1.0)
    out["wick_imbalance"] = out["lower_wick_ratio"] - out["upper_wick_ratio"]

    # Range position over last 30 candles (support/resistance context)
    hi30 = high.rolling(30, min_periods=10).max()
    lo30 = low.rolling(30, min_periods=10).min()
    out["range_pos_30"] = ((close - lo30) / (hi30 - lo30).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)

    # Spike ratio (detects abnormal whipsaw/news candles)
    out["spike_ratio"] = (out["ret_1"].abs() / (out["atr_pct"] + 1e-6)).fillna(0.0).clip(0.0, 10.0)

    # Consecutive bullish/bearish candles
    dirs = np.sign(body.values)
    consec = np.zeros(len(dirs), dtype=float)
    for i in range(len(dirs)):
        if i == 0 or dirs[i] == 0:
            consec[i] = dirs[i]
        elif dirs[i] == np.sign(consec[i - 1]):
            consec[i] = np.clip(consec[i - 1] + dirs[i], -6, 6)
        else:
            consec[i] = dirs[i]
    out["consec_dir"] = consec

    # Volume ratio (0 when forex has no volume)
    vol_ma = volume.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    out["vol_ratio"] = (volume / vol_ma).fillna(1.0).clip(0.0, 5.0)

    # Clean infinities/NaNs in feature columns
    for col in FEATURE_COLUMNS:
        out[col] = out[col].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    return out


def technical_confluence(row: pd.Series) -> dict[str, Any]:
    """Evaluate classic technical confluence on the latest candle.

    Returns a score in [-5, +5] and human-readable Russian indicator summaries.
    """
    score = 0
    reasons: list[dict[str, str]] = []

    # 1. Trend (EMA 9 / 21 / 50)
    if row["ema9"] > row["ema21"] and row["close"] >= row["ema21"]:
        score += 1
        reasons.append({"name": "EMA 9/21", "bias": "CALL", "detail": "Восходящий импульс (EMA9 > EMA21)"})
    elif row["ema9"] < row["ema21"] and row["close"] <= row["ema21"]:
        score -= 1
        reasons.append({"name": "EMA 9/21", "bias": "PUT", "detail": "Нисходящий импульс (EMA9 < EMA21)"})
    else:
        reasons.append({"name": "EMA 9/21", "bias": "NEUTRAL", "detail": "Боковое движение / пересечение"})

    # 2. RSI (14) mean-reversion + momentum
    rsi = float(row["rsi_14"])
    if rsi <= 33:
        score += 1
        reasons.append({"name": f"RSI ({rsi:.1f})", "bias": "CALL", "detail": "Зона перепроданности — вероятен отскок вверх"})
    elif rsi >= 67:
        score -= 1
        reasons.append({"name": f"RSI ({rsi:.1f})", "bias": "PUT", "detail": "Зона перекупленности — вероятен откат вниз"})
    elif rsi > 54 and row["rsi_delta"] > 0:
        score += 1
        reasons.append({"name": f"RSI ({rsi:.1f})", "bias": "CALL", "detail": "Умеренный бычий импульс"})
    elif rsi < 46 and row["rsi_delta"] < 0:
        score -= 1
        reasons.append({"name": f"RSI ({rsi:.1f})", "bias": "PUT", "detail": "Умеренный медвежий импульс"})
    else:
        reasons.append({"name": f"RSI ({rsi:.1f})", "bias": "NEUTRAL", "detail": "Нейтральная зона"})

    # 3. Bollinger Bands (%B)
    bb_pct = float(row["bb_pct"])
    if bb_pct <= 0.15:
        score += 1
        reasons.append({"name": "Bollinger", "bias": "CALL", "detail": "Цена у нижней границы канала"})
    elif bb_pct >= 0.85:
        score -= 1
        reasons.append({"name": "Bollinger", "bias": "PUT", "detail": "Цена у верхней границы канала"})
    else:
        reasons.append({"name": "Bollinger", "bias": "NEUTRAL", "detail": f"Внутри канала ({bb_pct*100:.0f}%)"})

    # 4. MACD histogram
    if row["macd_hist"] > 0 and row["macd_hist_delta"] >= 0:
        score += 1
        reasons.append({"name": "MACD", "bias": "CALL", "detail": "Гистограмма растёт выше нуля"})
    elif row["macd_hist"] < 0 and row["macd_hist_delta"] <= 0:
        score -= 1
        reasons.append({"name": "MACD", "bias": "PUT", "detail": "Гистограмма падает ниже нуля"})
    else:
        reasons.append({"name": "MACD", "bias": "NEUTRAL", "detail": "Ослабление импульса"})

    # 5. Stochastic (14, 3)
    sk, sd = float(row["stoch_k"]), float(row["stoch_d"])
    if sk < 25 and sk >= sd:
        score += 1
        reasons.append({"name": f"Stoch ({sk:.0f})", "bias": "CALL", "detail": "Разворот вверх из зоны < 25"})
    elif sk > 75 and sk <= sd:
        score -= 1
        reasons.append({"name": f"Stoch ({sk:.0f})", "bias": "PUT", "detail": "Разворот вниз из зоны > 75"})
    else:
        reasons.append({"name": f"Stoch ({sk:.0f})", "bias": "NEUTRAL", "detail": "Без экстремума"})

    return {
        "score": int(score),
        "max_score": 5,
        "reasons": reasons,
        "rsi_14": round(rsi, 2),
        "bb_pct": round(bb_pct, 3),
        "stoch_k": round(sk, 1),
        "atr_pct": round(float(row["atr_pct"]) * 100, 4),
    }
