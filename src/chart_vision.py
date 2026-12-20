from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


def _rsi_from_series(values: np.ndarray, period: int = 14) -> float:
    if len(values) < 5:
        return 50.0
    s = pd.Series(values, dtype=float)
    p = min(period, max(4, len(values) // 2))
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / p, min_periods=2, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / p, min_periods=2, adjust=False).mean()
    rs = avg_gain.iloc[-1] / (avg_loss.iloc[-1] if avg_loss.iloc[-1] > 1e-9 else 1e-9)
    return float(100.0 - (100.0 / (1.0 + rs)))


def analyze_chart_image(image_bytes: bytes) -> dict[str, Any]:
    """Extract Japanese candlesticks from a Pocket Option / TradingView screenshot
    and perform quantitative technical analysis (trend, RSI, S/R levels, candle patterns).
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    # Downscale very large retina screenshots for fast, clean processing
    max_w = 1280
    if img.width > max_w:
        ratio = max_w / img.width
        img = img.resize((max_w, int(img.height * ratio)), Image.Resampling.BILINEAR)

    arr = np.asarray(img, dtype=np.int16)
    h, w, _ = arr.shape

    # Trim outer UI margins (top toolbar, bottom time axis, right Pocket Option trade panel)
    y0, y1 = int(h * 0.10), int(h * 0.88)
    x0, x1 = int(w * 0.03), int(w * 0.84)
    crop = arr[y0:y1, x0:x1]
    ch, cw, _ = crop.shape

    r = crop[:, :, 0]
    g = crop[:, :, 1]
    b = crop[:, :, 2]

    # Robust masks for green (bullish) and red/coral (bearish) candlesticks
    green_mask = (g > 110) & ((g - r) > 28) & ((g - b) > 18)
    red_mask = (r > 130) & ((r - g) > 35) & ((r - b) > 25)
    candle_mask = green_mask | red_mask

    # Filter out huge solid UI buttons (if a column has >55% solid green/red height, it's likely a button)
    col_counts = candle_mask.sum(axis=0)
    valid_col = (col_counts >= 3) & (col_counts < int(ch * 0.55))

    # Group contiguous x-columns into individual candle segments
    segments: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for x in range(cw):
        if valid_col[x] and not in_seg:
            in_seg = True
            seg_start = x
        elif not valid_col[x] and in_seg:
            in_seg = False
            if 1 <= (x - seg_start) <= max(28, int(cw * 0.05)):
                segments.append((seg_start, x))
    if in_seg and 1 <= (cw - seg_start) <= max(28, int(cw * 0.05)):
        segments.append((seg_start, cw))

    candles: list[dict[str, float]] = []
    for sx, ex in segments:
        g_sub = green_mask[:, sx:ex]
        r_sub = red_mask[:, sx:ex]
        g_cnt = int(g_sub.sum())
        r_cnt = int(r_sub.sum())
        if g_cnt + r_cnt < 4:
            continue

        is_bull = g_cnt >= r_cnt
        sub = g_sub if is_bull else r_sub
        row_sums = sub.sum(axis=1)
        ys = np.where(row_sums > 0)[0]
        if len(ys) < 2:
            continue

        top_y = int(ys[0])
        bot_y = int(ys[-1])
        # Body rows are rows with width >= 50% of max candle width in this segment
        max_w_seg = int(row_sums.max())
        body_ys = np.where(row_sums >= max(1, int(max_w_seg * 0.5)))[0]
        b_top = int(body_ys[0]) if len(body_ys) else top_y
        b_bot = int(body_ys[-1]) if len(body_ys) else bot_y

        # Convert y (downward) -> normalized price (upward 0..100)
        high_p = 100.0 * (1.0 - top_y / ch)
        low_p = 100.0 * (1.0 - bot_y / ch)
        body_hi = 100.0 * (1.0 - b_top / ch)
        body_lo = 100.0 * (1.0 - b_bot / ch)

        open_p = body_lo if is_bull else body_hi
        close_p = body_hi if is_bull else body_lo

        candles.append(
            {
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "bull": 1.0 if is_bull else 0.0,
            }
        )

    if len(candles) < 8:
        return {
            "ok": False,
            "candles_found": len(candles),
            "error": (
                "Не удалось распознать достаточно свечей на скриншоте "
                f"(найдено: {len(candles)}).\n\n"
                "Убедись, что на Pocket Option включён тип графика <b>«Японские свечи»</b> (зелёные и красные), "
                "и сделай скриншот самой области графика."
            ),
        }

    # Use up to last 45 detected candles
    recent = candles[-45:]
    closes = np.array([c["close"] for c in recent], dtype=float)
    highs = np.array([c["high"] for c in recent], dtype=float)
    lows = np.array([c["low"] for c in recent], dtype=float)
    bulls = np.array([c["bull"] for c in recent], dtype=float)

    c_series = pd.Series(closes)
    ema_fast = float(c_series.ewm(span=min(7, len(closes)), adjust=False).mean().iloc[-1])
    ema_slow = float(c_series.ewm(span=min(18, len(closes)), adjust=False).mean().iloc[-1])
    ema_fast_prev = float(c_series.ewm(span=min(7, len(closes)), adjust=False).mean().iloc[-3])

    rsi = _rsi_from_series(closes, period=14)

    # Price position inside recent range (support/resistance proximity)
    rng_hi = float(highs.max())
    rng_lo = float(lows.min())
    rng = max(1e-6, rng_hi - rng_lo)
    pos_pct = ((closes[-1] - rng_lo) / rng) * 100.0

    # Last candle geometry
    last = recent[-1]
    prev = recent[-2]
    last_rng = max(1e-6, last["high"] - last["low"])
    last_body = abs(last["close"] - last["open"])
    upper_wick = last["high"] - max(last["open"], last["close"])
    lower_wick = min(last["open"], last["close"]) - last["low"]

    # Consecutive same-color candles at the right edge
    consec = 1
    for i in range(len(bulls) - 2, -1, -1):
        if bulls[i] == bulls[-1]:
            consec += 1
        else:
            break
    consec_signed = consec if bulls[-1] == 1.0 else -consec

    score = 0
    reasons: list[str] = []

    # 1. Trend (EMA fast vs slow + slope)
    if ema_fast > ema_slow and ema_fast >= ema_fast_prev:
        score += 1
        reasons.append("🟢 <b>Тренд:</b> восходящий (быстрая EMA выше медленной)")
    elif ema_fast < ema_slow and ema_fast <= ema_fast_prev:
        score -= 1
        reasons.append("🔴 <b>Тренд:</b> нисходящий (быстрая EMA ниже медленной)")
    else:
        reasons.append("🟡 <b>Тренд:</b> боковик / смена направления")

    # 2. RSI from extracted candle closes
    if rsi <= 32:
        score += 1
        reasons.append(f"🟢 <b>RSI (~{rsi:.0f}):</b> перепроданность — вероятен отскок вверх")
    elif rsi >= 68:
        score -= 1
        reasons.append(f"🔴 <b>RSI (~{rsi:.0f}):</b> перекупленность — вероятен откат вниз")
    else:
        reasons.append(f"🟡 <b>RSI (~{rsi:.0f}):</b> нейтральная зона")

    # 3. Support / Resistance proximity
    if pos_pct <= 18:
        score += 1
        reasons.append(f"🟢 <b>Уровень:</b> цена у нижней границы поддержки ({pos_pct:.0f}% диапазона)")
    elif pos_pct >= 82:
        score -= 1
        reasons.append(f"🔴 <b>Уровень:</b> цена у верхней границы сопротивления ({pos_pct:.0f}% диапазона)")
    else:
        reasons.append(f"🟡 <b>Уровень:</b> середина диапазона ({pos_pct:.0f}%)")

    # 4. Candle pattern (pinbar / rejection / engulfing)
    if lower_wick / last_rng > 0.45 and last_body / last_rng < 0.45:
        score += 1
        reasons.append("🟢 <b>Свеча:</b> длинная нижняя тень (откуп снизу / пинбар вверх)")
    elif upper_wick / last_rng > 0.45 and last_body / last_rng < 0.45:
        score -= 1
        reasons.append("🔴 <b>Свеча:</b> длинная верхняя тень (давление сверху / пинбар вниз)")
    elif last["bull"] == 1.0 and prev["bull"] == 0.0 and last["close"] > prev["open"]:
        score += 1
        reasons.append("🟢 <b>Свеча:</b> бычье поглощение")
    elif last["bull"] == 0.0 and prev["bull"] == 1.0 and last["close"] < prev["open"]:
        score -= 1
        reasons.append("🔴 <b>Свеча:</b> медвежье поглощение")
    else:
        reasons.append(f"🟡 <b>Свеча:</b> {'зелёная' if last['bull'] == 1.0 else 'красная'} без явного паттерна разворота")

    # 5. Exhaustion vs Momentum
    if consec_signed >= 5:
        score -= 1
        reasons.append(f"🔴 <b>Импульс:</b> {consec} зелёных свечей подряд — риск коррекции вниз")
    elif consec_signed <= -5:
        score += 1
        reasons.append(f"🟢 <b>Импульс:</b> {consec} красных свечей подряд — риск отскока вверх")
    elif consec_signed in (2, 3):
        score += 1
        reasons.append(f"🟢 <b>Импульс:</b> уверенная серия вверх ({consec} свечи)")
    elif consec_signed in (-2, -3):
        score -= 1
        reasons.append(f"🔴 <b>Импульс:</b> уверенная серия вниз ({consec} свечи)")

    # Final decision
    if score >= 2:
        direction = "CALL"
        confidence = min(78, 56 + score * 5)
    elif score <= -2:
        direction = "PUT"
        confidence = min(78, 56 + abs(score) * 5)
    else:
        direction = "WAIT"
        confidence = 50 + abs(score) * 3

    return {
        "ok": True,
        "candles_found": len(recent),
        "direction": direction,
        "confidence": confidence,
        "score": score,
        "rsi": round(rsi, 1),
        "pos_pct": round(pos_pct, 1),
        "reasons": reasons,
    }
