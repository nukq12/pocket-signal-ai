from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_PAYOUT_RATE, MODELS_DIR, PAIRS, TIMEFRAMES
from .indicators import FEATURE_COLUMNS, compute_indicators, technical_confluence
from .market_data import fetch_binance_deep, fetch_candles

# Cache loaded models and recent signals in memory to keep free-tier CPU low
_MODEL_CACHE: dict[str, dict[str, Any]] = {}
_SIGNAL_CACHE: dict[tuple[str, str, int, str], tuple[float, dict[str, Any]]] = {}
_SIGNAL_CACHE_TTL = 10.0
_INFER_SEM = asyncio.Semaphore(2)


def _model_path(timeframe: str, horizon: int) -> Path:
    return MODELS_DIR / f"model_{timeframe}_h{horizon}.joblib"


def _meta_path(timeframe: str, horizon: int) -> Path:
    return MODELS_DIR / f"meta_{timeframe}_h{horizon}.json"


def _build_estimator() -> VotingClassifier:
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=600, random_state=42)),
        ]
    )
    rf = RandomForestClassifier(
        n_estimators=220,
        max_depth=7,
        min_samples_leaf=25,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    et = ExtraTreesClassifier(
        n_estimators=220,
        max_depth=8,
        min_samples_leaf=25,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=260,
        max_depth=5,
        learning_rate=0.035,
        min_samples_leaf=35,
        l2_regularization=2.5,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=20,
        random_state=42,
    )
    return VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("et", et), ("hgb", hgb)],
        voting="soft",
        weights=[1.0, 1.6, 1.4, 2.5],
    )


def _prepare_dataset(df: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    feat_df = compute_indicators(df)
    future_close = feat_df["close"].shift(-horizon)
    target = (future_close > feat_df["close"]).astype(int)
    # Drop initial warmup rows (50) and trailing rows without target
    valid = feat_df.iloc[50:-horizon].copy()
    y = target.iloc[50:-horizon].copy()
    return valid, y


def _combine_signal(
    prob_up: float,
    tech_score: int,
    mode: str = "always",
    opt_threshold: float = 0.555,
    extra_bias: float = 0.0,
) -> tuple[str, float]:
    """Blend ML probability (0..1), technical score (-5..+5), and micro-momentum into (direction, confidence)."""
    tech_prob = 0.5 + (tech_score / 5.0) * 0.16
    blended_up = 0.58 * prob_up + 0.30 * tech_prob + 0.12 * (0.5 + extra_bias)
    blended_up = float(np.clip(blended_up, 0.05, 0.95))

    # Strict mode: allows WAIT when confidence or technical agreement is weak
    if mode == "strict":
        th = min(0.62, opt_threshold + 0.015)
        if blended_up >= th and tech_score >= 1:
            return "CALL", round(blended_up, 4)
        if blended_up <= (1.0 - th) and tech_score <= -1:
            return "PUT", round(1.0 - blended_up, 4)
        return "WAIT", round(float(max(blended_up, 1.0 - blended_up)), 4)

    # Default ("always" / "balanced" / "active"): ALWAYS return CALL or PUT
    if blended_up >= 0.5:
        return "CALL", round(blended_up, 4)
    return "PUT", round(1.0 - blended_up, 4)


def _find_optimal_threshold(valid_val: pd.DataFrame, y_val: pd.Series, probs_up: np.ndarray) -> float:
    """Tune confidence threshold on validation slice to minimize false signals."""
    best_th = 0.555
    best_score = -1e9
    tech_scores = [technical_confluence(row)["score"] for _, row in valid_val.iterrows()]
    y_arr = y_val.values

    for th in (0.535, 0.545, 0.555, 0.565, 0.575, 0.585, 0.595):
        wins = 0
        losses = 0
        for idx, p in enumerate(probs_up):
            direction, _ = _combine_signal(float(p), tech_scores[idx], mode="balanced", opt_threshold=th)
            if direction == "WAIT":
                continue
            won = (direction == "CALL" and y_arr[idx] == 1) or (direction == "PUT" and y_arr[idx] == 0)
            if won:
                wins += 1
            else:
                losses += 1
        total = wins + losses
        if total < 25:
            continue
        wr = wins / total
        # Reward winrate above 54.05% breakeven weighted by sqrt(trades) for statistical stability
        score = (wr - 0.5405) * np.sqrt(total)
        if score > best_score:
            best_score = score
            best_th = th
    return best_th


def _evaluate_predictions(
    valid_test: pd.DataFrame,
    y_test: pd.Series,
    probs_up: np.ndarray,
    payout_rate: float = DEFAULT_PAYOUT_RATE,
    stake: float = 10.0,
    opt_threshold: float = 0.555,
) -> dict[str, Any]:
    """Compute honest out-of-sample metrics and equity curve."""
    raw_preds = (probs_up >= 0.5).astype(int)
    raw_acc = float((raw_preds == y_test.values).mean()) if len(y_test) else 0.0

    wins = 0
    losses = 0
    balance = 1000.0
    equity_curve: list[dict[str, Any]] = [{"idx": 0, "balance": round(balance, 2)}]

    for idx, (_, row) in enumerate(valid_test.iterrows()):
        tech = technical_confluence(row)
        direction, _ = _combine_signal(float(probs_up[idx]), tech["score"], mode="balanced", opt_threshold=opt_threshold)
        if direction == "WAIT":
            continue
        actual_up = int(y_test.iloc[idx])
        won = (direction == "CALL" and actual_up == 1) or (direction == "PUT" and actual_up == 0)
        if won:
            wins += 1
            balance += stake * payout_rate
        else:
            losses += 1
            balance -= stake
        equity_curve.append({"idx": wins + losses, "balance": round(balance, 2)})

    total_trades = wins + losses
    winrate = (wins / total_trades) if total_trades > 0 else 0.0
    # Breakeven winrate for 85% payout is 1 / 1.85 = 54.05%
    breakeven = 1.0 / (1.0 + payout_rate)
    net_profit = balance - 1000.0

    return {
        "test_samples": int(len(y_test)),
        "raw_accuracy": round(raw_acc * 100, 2),
        "filtered_trades": int(total_trades),
        "wins": int(wins),
        "losses": int(losses),
        "winrate": round(winrate * 100, 2),
        "breakeven_winrate": round(breakeven * 100, 2),
        "payout_rate": round(payout_rate * 100, 1),
        "net_profit_demo": round(net_profit, 2),
        "equity_curve": equity_curve[-80:],
    }


async def train_model(
    timeframe: str = "1m",
    horizon: int = 3,
    pairs: list[str] | None = None,
    candles_per_pair: int = 4000,
) -> dict[str, Any]:
    """Fetch deep real historical candles across liquid pairs, train calibrated ML ensemble,
    tune threshold on validation slice, and evaluate honestly on untouched test slice.
    """
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    horizon = max(1, min(int(horizon), 10))

    train_pairs = pairs or [name for name, cfg in PAIRS.items() if cfg["market"] == "crypto"]

    x_train_list: list[pd.DataFrame] = []
    y_train_list: list[pd.Series] = []
    x_val_list: list[pd.DataFrame] = []
    y_val_list: list[pd.Series] = []
    x_test_list: list[pd.DataFrame] = []
    y_test_list: list[pd.Series] = []
    used_pairs: list[str] = []

    tf_binance = TIMEFRAMES[timeframe]["binance"]

    for pair in train_pairs:
        if pair not in PAIRS:
            continue
        try:
            if PAIRS[pair]["market"] == "crypto":
                df = await fetch_binance_deep(PAIRS[pair]["binance"], tf_binance, total_candles=candles_per_pair)
            else:
                df, _ = await fetch_candles(pair, timeframe=timeframe, limit=1000, use_cache=False)
            if len(df) < 300:
                continue
            valid, y = _prepare_dataset(df, horizon)
            n = len(valid)
            tr_end = int(n * 0.65)
            val_start = tr_end + horizon
            val_end = int(n * 0.80)
            te_start = val_end + horizon
            if tr_end < 120 or te_start >= n - 30:
                continue
            x_train_list.append(valid.iloc[:tr_end])
            y_train_list.append(y.iloc[:tr_end])
            x_val_list.append(valid.iloc[val_start:val_end])
            y_val_list.append(y.iloc[val_start:val_end])
            x_test_list.append(valid.iloc[te_start:])
            y_test_list.append(y.iloc[te_start:])
            used_pairs.append(pair)
        except Exception:
            continue

    if not x_train_list:
        raise RuntimeError("Could not fetch enough historical candles to train the model.")

    train_df = pd.concat(x_train_list, ignore_index=True)
    y_train = pd.concat(y_train_list, ignore_index=True)
    val_df = pd.concat(x_val_list, ignore_index=True)
    y_val = pd.concat(y_val_list, ignore_index=True)
    test_df = pd.concat(x_test_list, ignore_index=True)
    y_test = pd.concat(y_test_list, ignore_index=True)

    def _fit_and_eval() -> tuple[VotingClassifier, float, dict[str, Any]]:
        m = _build_estimator()
        m.fit(train_df[FEATURE_COLUMNS], y_train)
        if hasattr(m, "estimators_"):
            for est in m.estimators_:
                if hasattr(est, "n_jobs"):
                    est.n_jobs = 1
        vp = m.predict_proba(val_df[FEATURE_COLUMNS])[:, 1]
        th = _find_optimal_threshold(val_df, y_val, vp)
        tp = m.predict_proba(test_df[FEATURE_COLUMNS])[:, 1]
        met = _evaluate_predictions(test_df, y_test, tp, opt_threshold=th)
        return m, th, met

    model, opt_threshold, metrics = await asyncio.to_thread(_fit_and_eval)

    meta = {
        "timeframe": timeframe,
        "horizon": horizon,
        "trained_at": int(time.time()),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "used_pairs": used_pairs,
        "opt_threshold": opt_threshold,
        "metrics": metrics,
    }

    joblib.dump(model, _model_path(timeframe, horizon))
    _meta_path(timeframe, horizon).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    cache_key = f"{timeframe}_h{horizon}"
    _MODEL_CACHE[cache_key] = {"model": model, "meta": meta}
    return meta


def load_model(timeframe: str = "1m", horizon: int = 3) -> tuple[VotingClassifier | None, dict[str, Any] | None]:
    # Try exact (timeframe, horizon), then fallback to (timeframe, 3), then ("1m", 3) so ML works on all expirations
    candidates = [(timeframe, horizon)]
    if horizon != 3:
        candidates.append((timeframe, 3))
    if timeframe != "1m" or horizon != 3:
        candidates.append(("1m", 3))

    for tf_c, h_c in candidates:
        cache_key = f"{tf_c}_h{h_c}"
        if cache_key in _MODEL_CACHE:
            entry = _MODEL_CACHE[cache_key]
            return entry["model"], entry["meta"]

        mp = _model_path(tf_c, h_c)
        metap = _meta_path(tf_c, h_c)
        if mp.exists():
            model = joblib.load(mp)
            if hasattr(model, "estimators_"):
                for est in model.estimators_:
                    if hasattr(est, "n_jobs"):
                        est.n_jobs = 1
            meta = json.loads(metap.read_text(encoding="utf-8")) if metap.exists() else {}
            _MODEL_CACHE[cache_key] = {"model": model, "meta": meta}
            return model, meta

    return None, None


async def backtest_pair(pair: str, timeframe: str = "1m", horizon: int = 3) -> dict[str, Any]:
    """Run honest chronological out-of-sample backtest on a single pair."""
    df, source = await fetch_candles(pair, timeframe=timeframe, limit=800, use_cache=False)
    def _run_bt() -> dict[str, Any]:
        valid, y = _prepare_dataset(df, horizon)
        if len(valid) < 120:
            raise RuntimeError(f"Not enough candles for backtest on {pair} ({len(valid)} rows)")
        split_idx = int(len(valid) * 0.70)
        test_start = split_idx + horizon
        train_df, y_train = valid.iloc[:split_idx], y.iloc[:split_idx]
        test_df, y_test = valid.iloc[test_start:], y.iloc[test_start:]

        model, meta = load_model(timeframe, horizon)
        if model is None:
            model = _build_estimator()
            model.fit(train_df[FEATURE_COLUMNS], y_train)
        opt_th = float(meta.get("opt_threshold", 0.555)) if meta else 0.555
        probs_up = model.predict_proba(test_df[FEATURE_COLUMNS])[:, 1]
        metrics = _evaluate_predictions(test_df, y_test, probs_up, opt_threshold=opt_th)
        return {
            "pair": pair,
            "timeframe": timeframe,
            "horizon": horizon,
            "expiration_minutes": TIMEFRAMES[timeframe]["minutes"] * horizon,
            "source": source,
            "model_trained_at": meta.get("trained_at") if meta else None,
            "metrics": metrics,
        }

    return await asyncio.to_thread(_run_bt)


STRATEGIES: dict[str, str] = {
    "ai_pro": "🧠 AI + Pro",
    "turbo_scalp": "⚡ Турбо Скальп (5–30с)",
    "trend_sniper": "📈 Тренд Снайпер",
    "reversal_bb": "🔄 Отскок (BB + RSI)",
}


def _format_exp_label(exp_seconds: int) -> str:
    if exp_seconds < 60:
        return f"{exp_seconds} сек"
    mins = exp_seconds // 60
    return f"{mins} мин"


def _evaluate_strategy(
    strategy: str,
    feat_df: pd.DataFrame,
    latest_closed: pd.Series,
    prob_up: float,
    tech: dict[str, Any],
    trend_htf: str,
) -> tuple[float, int, list[dict[str, str]]]:
    """Compute (blended_prob_up, strategy_score, reasons_list) for the selected strategy."""
    rsi7 = float(latest_closed["rsi_7"])
    rsi14 = float(latest_closed["rsi_14"])
    bb_pct = float(latest_closed["bb_pct"])
    stoch_k = float(latest_closed["stoch_k"])
    stoch_d = float(latest_closed["stoch_d"])
    wick_imb = float(latest_closed["wick_imbalance"])
    consec = float(latest_closed["consec_dir"])
    ret1 = float(latest_closed["ret_1"])
    ema9 = float(latest_closed["ema9"])
    ema21 = float(latest_closed["ema21"])
    ema50 = float(latest_closed["ema50"])
    ema9_slope = float(latest_closed["ema9_slope"])
    macd_hist = float(latest_closed["macd_hist"])
    macd_delta = float(latest_closed["macd_hist_delta"])

    if strategy == "turbo_scalp":
        # Ultra-fast 5s–30s scalping: RSI(7), EMA5/13 micro-cross, exhaustion reversal, BB pierce, wick rejection
        close_s = feat_df["close"].astype(float)
        ema5 = float(close_s.ewm(span=5, adjust=False).mean().iloc[-2 if len(close_s) >= 2 else -1])
        ema13 = float(close_s.ewm(span=13, adjust=False).mean().iloc[-2 if len(close_s) >= 2 else -1])
        score = 0
        reasons: list[dict[str, str]] = []

        if ema5 > ema13 and ret1 >= 0:
            score += 1
            reasons.append({"name": "EMA 5/13", "bias": "CALL", "detail": "Быстрый микро-импульс вверх"})
        elif ema5 < ema13 and ret1 <= 0:
            score -= 1
            reasons.append({"name": "EMA 5/13", "bias": "PUT", "detail": "Быстрый микро-импульс вниз"})
        else:
            reasons.append({"name": "EMA 5/13", "bias": "NEUTRAL", "detail": "Смена микро-импульса"})

        if rsi7 <= 28:
            score += 1
            reasons.append({"name": f"RSI(7) {rsi7:.0f}", "bias": "CALL", "detail": "Перепроданность — резкий отскок вверх"})
        elif rsi7 >= 72:
            score -= 1
            reasons.append({"name": f"RSI(7) {rsi7:.0f}", "bias": "PUT", "detail": "Перекупленность — резкий откат вниз"})
        elif rsi7 > 53:
            score += 1
            reasons.append({"name": f"RSI(7) {rsi7:.0f}", "bias": "CALL", "detail": "Бычий турбо-импульс"})
        elif rsi7 < 47:
            score -= 1
            reasons.append({"name": f"RSI(7) {rsi7:.0f}", "bias": "PUT", "detail": "Медвежий турбо-импульс"})
        else:
            reasons.append({"name": f"RSI(7) {rsi7:.0f}", "bias": "NEUTRAL", "detail": "Нейтральная зона"})

        if consec <= -3:
            score += 1
            reasons.append({"name": "Истощение свечей", "bias": "CALL", "detail": f"{int(abs(consec))} красных подряд — вероятен откат вверх"})
        elif consec >= 3:
            score -= 1
            reasons.append({"name": "Истощение свечей", "bias": "PUT", "detail": f"{int(consec)} зелёных подряд — вероятен откат вниз"})
        else:
            reasons.append({"name": "Серия свечей", "bias": "NEUTRAL", "detail": "Нет перегрева серии"})

        if wick_imb >= 0.22:
            score += 1
            reasons.append({"name": "Пин-бар / Тени", "bias": "CALL", "detail": "Длинная нижняя тень — откуп покупателями"})
        elif wick_imb <= -0.22:
            score -= 1
            reasons.append({"name": "Пин-бар / Тени", "bias": "PUT", "detail": "Длинная верхняя тень — давление продавцов"})
        else:
            reasons.append({"name": "Пин-бар / Тени", "bias": "NEUTRAL", "detail": "Сбалансированное тело свечи"})

        if bb_pct <= 0.12:
            score += 1
            reasons.append({"name": "Bollinger Turbo", "bias": "CALL", "detail": "Пробой нижней границы канала"})
        elif bb_pct >= 0.88:
            score -= 1
            reasons.append({"name": "Bollinger Turbo", "bias": "PUT", "detail": "Пробой верхней границы канала"})
        else:
            reasons.append({"name": "Bollinger Turbo", "bias": "NEUTRAL", "detail": f"Внутри канала ({bb_pct*100:.0f}%)"})

        turbo_prob = 0.5 + (score / 5.0) * 0.24 + float(np.clip(wick_imb * 0.08, -0.06, 0.06))
        blended_up = float(np.clip(0.35 * prob_up + 0.65 * turbo_prob, 0.06, 0.94))
        return blended_up, score, reasons

    if strategy == "trend_sniper":
        # Strict trend-following pullback strategy
        score = 0
        reasons = []
        if ema9 > ema21 > ema50:
            score += 2
            reasons.append({"name": "Веер EMA 9/21/50", "bias": "CALL", "detail": "Чистый восходящий тренд"})
        elif ema9 < ema21 < ema50:
            score -= 2
            reasons.append({"name": "Веер EMA 9/21/50", "bias": "PUT", "detail": "Чистый нисходящий тренд"})
        elif ema9 > ema21:
            score += 1
            reasons.append({"name": "EMA 9/21", "bias": "CALL", "detail": "Локальный рост"})
        else:
            score -= 1
            reasons.append({"name": "EMA 9/21", "bias": "PUT", "detail": "Локальное снижение"})

        if trend_htf == "UP":
            score += 1
            reasons.append({"name": "Старший тренд", "bias": "CALL", "detail": "EMA50 > EMA200 — приоритет CALL"})
        elif trend_htf == "DOWN":
            score -= 1
            reasons.append({"name": "Старший тренд", "bias": "PUT", "detail": "EMA50 < EMA200 — приоритет PUT"})
        else:
            reasons.append({"name": "Старший тренд", "bias": "NEUTRAL", "detail": "Боковик на старшем ТФ"})

        if macd_hist > 0 and macd_delta >= 0:
            score += 1
            reasons.append({"name": "MACD Импульс", "bias": "CALL", "detail": "Ускорение бычьего тренда"})
        elif macd_hist < 0 and macd_delta <= 0:
            score -= 1
            reasons.append({"name": "MACD Импульс", "bias": "PUT", "detail": "Ускорение медвежьего тренда"})
        else:
            reasons.append({"name": "MACD Импульс", "bias": "NEUTRAL", "detail": "Коррекция внутри тренда"})

        if ema9_slope > 0:
            score += 1
            reasons.append({"name": "Наклон EMA9", "bias": "CALL", "detail": "Угол наклона вверх"})
        else:
            score -= 1
            reasons.append({"name": "Наклон EMA9", "bias": "PUT", "detail": "Угол наклона вниз"})

        score = max(-5, min(5, score))
        trend_prob = 0.5 + (score / 5.0) * 0.22
        blended_up = float(np.clip(0.45 * prob_up + 0.55 * trend_prob, 0.06, 0.94))
        return blended_up, score, reasons

    if strategy == "reversal_bb":
        # Channel bounce / mean-reversion strategy (Bollinger + RSI + Stochastic + Range position)
        score = 0
        reasons = []
        range_pos = float(latest_closed["range_pos_30"])

        if bb_pct <= 0.18:
            score += 2
            reasons.append({"name": "Bollinger %B", "bias": "CALL", "detail": "Цена у нижней границы — точка отскока вверх"})
        elif bb_pct >= 0.82:
            score -= 2
            reasons.append({"name": "Bollinger %B", "bias": "PUT", "detail": "Цена у верхней границы — точка отката вниз"})
        elif bb_pct < 0.45:
            score += 1
            reasons.append({"name": "Bollinger %B", "bias": "CALL", "detail": "Нижняя половина канала"})
        else:
            score -= 1
            reasons.append({"name": "Bollinger %B", "bias": "PUT", "detail": "Верхняя половина канала"})

        if rsi14 <= 35:
            score += 1
            reasons.append({"name": f"RSI(14) {rsi14:.1f}", "bias": "CALL", "detail": "Зона перепроданности"})
        elif rsi14 >= 65:
            score -= 1
            reasons.append({"name": f"RSI(14) {rsi14:.1f}", "bias": "PUT", "detail": "Зона перекупленности"})
        else:
            reasons.append({"name": f"RSI(14) {rsi14:.1f}", "bias": "NEUTRAL", "detail": "Середина диапазона"})

        if stoch_k < 30 and stoch_k >= stoch_d:
            score += 1
            reasons.append({"name": f"Stoch ({stoch_k:.0f})", "bias": "CALL", "detail": "Бычье пересечение внизу"})
        elif stoch_k > 70 and stoch_k <= stoch_d:
            score -= 1
            reasons.append({"name": f"Stoch ({stoch_k:.0f})", "bias": "PUT", "detail": "Медвежье пересечение вверху"})
        else:
            reasons.append({"name": f"Stoch ({stoch_k:.0f})", "bias": "NEUTRAL", "detail": "Ожидание экстремума"})

        if range_pos <= 0.20:
            score += 1
            reasons.append({"name": "Уровень поддержки", "bias": "CALL", "detail": "Тест 30-свечного минимума"})
        elif range_pos >= 0.80:
            score -= 1
            reasons.append({"name": "Уровень сопротивления", "bias": "PUT", "detail": "Тест 30-свечного максимума"})
        else:
            reasons.append({"name": "Диапазон 30 свеч", "bias": "NEUTRAL", "detail": f"Позиция {range_pos*100:.0f}%"})

        score = max(-5, min(5, score))
        rev_prob = 0.5 + (score / 5.0) * 0.22
        blended_up = float(np.clip(0.40 * prob_up + 0.60 * rev_prob, 0.06, 0.94))
        return blended_up, score, reasons

    # Default: "ai_pro" (ML ensemble + 5-indicator confluence + HTF + wick + RSI extreme)
    htf_bias = 0.08 if trend_htf == "UP" else (-0.08 if trend_htf == "DOWN" else 0.0)
    wick_bias = float(np.clip(wick_imb * 0.12, -0.10, 0.10))
    mr_bias = 0.12 if rsi14 <= 28 else (-0.12 if rsi14 >= 72 else 0.0)
    extra_bias = float(np.clip(htf_bias + wick_bias + mr_bias, -0.22, 0.22))
    tech_prob = 0.5 + (tech["score"] / 5.0) * 0.16
    blended_up = float(np.clip(0.58 * prob_up + 0.30 * tech_prob + 0.12 * (0.5 + extra_bias), 0.05, 0.95))
    return blended_up, tech["score"], tech["reasons"]


async def generate_signal(
    pair: str,
    timeframe: str = "1m",
    horizon: int = 3,
    mode: str = "always",
    fresh: bool = False,
    strategy: str = "ai_pro",
) -> dict[str, Any]:
    """Generate a live trading signal combining trained ML model + selected strategy."""
    if strategy not in STRATEGIES:
        strategy = "ai_pro"
    cache_key = (pair, timeframe, horizon, f"{mode}:{strategy}")
    now = time.time()
    if not fresh and cache_key in _SIGNAL_CACHE:
        ts, cached = _SIGNAL_CACHE[cache_key]
        if now - ts < _SIGNAL_CACHE_TTL:
            return cached

    df, source = await fetch_candles(pair, timeframe=timeframe, limit=220, use_cache=not fresh)

    def _infer() -> dict[str, Any]:
        feat_df = compute_indicators(df)
        closed_idx = -2 if len(feat_df) >= 2 else -1
        latest_closed = feat_df.iloc[closed_idx]
        live_row = feat_df.iloc[-1]
        tech = technical_confluence(latest_closed)

        model, meta = load_model(timeframe, horizon)
        if model is None:
            prob_up = 0.50
            ml_ready = False
        else:
            x_latest = feat_df[FEATURE_COLUMNS].iloc[[closed_idx]]
            prob_up = float(model.predict_proba(x_latest)[0, 1])
            ml_ready = True

        ema50 = float(latest_closed["ema50"])
        ema200 = float(latest_closed["ema200"])
        close_closed = float(latest_closed["close"])
        if ema50 > ema200 and close_closed >= ema50:
            trend_htf = "UP"
        elif ema50 < ema200 and close_closed <= ema50:
            trend_htf = "DOWN"
        else:
            trend_htf = "FLAT"

        blended_up, strat_score, strat_reasons = _evaluate_strategy(
            strategy=strategy,
            feat_df=feat_df,
            latest_closed=latest_closed,
            prob_up=prob_up,
            tech=tech,
            trend_htf=trend_htf,
        )

        opt_threshold = float(meta.get("opt_threshold", 0.555)) if meta else 0.555
        if mode == "strict":
            th = min(0.62, opt_threshold + 0.015)
            if blended_up >= th and strat_score >= 1:
                direction, confidence = "CALL", round(blended_up, 4)
            elif blended_up <= (1.0 - th) and strat_score <= -1:
                direction, confidence = "PUT", round(1.0 - blended_up, 4)
            else:
                direction, confidence = "WAIT", round(float(max(blended_up, 1.0 - blended_up)), 4)
        else:
            if blended_up >= 0.5:
                direction, confidence = "CALL", round(blended_up, 4)
            else:
                direction, confidence = "PUT", round(1.0 - blended_up, 4)

        # Support / resistance over last 30 candles
        recent_30 = feat_df.tail(30)
        decimals = PAIRS[pair]["decimals"]
        support = round(float(recent_30["low"].min()), decimals)
        resistance = round(float(recent_30["high"].max()), decimals)

        warning = ""
        wait_reason = ""
        tf_sec = int(TIMEFRAMES[timeframe]["seconds"])
        candle_age = int(time.time()) - int(live_row["time"])
        max_allowed_age = max(tf_sec * 3 + 180, 240)
        if candle_age > max_allowed_age:
            warning = "Котировки по этой паре сейчас устарели (рынок Forex закрыт в выходные)."
            if mode == "strict":
                wait_reason = "Рынок сейчас закрыт. Выбери OTC или Крипту 24/7."
                direction = "WAIT"
        elif tech["atr_pct"] < 0.002 and tf_sec >= 60:
            warning = "Низкая волатильность (флэт) — соблюдай риск-менеджмент."
            if mode == "strict" and direction != "WAIT" and confidence < 0.62:
                direction = "WAIT"
                wait_reason = "Слишком слабая волатильность (флэт) — лучше дождаться импульса."
        elif float(latest_closed["spike_ratio"]) > 3.5:
            warning = "Резкий импульс на последней свече — возможен откат."
            if mode == "strict":
                direction = "WAIT"
                wait_reason = "Резкий импульсный выброс на последней свече — опасно заходить на откате."

        if direction == "WAIT" and not wait_reason:
            wait_reason = "В строгом режиме сигнал отфильтрован. Переключи на «Всегда сигнал», чтобы получать вход всегда."

        if direction == "WAIT":
            signal_strength = "WAIT"
        elif confidence >= 0.59 and abs(strat_score) >= 2:
            signal_strength = "STRONG"
        elif confidence >= 0.535:
            signal_strength = "MEDIUM"
        else:
            signal_strength = "WEAK"

        bias_hint = "CALL" if prob_up >= 0.5 else "PUT"
        exp_seconds = tf_sec * horizon
        exp_minutes = max(1, round(exp_seconds / 60))
        exp_label = _format_exp_label(exp_seconds)

        return {
            "pair": pair,
            "market": PAIRS[pair]["market"],
            "timeframe": timeframe,
            "horizon": horizon,
            "strategy": strategy,
            "strategy_name": STRATEGIES[strategy],
            "expiration_seconds": exp_seconds,
            "expiration_minutes": exp_minutes,
            "expiration_label": exp_label,
            "source": source,
            "price": round(float(live_row["close"]), decimals),
            "candle_time": int(live_row["time"]),
            "direction": direction,
            "signal_strength": signal_strength,
            "bias_hint": bias_hint,
            "confidence": round(confidence * 100, 1),
            "ml_prob_up": round(prob_up * 100, 1),
            "ml_ready": ml_ready,
            "tech_score": strat_score,
            "tech_max": 5,
            "trend_htf": trend_htf,
            "support": support,
            "resistance": resistance,
            "indicators": strat_reasons,
            "metrics_snapshot": {
                "rsi_14": tech["rsi_14"],
                "bb_pct": tech["bb_pct"],
                "stoch_k": tech["stoch_k"],
                "atr_pct": tech["atr_pct"],
                "ema9": round(float(latest_closed["ema9"]), decimals),
                "ema21": round(float(latest_closed["ema21"]), decimals),
            },
            "warning": warning,
            "wait_reason": wait_reason,
            "model_winrate": meta.get("metrics", {}).get("winrate") if meta else None,
            "generated_at": int(time.time()),
        }

    async with _INFER_SEM:
        result = await asyncio.to_thread(_infer)
    _SIGNAL_CACHE[cache_key] = (time.time(), result)
    return result
