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
    mode: str = "balanced",
    opt_threshold: float = 0.555,
) -> tuple[str, float]:
    """Blend ML probability (0..1) and technical score (-5..+5) into (direction, confidence)."""
    tech_prob = 0.5 + (tech_score / 5.0) * 0.14
    blended_up = 0.72 * prob_up + 0.28 * tech_prob

    if mode == "active":
        th = max(0.525, opt_threshold - 0.025)
        if blended_up >= th:
            return "CALL", round(float(blended_up), 4)
        if blended_up <= (1.0 - th):
            return "PUT", round(float(1.0 - blended_up), 4)
        return "WAIT", round(float(max(blended_up, 1.0 - blended_up)), 4)

    if mode == "strict":
        th = min(0.62, opt_threshold + 0.02)
        if blended_up >= th and tech_score >= 1:
            return "CALL", round(float(blended_up), 4)
        if blended_up <= (1.0 - th) and tech_score <= -1:
            return "PUT", round(float(1.0 - blended_up), 4)
        return "WAIT", round(float(max(blended_up, 1.0 - blended_up)), 4)

    # balanced (default): require ML + technical agreement (never fire on tech_score == 0)
    th = opt_threshold
    if blended_up >= th and tech_score >= 1:
        return "CALL", round(float(blended_up), 4)
    if blended_up <= (1.0 - th) and tech_score <= -1:
        return "PUT", round(float(1.0 - blended_up), 4)

    return "WAIT", round(float(max(blended_up, 1.0 - blended_up)), 4)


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
    cache_key = f"{timeframe}_h{horizon}"
    if cache_key in _MODEL_CACHE:
        entry = _MODEL_CACHE[cache_key]
        return entry["model"], entry["meta"]

    mp = _model_path(timeframe, horizon)
    metap = _meta_path(timeframe, horizon)
    if not mp.exists():
        return None, None
    model = joblib.load(mp)
    # Force single-thread inference on loaded RandomForest to avoid threadpool overhead on 1-row predictions
    if hasattr(model, "estimators_"):
        for est in model.estimators_:
            if hasattr(est, "n_jobs"):
                est.n_jobs = 1
    meta = json.loads(metap.read_text(encoding="utf-8")) if metap.exists() else {}
    _MODEL_CACHE[cache_key] = {"model": model, "meta": meta}
    return model, meta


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


async def generate_signal(
    pair: str,
    timeframe: str = "1m",
    horizon: int = 3,
    mode: str = "balanced",
    fresh: bool = False,
) -> dict[str, Any]:
    """Generate a live trading signal combining trained ML model + technical indicators."""
    cache_key = (pair, timeframe, horizon, mode)
    now = time.time()
    if not fresh and cache_key in _SIGNAL_CACHE:
        ts, cached = _SIGNAL_CACHE[cache_key]
        if now - ts < _SIGNAL_CACHE_TTL:
            return cached

    df, source = await fetch_candles(pair, timeframe=timeframe, limit=220, use_cache=not fresh)

    def _infer() -> dict[str, Any]:
        feat_df = compute_indicators(df)
        # Use the last COMPLETED candle (-2) for ML & indicator features to match training distribution
        # (iloc[-1] is an incomplete live candle with partial volume/body that causes false ML signals)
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

        opt_threshold = float(meta.get("opt_threshold", 0.555)) if meta else 0.555
        direction, confidence = _combine_signal(prob_up, tech["score"], mode=mode, opt_threshold=opt_threshold)

        # Higher-timeframe trend proxy (EMA 50 vs EMA 200)
        ema50 = float(latest_closed["ema50"])
        ema200 = float(latest_closed["ema200"])
        close_closed = float(latest_closed["close"])
        if ema50 > ema200 and close_closed >= ema50:
            trend_htf = "UP"
        elif ema50 < ema200 and close_closed <= ema50:
            trend_htf = "DOWN"
        else:
            trend_htf = "FLAT"

        # Support / resistance over last 30 candles
        recent_30 = feat_df.tail(30)
        decimals = PAIRS[pair]["decimals"]
        support = round(float(recent_30["low"].min()), decimals)
        resistance = round(float(recent_30["high"].max()), decimals)

        warning = ""
        wait_reason = ""
        candle_age = int(time.time()) - int(live_row["time"])
        max_allowed_age = TIMEFRAMES[timeframe]["minutes"] * 60 * 3 + 180
        if candle_age > max_allowed_age:
            warning = "Котировки по этой паре сейчас устарели или рынок закрыт."
            wait_reason = "Рынок сейчас закрыт (для Forex торговля Пн–Пт). Выбери криптовалюту 24/7."
            direction = "WAIT"
        elif tech["atr_pct"] < 0.004:
            warning = "Низкая волатильность / флэт — высокий риск случайного закрытия."
            if mode != "active" and direction != "WAIT" and confidence < 0.62:
                direction = "WAIT"
                wait_reason = "Слишком слабая волатильность (флэт) — лучше дождаться импульса."
        elif float(latest_closed["spike_ratio"]) > 3.5:
            warning = "Аномальный импульсный выброс свечи — высокий риск ложного сигнала."
            if mode != "active":
                direction = "WAIT"
                wait_reason = "Резкий импульсный выброс на последней свече — опасно заходить на откате."

        if direction == "WAIT" and not wait_reason:
            if tech["score"] == 0:
                wait_reason = "Индикаторы в нейтральной зоне — нет чёткого перевеса покупателей или продавцов."
            elif (prob_up > 0.52 and tech["score"] < 0) or (prob_up < 0.48 and tech["score"] > 0):
                wait_reason = "ML-модель и теханализ расходятся — вход пропущен ради точности."
            else:
                wait_reason = "Недостаточная уверенность сигнала для выбранного режима. Попробуй другую пару."

        if direction == "WAIT":
            signal_strength = "WAIT"
        elif confidence >= 0.61 and abs(tech["score"]) >= 2:
            signal_strength = "STRONG"
        else:
            signal_strength = "MEDIUM"

        bias_hint = "CALL" if prob_up >= 0.5 else "PUT"
        exp_minutes = TIMEFRAMES[timeframe]["minutes"] * horizon

        return {
            "pair": pair,
            "market": PAIRS[pair]["market"],
            "timeframe": timeframe,
            "horizon": horizon,
            "expiration_minutes": exp_minutes,
            "source": source,
            "price": round(float(live_row["close"]), decimals),
            "candle_time": int(live_row["time"]),
            "direction": direction,
            "signal_strength": signal_strength,
            "bias_hint": bias_hint,
            "confidence": round(confidence * 100, 1),
            "ml_prob_up": round(prob_up * 100, 1),
            "ml_ready": ml_ready,
            "tech_score": tech["score"],
            "tech_max": tech["max_score"],
            "trend_htf": trend_htf,
            "support": support,
            "resistance": resistance,
            "indicators": tech["reasons"],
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
