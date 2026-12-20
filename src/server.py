from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import PAIRS, STATIC_DIR, TIMEFRAMES
from .demo_journal import (
    create_demo_trade,
    get_trades_summary,
    init_db,
    reset_demo_trades,
    settle_expired_trades,
)
from .indicators import compute_indicators
from .market_data import candles_to_json, fetch_candles
from .ml_model import backtest_pair, generate_signal, load_model, train_model

app = FastAPI(title="Pocket Signal ML Mini App", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _warm_crypto_cache_loop() -> None:
    """Gently keep top crypto candles warm without saturating free-tier CPU."""
    top_pairs = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "DOGE/USD", "ADA/USD"]
    await asyncio.sleep(5)
    while True:
        for p in top_pairs:
            try:
                await fetch_candles(p, timeframe="1m", limit=220, use_cache=False)
            except Exception:
                pass
            await asyncio.sleep(2)
        await asyncio.sleep(25)


@app.on_event("startup")
async def _startup() -> None:
    init_db()
    asyncio.create_task(_warm_crypto_cache_loop())


class TrainRequest(BaseModel):
    timeframe: str = "1m"
    horizon: int = 3


class DemoTradeRequest(BaseModel):
    pair: str
    timeframe: str = "1m"
    direction: str
    entry_price: float
    expiration_minutes: int = 3
    stake: float = 10.0
    confidence: float = 0.0
    user_id: str = "web"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    _, meta = load_model("1m", 3)
    return {
        "ok": True,
        "model_ready": meta is not None,
        "winrate": meta.get("metrics", {}).get("winrate") if meta else None,
        "train_samples": meta.get("train_samples") if meta else None,
    }


@app.get("/api/pairs")
async def list_pairs() -> dict[str, Any]:
    return {
        "pairs": list(PAIRS.values()),
        "timeframes": list(TIMEFRAMES.keys()),
    }


@app.get("/api/candles")
async def api_candles(
    pair: str = Query("BTC/USD"),
    tf: str = Query("1m"),
    limit: int = Query(120, ge=40, le=500),
) -> dict[str, Any]:
    try:
        df, source = await fetch_candles(pair, timeframe=tf, limit=max(limit, 80))
        feat = compute_indicators(df).tail(limit)
        candles = candles_to_json(feat)
        ema9 = [
            {"time": int(r.time), "value": round(float(r.ema9), 6)}
            for r in feat.itertuples(index=False)
        ]
        ema21 = [
            {"time": int(r.time), "value": round(float(r.ema21), 6)}
            for r in feat.itertuples(index=False)
        ]
        return {
            "pair": pair,
            "timeframe": tf,
            "source": source,
            "candles": candles,
            "ema9": ema9,
            "ema21": ema21,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/signal")
async def api_signal(
    pair: str = Query("BTC/USD"),
    tf: str = Query("1m"),
    horizon: int = Query(3, ge=1, le=10),
    mode: str = Query("balanced"),
) -> dict[str, Any]:
    try:
        return await generate_signal(pair, timeframe=tf, horizon=horizon, mode=mode)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/scan")
async def api_scan(
    tf: str = Query("1m"),
    horizon: int = Query(3, ge=1, le=10),
    market: str = Query("all"),
    mode: str = Query("balanced"),
) -> dict[str, Any]:
    selected_pairs = [
        name
        for name, cfg in PAIRS.items()
        if market == "all" or cfg["market"] == market
    ]

    async def _one(p: str) -> dict[str, Any] | None:
        try:
            return await generate_signal(p, timeframe=tf, horizon=horizon, mode=mode)
        except Exception:
            return None

    results = await asyncio.gather(*[_one(p) for p in selected_pairs])
    valid = [r for r in results if r is not None]
    # Sort: CALL/PUT signals first by confidence descending, then WAIT
    valid.sort(key=lambda r: (0 if r["direction"] != "WAIT" else 1, -r["confidence"]))
    return {"timeframe": tf, "horizon": horizon, "results": valid}


@app.post("/api/train")
async def api_train(req: TrainRequest) -> dict[str, Any]:
    try:
        meta = await train_model(timeframe=req.timeframe, horizon=req.horizon, candles_per_pair=1500)
        return {"ok": True, "meta": meta}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/backtest")
async def api_backtest(
    pair: str = Query("BTC/USD"),
    tf: str = Query("1m"),
    horizon: int = Query(3, ge=1, le=10),
) -> dict[str, Any]:
    try:
        return await backtest_pair(pair, timeframe=tf, horizon=horizon)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/trades")
async def api_trades(user_id: str = Query("web")) -> dict[str, Any]:
    await settle_expired_trades(user_id=user_id)
    return get_trades_summary(user_id=user_id)


@app.post("/api/trades")
async def api_create_trade(req: DemoTradeRequest) -> dict[str, Any]:
    if req.pair not in PAIRS:
        raise HTTPException(status_code=400, detail="Unknown pair")
    if req.direction.upper() not in ("CALL", "PUT"):
        raise HTTPException(status_code=400, detail="Direction must be CALL or PUT")
    trade = create_demo_trade(
        pair=req.pair,
        timeframe=req.timeframe,
        direction=req.direction.upper(),
        entry_price=req.entry_price,
        expiration_minutes=req.expiration_minutes,
        stake=req.stake,
        confidence=req.confidence,
        user_id=req.user_id,
    )
    summary = get_trades_summary(user_id=req.user_id)
    return {"trade": trade, "summary": summary}


@app.post("/api/trades/reset")
async def api_reset_trades(user_id: str = Query("web")) -> dict[str, Any]:
    reset_demo_trades(user_id=user_id)
    return get_trades_summary(user_id=user_id)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
