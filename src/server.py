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
from .pocket_ws import po_client

app = FastAPI(title="Pocket Signal ML Mini App", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _startup() -> None:
    init_db()
    # Preload default & PO-native ML models once at startup so first scan is fast
    load_model("1m", 3)
    from .ml_model import load_po_calibration, load_po_model
    load_po_calibration()
    for _tf, _h in [("15s", 1), ("15s", 2), ("1m", 1), ("1m", 2), ("1m", 3), ("1m", 5)]:
        load_po_model(_tf, _h)
    # Connect to Pocket Option WebSocket if SSID was previously saved or set in .env
    await po_client.start_from_saved()


class SsidRequest(BaseModel):
    ssid: str


class DemoOrderRequest(BaseModel):
    pair: str
    direction: str
    amount: float = 10.0
    duration_seconds: int = 30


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
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"ok": True, "po": po_client.status()}


@app.get("/api/po/status")
async def api_po_status() -> dict[str, Any]:
    return po_client.status()


@app.post("/api/po/ssid")
async def api_po_ssid(req: SsidRequest) -> dict[str, Any]:
    try:
        st = await po_client.configure_ssid(req.ssid, persist=True, wait_auth_sec=12.0)
        return {"ok": st["authenticated"], "status": st}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/po/demo_order")
async def api_po_demo_order(req: DemoOrderRequest) -> dict[str, Any]:
    if req.direction.upper() not in ("CALL", "PUT"):
        raise HTTPException(status_code=400, detail="Direction must be CALL or PUT")
    try:
        return await po_client.open_demo_order(
            pair_or_symbol=req.pair,
            direction=req.direction.upper(),
            amount=req.amount,
            duration_seconds=req.duration_seconds,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/pairs")
async def list_pairs() -> dict[str, Any]:
    po_open = po_client.get_open_assets()
    if po_open:
        return {
            "pairs": po_open,
            "timeframes": list(TIMEFRAMES.keys()),
            "live_po_catalog": True,
        }
    return {
        "pairs": list(PAIRS.values()),
        "timeframes": list(TIMEFRAMES.keys()),
        "live_po_catalog": False,
    }


@app.get("/api/candles")
async def api_candles(
    pair: str = Query("BTC/USD"),
    tf: str = Query("1m"),
    limit: int = Query(120, ge=40, le=500),
) -> dict[str, Any]:
    try:
        df, source = await fetch_candles(pair, timeframe=tf, limit=max(limit, 80))
        close = df["close"].astype(float)
        df = df.copy()
        df["ema9"] = close.ewm(span=9, adjust=False).mean()
        df["ema21"] = close.ewm(span=21, adjust=False).mean()
        feat = df.tail(limit)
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
    mode: str = Query("always"),
    strategy: str = Query("ai_pro"),
    fresh: bool = Query(False),
) -> dict[str, Any]:
    try:
        return await generate_signal(pair, timeframe=tf, horizon=horizon, mode=mode, fresh=fresh, strategy=strategy)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_EXOTIC_CURRENCIES = {
    "QAR", "BDT", "PKR", "SYP", "EGP", "IDR", "THB", "VND", "PHP",
    "INR", "NGN", "ARS", "COP", "CLP", "MAD", "JOD", "OMR", "LBP",
    "DZD", "TND", "BHD", "YER", "UAH", "KES", "TZS", "IRR", "MYR",
    "AED", "SAR", "CNH", "CNY", "RUB", "BRL", "HUF", "TRY", "ZAR",
    "MXN", "SGD", "NOK",
}


def _is_clean_liquid_po_asset(a: dict[str, Any], tf: str, horizon: int = 3) -> bool:
    """Select only high-payout clean liquid PO assets matching empirically validated model classes."""
    cat = str(a.get("category", "")).lower()
    name = str(a.get("name", ""))
    payout = int(a.get("payout") or 0)
    if payout < 65:
        return False

    if cat in ("commodity", "index"):
        return True

    if cat == "cryptocurrency":
        # Crypto OTC & Spot have validated edge on 1m+ (especially 3m)
        return tf in ("1m", "3m", "5m", "15m")

    if cat == "stock":
        # Stocks OTC achieved validated 58.5-60.7% OOS edge on 5m (1m x 5)
        return tf == "1m" and horizon == 5

    if cat == "currency":
        # Skip illiquid exotic pairs; only G10 FX allowed
        for code in _EXOTIC_CURRENCIES:
            if code in name:
                return False
        # Prefer 1m (15s x 4) over sub-minute 15s/30s noise on FX OTC
        return tf in ("15s", "1m", "5m")

    return False


@app.get("/api/scan")
async def api_scan(
    tf: str = Query("1m"),
    horizon: int = Query(3, ge=1, le=10),
    market: str = Query("all"),
    mode: str = Query("always"),
    strategy: str = Query("ai_pro"),
    fresh: bool = Query(False),
) -> dict[str, Any]:
    po_open = po_client.get_open_assets()
    if po_open:
        if market == "all":
            filtered = [a for a in po_open if _is_clean_liquid_po_asset(a, tf, horizon)]
            # Prioritize empirically strongest edge classes (commodities, crypto, stocks) then top FX
            priority = {"commodity": 0, "index": 0, "cryptocurrency": 1, "stock": 2, "currency": 3}
            filtered.sort(key=lambda a: (priority.get(str(a.get("category", "")).lower(), 4), -(a.get("payout") or 0)))
        else:
            filtered = [
                a for a in po_open
                if a["market"] == market
                or (market == "otc" and a.get("is_otc"))
                or (market == "forex" and a["market"] == "currency")
            ]
        selected_pairs = [a["name"] for a in filtered[:38]]
    else:
        selected_pairs = [
            name
            for name, cfg in PAIRS.items()
            if market == "all" or cfg["market"] == market
        ]

    async def _one(p: str) -> dict[str, Any] | None:
        try:
            return await generate_signal(p, timeframe=tf, horizon=horizon, mode=mode, fresh=fresh, strategy=strategy)
        except Exception:
            return None

    results = await asyncio.gather(*[_one(p) for p in selected_pairs])
    valid = [r for r in results if r is not None]
    # Sort: verified CALL/PUT signals first by expected value (EV) and confidence descending, then WAIT
    valid.sort(
        key=lambda r: (
            0 if r["direction"] != "WAIT" else 1,
            0 if r.get("edge_verified") else 1,
            -(r.get("ev_pct") or 0.0),
            -r["confidence"],
        )
    )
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
    if req.pair not in PAIRS and po_client.resolve_asset(req.pair) is None:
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
