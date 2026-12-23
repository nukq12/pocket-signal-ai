from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import pandas as pd
import yfinance as yf

from .config import OTCHARTS_API_KEY, PAIRS, TIMEFRAMES, TWELVE_DATA_API_KEY
from .pocket_ws import po_client

# Simple in-memory TTL cache + persistent HTTP client for low-latency requests
_CACHE: dict[tuple[str, str, int], tuple[float, pd.DataFrame, str]] = {}
_CACHE_TTL_SECONDS = 15.0
_HTTP_CLIENT: httpx.AsyncClient | None = None

BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]


def _get_client() -> httpx.AsyncClient:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        _HTTP_CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(6.0, connect=3.0),
            limits=httpx.Limits(max_connections=30, max_keepalive_connections=15),
        )
    return _HTTP_CLIENT


async def _fetch_binance(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    limit = min(max(limit, 50), 1000)
    last_err: Exception | None = None
    client = _get_client()
    for url in BINANCE_ENDPOINTS:
        try:
            resp = await client.get(
                url,
                params={"symbol": symbol, "interval": interval, "limit": limit},
            )
            resp.raise_for_status()
            raw = resp.json()
            if not isinstance(raw, list) or len(raw) < 20:
                continue
            rows = [
                {
                    "time": int(k[0]) // 1000,
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                }
                for k in raw
            ]
            df = pd.DataFrame(rows)
            df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
            return df
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Binance API unavailable for {symbol}: {last_err}")


async def fetch_binance_deep(symbol: str, interval: str, total_candles: int = 4000) -> pd.DataFrame:
    """Paginate backwards on Binance klines to fetch thousands of real historical candles."""
    client = _get_client()
    all_rows: list[dict[str, float | int]] = []
    end_time: int | None = None
    batches = max(1, (total_candles + 999) // 1000)

    for _ in range(batches):
        params: dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": 1000}
        if end_time is not None:
            params["endTime"] = end_time
        batch_ok = False
        for url in BINANCE_ENDPOINTS:
            try:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                raw = resp.json()
                if not isinstance(raw, list) or len(raw) < 20:
                    continue
                for k in raw:
                    all_rows.append(
                        {
                            "time": int(k[0]) // 1000,
                            "open": float(k[1]),
                            "high": float(k[2]),
                            "low": float(k[3]),
                            "close": float(k[4]),
                            "volume": float(k[5]),
                        }
                    )
                end_time = int(raw[0][0]) - 1
                batch_ok = True
                break
            except Exception:
                continue
        if not batch_ok:
            break

    if not all_rows:
        raise RuntimeError(f"Could not fetch deep Binance history for {symbol}")
    df = pd.DataFrame(all_rows)
    df = df.sort_values("time").drop_duplicates("time").tail(total_candles).reset_index(drop=True)
    return df


async def _fetch_otcharts(symbol: str, tf_sec: int, limit: int, venue: str = "otc") -> pd.DataFrame:
    if not OTCHARTS_API_KEY:
        raise RuntimeError("OTCHARTS_API_KEY не задан в .env")
    limit = min(max(limit, 50), 1000)
    client = _get_client()
    resp = await client.get(
        "https://otcharts.com/v1/candles",
        headers={"Authorization": f"Bearer {OTCHARTS_API_KEY}"},
        params={"venue": venue, "symbol": symbol, "tf": tf_sec, "limit": limit},
    )
    try:
        data = resp.json()
    except Exception as exc:
        resp.raise_for_status()
        raise RuntimeError(f"OTCharts invalid response: {exc}") from exc

    if isinstance(data, dict) and data.get("error"):
        err_msg = str(data["error"])
        if "free API tier is paused" in err_msg:
            raise RuntimeError(
                "OTCharts временно приостановил бесплатный тариф API (нужен API Lite или возобновление free-тарифа на otcharts.com)."
            )
        raise RuntimeError(f"OTCharts API: {err_msg}")

    if resp.status_code >= 400:
        raise RuntimeError(f"OTCharts HTTP {resp.status_code}: {data}")

    raw_items = data.get("candles") if isinstance(data, dict) else data
    if raw_items is None and isinstance(data, dict):
        raw_items = data.get("data") or data.get("bars")
    if not isinstance(raw_items, list) or len(raw_items) < 20:
        raise RuntimeError(f"OTCharts вернул недостаточно свечей для {symbol}")

    rows: list[dict[str, float | int]] = []
    for item in raw_items:
        if isinstance(item, dict):
            raw_t = item.get("time", item.get("timestamp", item.get("t")))
            if isinstance(raw_t, str):
                ts = int(pd.Timestamp(raw_t, tz="UTC").timestamp())
            else:
                ts_num = int(raw_t)
                ts = ts_num // 1000 if ts_num > 10**12 else ts_num
            rows.append(
                {
                    "time": ts,
                    "open": float(item.get("open", item.get("o"))),
                    "high": float(item.get("high", item.get("h"))),
                    "low": float(item.get("low", item.get("l"))),
                    "close": float(item.get("close", item.get("c"))),
                    "volume": float(item.get("volume", item.get("v", 0.0)) or 0.0),
                }
            )
        elif isinstance(item, (list, tuple)) and len(item) >= 5:
            ts_num = int(item[0])
            ts = ts_num // 1000 if ts_num > 10**12 else ts_num
            rows.append(
                {
                    "time": ts,
                    "open": float(item[1]),
                    "high": float(item[2]),
                    "low": float(item[3]),
                    "close": float(item[4]),
                    "volume": float(item[5]) if len(item) > 5 else 0.0,
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return df


async def _fetch_twelve_data(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    if not TWELVE_DATA_API_KEY:
        raise RuntimeError("TWELVE_DATA_API_KEY not configured")
    limit = min(max(limit, 50), 1000)
    client = _get_client()
    resp = await client.get(
        "https://api.twelvedata.com/time_series",
        params={
            "symbol": symbol,
            "interval": interval,
            "outputsize": limit,
            "apikey": TWELVE_DATA_API_KEY,
            "format": "JSON",
        },
    )
    resp.raise_for_status()
    data = resp.json()
    if "values" not in data:
        raise RuntimeError(f"Twelve Data error: {data.get('message', data)}")
    rows = []
    for item in data["values"]:
        ts = int(pd.Timestamp(item["datetime"], tz="UTC").timestamp())
        rows.append(
            {
                "time": ts,
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "volume": float(item.get("volume", 0.0) or 0.0),
            }
        )
    df = pd.DataFrame(rows)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return df


def _fetch_yahoo_sync(ticker: str, interval: str, period: str, limit: int) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo Finance returned empty data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.empty:
        raise RuntimeError(f"Yahoo Finance data had no valid candles for {ticker}")
    idx = pd.to_datetime(df.index, utc=True)
    out = pd.DataFrame(
        {
            "time": (idx.astype("int64") // 10**9).astype(int),
            "open": df["Open"].astype(float).values,
            "high": df["High"].astype(float).values,
            "low": df["Low"].astype(float).values,
            "close": df["Close"].astype(float).values,
            "volume": df["Volume"].fillna(0.0).astype(float).values if "Volume" in df.columns else 0.0,
        }
    )
    out = out.sort_values("time").drop_duplicates("time").tail(limit).reset_index(drop=True)
    return out


def _resample_candles(df: pd.DataFrame, period_sec: int) -> pd.DataFrame:
    """Aggregate fine-grained (e.g. 1s) OHLCV candles into period_sec candles."""
    tmp = df.copy()
    tmp["bucket"] = (tmp["time"].astype(int) // period_sec) * period_sec
    agg = (
        tmp.groupby("bucket", as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .rename(columns={"bucket": "time"})
        .sort_values("time")
        .reset_index(drop=True)
    )
    return agg


async def fetch_candles(pair: str, timeframe: str = "1m", limit: int = 300, use_cache: bool = True) -> tuple[pd.DataFrame, str]:
    """Fetch OHLCV candles and return (DataFrame, source_name)."""
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Unknown timeframe: {timeframe}")

    tf_cfg = TIMEFRAMES[timeframe]

    # 1. Dynamic live Pocket Option asset (any currency, crypto, stock, commodity, index currently on PO)
    po_asset = po_client.resolve_asset(pair)
    if po_asset is not None and po_client.status()["authenticated"]:
        df = await po_client.fetch_candles(po_asset["symbol"], period_sec=tf_cfg["otcharts_tf"], limit=limit)
        mode_lbl = po_client.status()["mode"].upper()
        return df, f"Pocket Option WS ({mode_lbl} live)"

    if pair not in PAIRS:
        raise ValueError(f"Пара {pair} не найдена или сейчас закрыта на Pocket Option")

    pair_cfg = PAIRS[pair]

    cache_key = (pair, timeframe, limit)
    now = time.time()
    # Live Pocket Option WS candles update on every tick in memory — skip TTL cache for OTC
    if use_cache and pair_cfg["market"] != "otc" and cache_key in _CACHE:
        ts, cached_df, src = _CACHE[cache_key]
        if now - ts < _CACHE_TTL_SECONDS:
            return cached_df.copy(), src

    df: pd.DataFrame | None = None
    source = ""

    if pair_cfg["market"] == "otc":
        po_status = po_client.status()
        if po_status["configured"]:
            df = await po_client.fetch_candles(pair_cfg["otcharts"], period_sec=tf_cfg["otcharts_tf"], limit=limit)
            source = f"Pocket Option WS ({po_status['mode'].upper()} live)"
        elif OTCHARTS_API_KEY:
            df = await _fetch_otcharts(pair_cfg["otcharts"], tf_cfg["otcharts_tf"], limit, venue="otc")
            source = "OTCharts (OTC live)"
        else:
            raise RuntimeError(
                "Подключи Pocket Option Demo SSID (кнопка «🔌 PO SSID» вверху), чтобы получать бесплатные живые OTC-котировки."
            )
    elif pair_cfg["market"] == "crypto":
        try:
            resample_sec = tf_cfg.get("resample_sec")
            if resample_sec:
                # Fetch 1s candles from Binance (up to 1000) and resample to 5s / 15s / 30s
                need_1s = min(1000, max(limit * resample_sec, 600))
                raw_1s = await _fetch_binance(pair_cfg["binance"], "1s", need_1s)
                df = _resample_candles(raw_1s, int(resample_sec)).tail(limit).reset_index(drop=True)
                source = f"Binance (1s→{timeframe} live)"
            else:
                df = await _fetch_binance(pair_cfg["binance"], tf_cfg["binance"], limit)
                source = "Binance (live)"
        except Exception:
            df = await asyncio.to_thread(
                _fetch_yahoo_sync,
                pair_cfg["yahoo"],
                tf_cfg["yahoo"],
                tf_cfg["yahoo_period"],
                limit,
            )
            source = "Yahoo Finance"
    else:
        if TWELVE_DATA_API_KEY:
            try:
                df = await _fetch_twelve_data(pair_cfg["twelve"], tf_cfg["twelve"], limit)
                source = "Twelve Data (live)"
            except Exception:
                df = None
        if df is None:
            df = await asyncio.to_thread(
                _fetch_yahoo_sync,
                pair_cfg["yahoo"],
                tf_cfg["yahoo"],
                tf_cfg["yahoo_period"],
                limit,
            )
            source = "Yahoo Finance"

    _CACHE[cache_key] = (now, df.copy(), source)
    return df, source


async def fetch_latest_price(pair: str) -> tuple[float, int, str]:
    """Return (price, unix_timestamp, source)."""
    df, source = await fetch_candles(pair, timeframe="1m", limit=50, use_cache=False)
    last = df.iloc[-1]
    return float(last["close"]), int(last["time"]), source


def candles_to_json(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        records.append(
            {
                "time": int(row.time),
                "open": round(float(row.open), 6),
                "high": round(float(row.high), 6),
                "low": round(float(row.low), 6),
                "close": round(float(row.close), 6),
                "volume": round(float(row.volume), 4),
            }
        )
    return records
