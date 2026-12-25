from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import websockets

from .config import DATA_DIR, POCKET_OPTION_SSID

logger = logging.getLogger("pocket_ws")

SESSION_FILE: Path = DATA_DIR / "po_session.json"

DEMO_SERVERS: list[tuple[str, str]] = [
    ("wss://demo-api-eu.po.market/socket.io/?EIO=4&transport=websocket", "https://p.finance"),
    ("wss://demo-api-eu.po.market/socket.io/?EIO=4&transport=websocket", "https://pocketoption.com"),
    ("wss://try-demo-eu.po.market/socket.io/?EIO=4&transport=websocket", "https://p.finance"),
]

REAL_SERVERS: list[tuple[str, str]] = [
    ("wss://api-eu.po.market/socket.io/?EIO=4&transport=websocket", "https://p.finance"),
    ("wss://api-l.po.market/socket.io/?EIO=4&transport=websocket", "https://p.finance"),
    ("wss://api-fr.po.market/socket.io/?EIO=4&transport=websocket", "https://p.finance"),
    ("wss://api-eu.po.market/socket.io/?EIO=4&transport=websocket", "https://pocketoption.com"),
]


def parse_ssid(raw: str) -> tuple[dict[str, Any], str]:
    """Parse a Pocket Option SSID string into (auth_payload_dict, mode 'demo'|'real').

    Accepts:
      - Full Socket.IO frame: 42["auth",{"session":"...","isDemo":1,...}]
      - Full p.finance frame: 42["auth",{"sessionToken":"...","uid":"...",...}]
      - Raw JSON object: {"session":"...","isDemo":1,...}
    """
    s = (raw or "").strip()
    if not s:
        raise ValueError("SSID пустой")

    # Strip surrounding quotes if pasted with them
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1].strip()

    # Strip trailing Chrome DevTools timestamp (e.g. "\t1798048421.535752") if copied from Messages table
    if s.startswith("42["):
        end_idx = s.rfind("]")
        if end_idx != -1:
            s = s[: end_idx + 1].strip()

    payload: dict[str, Any] | None = None

    # Case 1: starts with 42["auth", {...}]
    m = re.match(r'^42\s*\[\s*"auth"\s*,\s*(\{.*\})\s*\]$', s, re.DOTALL)
    if m:
        payload = json.loads(m.group(1))
    elif s.startswith("{") and s.endswith("}"):
        payload = json.loads(s)
    elif s.startswith("[") and s.endswith("]"):
        arr = json.loads(s)
        if isinstance(arr, list) and len(arr) >= 2 and arr[0] == "auth" and isinstance(arr[1], dict):
            payload = arr[1]

    if not isinstance(payload, dict):
        raise ValueError(
            'Неверный формат SSID. Вставь полную строку из DevTools, начинающуюся с 42["auth",{...}]'
        )

    if not payload.get("session") and not payload.get("sessionToken"):
        raise ValueError("В SSID не найдено поле session или sessionToken")

    # Detect demo vs real
    is_demo_val = payload.get("isDemo")
    current_url = str(payload.get("currentUrl", "")).lower()
    if is_demo_val in (1, "1", True) or "demo" in current_url:
        mode = "demo"
    elif is_demo_val in (0, "0", False):
        mode = "real"
    else:
        mode = "demo"

    return payload, mode


def load_saved_ssid() -> str:
    if SESSION_FILE.exists():
        try:
            data = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("ssid"):
                return str(data["ssid"]).strip()
        except Exception:
            pass
    return POCKET_OPTION_SSID


def save_ssid(raw_ssid: str) -> None:
    SESSION_FILE.write_text(
        json.dumps({"ssid": raw_ssid.strip(), "updated_at": int(time.time())}, indent=2),
        encoding="utf-8",
    )


class PocketOptionQuoteClient:
    """Read-only async Engine.IO v4 / Socket.IO WebSocket client for Pocket Option quotes & candles."""

    def __init__(self) -> None:
        self._raw_ssid: str = ""
        self._auth_payload: dict[str, Any] | None = None
        self._mode: str = "demo"

        self._ws: Any = None
        self._runner_task: asyncio.Task[None] | None = None
        self._ping_task: asyncio.Task[None] | None = None
        self._connected: bool = False
        self._authenticated: bool = False
        self._last_error: str = ""
        self._server_url: str = ""

        self._auth_event = asyncio.Event()
        self._history_events: dict[tuple[str, int], asyncio.Event] = {}

        # (symbol, period_sec) -> dict[open_time_int, {time, open, high, low, close, volume}]
        self._candles: dict[tuple[str, int], dict[int, dict[str, float | int]]] = {}
        # symbol -> latest (ts, price)
        self._last_ticks: dict[str, tuple[float, float]] = {}
        self._subscribed: dict[str, int] = {}
        self._pending_binary_event: str | None = None
        self._send_lock = asyncio.Lock()
        # Pocket Option servers often use UTC+2 (+7200s) timestamps; auto-learned from live ticks
        self._server_time_offset: int = 7200
        # Live asset catalog received from Pocket Option `updateAssets`
        self._assets: list[dict[str, Any]] = []
        self._assets_by_name: dict[str, dict[str, Any]] = {}
        self._assets_by_symbol: dict[str, dict[str, Any]] = {}
        # Demo balance & pending order tracking
        self._balance: float | None = None
        self._req_counter: int = 0
        self._pending_orders: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._oldest_order_fut: asyncio.Future[dict[str, Any]] | None = None
        self._closed_deals: list[dict[str, Any]] = []
        self._seen_deal_ids: set[str] = set()

    def status(self) -> dict[str, Any]:
        open_cnt = sum(1 for a in self._assets if a.get("is_open"))
        return {
            "configured": bool(self._auth_payload),
            "connected": self._connected,
            "authenticated": self._authenticated,
            "mode": self._mode,
            "balance": self._balance,
            "server": self._server_url,
            "error": self._last_error,
            "symbols_cached": len({sym for sym, _ in self._candles.keys()}),
            "open_assets": open_cnt,
            "recent_deals": self._closed_deals[:6],
        }

    def get_open_assets(self) -> list[dict[str, Any]]:
        """Return currently open Pocket Option assets sorted by payout descending."""
        open_list = [a for a in self._assets if a.get("is_open") and (a.get("payout") or 0) > 0]
        open_list.sort(key=lambda a: (-(a.get("payout") or 0), a["name"]))
        return open_list

    def resolve_asset(self, pair_or_symbol: str) -> dict[str, Any] | None:
        return self._assets_by_name.get(pair_or_symbol) or self._assets_by_symbol.get(pair_or_symbol)

    async def start_from_saved(self) -> None:
        raw = load_saved_ssid()
        if not raw:
            return
        try:
            await self.configure_ssid(raw, persist=False, wait_auth_sec=0.0)
        except Exception as exc:
            self._last_error = str(exc)
            logger.warning("Saved Pocket Option SSID failed to parse: %s", exc)

    async def configure_ssid(self, raw_ssid: str, persist: bool = True, wait_auth_sec: float = 12.0) -> dict[str, Any]:
        payload, mode = parse_ssid(raw_ssid)
        await self.stop()

        self._raw_ssid = raw_ssid.strip()
        self._auth_payload = payload
        self._mode = mode
        self._last_error = ""
        self._authenticated = False
        self._connected = False
        self._auth_event.clear()

        if persist:
            save_ssid(self._raw_ssid)

        self._runner_task = asyncio.create_task(self._connection_loop())

        if wait_auth_sec > 0:
            try:
                await asyncio.wait_for(self._auth_event.wait(), timeout=wait_auth_sec)
            except asyncio.TimeoutError:
                if not self._last_error:
                    self._last_error = "Таймаут авторизации Pocket Option. Проверь, что SSID свежий."
        return self.status()

    async def stop(self) -> None:
        for task in (self._ping_task, self._runner_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
        self._ping_task = None
        self._runner_task = None
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        self._connected = False
        self._authenticated = False

    async def _send_raw(self, text: str) -> None:
        ws = self._ws
        if ws is None:
            return
        async with self._send_lock:
            try:
                await ws.send(text)
            except Exception:
                pass

    async def _emit(self, event: str, data: Any = None) -> None:
        if data is None:
            frame = f'42["{event}"]'
        else:
            frame = "42" + json.dumps([event, data], separators=(",", ":"))
        await self._send_raw(frame)

    async def _ping_loop(self) -> None:
        while self._connected:
            await asyncio.sleep(20)
            await self._send_raw("3")
            if self._authenticated:
                await self._emit("ps")

    async def _connection_loop(self) -> None:
        servers = DEMO_SERVERS if self._mode == "demo" else REAL_SERVERS
        idx = 0
        backoff = 1.5

        while self._auth_payload is not None:
            url, origin = servers[idx % len(servers)]
            idx += 1
            self._server_url = url
            self._pending_binary_event = None

            try:
                headers = {
                    "Origin": origin,
                    "User-Agent": (
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                    ),
                }
                connect_kwargs: dict[str, Any] = {
                    "open_timeout": 10,
                    "ping_interval": None,
                    "max_size": 10 * 1024 * 1024,
                }
                try:
                    ws_ctx = websockets.connect(url, additional_headers=headers, **connect_kwargs)
                except TypeError:
                    ws_ctx = websockets.connect(url, extra_headers=headers, **connect_kwargs)

                async with ws_ctx as ws:
                    self._ws = ws
                    self._connected = True
                    self._authenticated = False
                    self._ping_task = asyncio.create_task(self._ping_loop())
                    logger.info("Connected to Pocket Option WS: %s (%s)", url, self._mode)

                    async for message in ws:
                        await self._handle_message(message)

                    # Connection closed cleanly
                    if not self._authenticated and not self._last_error:
                        self._last_error = "Брокер закрыл соединение после авторизации — возможно, SSID истёк."
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = f"Ошибка соединения: {exc}"
                logger.warning("Pocket Option WS error (%s): %s", url, exc)
            finally:
                self._connected = False
                self._authenticated = False
                self._ws = None
                if self._ping_task and not self._ping_task.done():
                    self._ping_task.cancel()
                    try:
                        await self._ping_task
                    except Exception:
                        pass
                    self._ping_task = None

            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.5, 15.0)

    async def _handle_message(self, message: str | bytes) -> None:
        if isinstance(message, bytes):
            event_name = self._pending_binary_event
            self._pending_binary_event = None
            if event_name:
                try:
                    payload = json.loads(message.decode("utf-8"))
                    await self._dispatch_event(event_name, payload)
                except Exception as exc:
                    logger.debug("Binary frame decode error for %s: %s", event_name, exc)
            return

        if not message:
            return

        # Engine.IO open
        if message.startswith("0"):
            await self._send_raw("40")
            return

        # Engine.IO ping -> pong
        if message == "2":
            await self._send_raw("3")
            return

        # Socket.IO namespace connect ack -> send auth
        if message.startswith("40"):
            if self._auth_payload:
                await self._emit("auth", self._auth_payload)
            return

        # Socket.IO binary event header: 451-["eventName",{"_placeholder":true,"num":0}]
        if message.startswith("45"):
            dash_idx = message.find("-")
            if dash_idx != -1:
                try:
                    arr = json.loads(message[dash_idx + 1 :])
                    if isinstance(arr, list) and arr:
                        self._pending_binary_event = str(arr[0])
                except Exception:
                    self._pending_binary_event = None
            return

        # Standard Socket.IO event: 42["eventName", payload]
        if message.startswith("42"):
            try:
                arr = json.loads(message[2:])
                if isinstance(arr, list) and arr:
                    event_name = str(arr[0])
                    payload = arr[1] if len(arr) > 1 else None
                    await self._dispatch_event(event_name, payload)
            except Exception as exc:
                logger.debug("Event parse error: %s", exc)

    async def _mark_authenticated(self) -> None:
        if self._authenticated:
            return
        self._authenticated = True
        self._last_error = ""
        self._auth_event.set()
        logger.info("Pocket Option WS authenticated (%s)!", self._mode)
        await self._emit("ps")
        for sym, period in list(self._subscribed.items()):
            await self._emit("subfor", sym)
            await self._emit("changeSymbol", {"asset": sym, "period": period})

    async def _dispatch_event(self, event: str, payload: Any) -> None:
        if event in ("successauth", "auth/success"):
            await self._mark_authenticated()
            return

        if event in ("updateBalance", "successupdateBalance"):
            await self._mark_authenticated()
            if isinstance(payload, dict) and "balance" in payload:
                try:
                    self._balance = round(float(payload["balance"]), 2)
                except Exception:
                    pass
            return

        if event == "successopenOrder" and isinstance(payload, dict):
            req_id = payload.get("requestId")
            fut = self._pending_orders.pop(int(req_id), None) if req_id is not None else self._oldest_order_fut
            if fut and not fut.done():
                fut.set_result(payload)
            self._oldest_order_fut = None
            return

        if event == "failopenOrder":
            err_msg = "Брокер отклонил сделку"
            req_id = None
            if isinstance(payload, dict):
                req_id = payload.get("requestId")
                err_msg = str(payload.get("error") or payload.get("message") or payload.get("reason") or err_msg)
            elif isinstance(payload, str):
                err_msg = payload
            fut = self._pending_orders.pop(int(req_id), None) if req_id is not None else self._oldest_order_fut
            if fut and not fut.done():
                fut.set_exception(RuntimeError(err_msg))
            self._oldest_order_fut = None
            return

        if event in ("auth/error", "NotAuthorized"):
            self._last_error = f"Брокер отклонил SSID ({event}). Скопируй свежий SSID из браузера."
            self._authenticated = False
            self._auth_event.set()
            return

        if event == "sid" and not self._authenticated and self._auth_payload:
            await self._emit("auth", self._auth_payload)
            return

        if event in ("successcloseOrder", "updateClosedDeals"):
            deals = payload if isinstance(payload, list) else (payload.get("deals") if isinstance(payload, dict) else [])
            if isinstance(deals, list):
                for d in deals:
                    if not isinstance(d, dict):
                        continue
                    did = str(d.get("id") or "")
                    if not did or did in self._seen_deal_ids:
                        continue
                    self._seen_deal_ids.add(did)
                    try:
                        profit = float(d.get("profit", 0.0))
                        amount = float(d.get("amount", 0.0))
                        self._closed_deals.insert(
                            0,
                            {
                                "id": did,
                                "asset": str(d.get("asset") or ""),
                                "profit": round(profit, 2),
                                "amount": round(amount, 2),
                                "won": profit > 0,
                            },
                        )
                    except Exception:
                        continue
                self._closed_deals = self._closed_deals[:20]
            return

        if event == "updateAssets" and isinstance(payload, list):
            self._ingest_assets(payload)
            return

        if event == "updateStream" and isinstance(payload, list):
            for entry in payload:
                if isinstance(entry, list) and len(entry) >= 3:
                    try:
                        sym = str(entry[0])
                        ts = float(entry[1])
                        price = float(entry[2])
                        self._ingest_tick(sym, ts, price)
                    except Exception:
                        continue
            return

        if event in ("updateHistoryNew", "updateHistoryNewFast", "loadHistoryPeriod", "loadHistoryPeriodFast") and isinstance(payload, dict):
            self._ingest_history(payload)
            return

    def _ingest_assets(self, payload: list[Any]) -> None:
        parsed: list[dict[str, Any]] = []
        by_name: dict[str, dict[str, Any]] = {}
        by_sym: dict[str, dict[str, Any]] = {}

        for entry in payload:
            if not isinstance(entry, list) or len(entry) < 6:
                continue
            try:
                symbol = str(entry[1])
                name = str(entry[2] or symbol)
                raw_cat = str(entry[3] or "currency").lower()
                decimals = int(entry[4]) if isinstance(entry[4], (int, float)) else 5
                payout = int(entry[5]) if isinstance(entry[5], (int, float)) else 0
                open_flag = True
                for v in entry[12:]:
                    if isinstance(v, bool):
                        open_flag = v
                        break

                if "crypto" in raw_cat:
                    market = "crypto"
                elif raw_cat == "currency":
                    market = "currency"
                elif raw_cat in ("commodity", "stock", "index"):
                    market = "other"
                else:
                    market = "other"

                is_otc = symbol.lower().endswith("_otc") or "otc" in name.lower()
                item = {
                    "name": name,
                    "symbol": symbol,
                    "market": market,
                    "category": raw_cat,
                    "is_otc": is_otc,
                    "payout": payout,
                    "is_open": open_flag,
                    "decimals": max(1, min(decimals, 6)),
                    "source": "pocket_option",
                }
                parsed.append(item)
                by_name[name] = item
                by_sym[symbol] = item
            except Exception:
                continue

        if parsed:
            self._assets = parsed
            self._assets_by_name = by_name
            self._assets_by_symbol = by_sym
            logger.info(
                "Loaded %d Pocket Option assets (%d currently open)",
                len(parsed),
                sum(1 for a in parsed if a["is_open"]),
            )

    def _learn_offset(self, broker_ts: float) -> None:
        raw = broker_ts - time.time()
        if abs(raw) > 86400:
            return
        snapped = int(round(raw / 1800.0) * 1800)
        if snapped != self._server_time_offset:
            self._server_time_offset = snapped
            logger.info("Learned Pocket Option server time offset: %+ds", snapped)

    def _ingest_tick(self, symbol: str, ts: float, price: float) -> None:
        if ts > 10**12:
            ts = ts / 1000.0
        self._learn_offset(ts)
        utc_ts = ts - self._server_time_offset
        self._last_ticks[symbol] = (utc_ts, price)

        # Update any cached candle series for this symbol
        for (sym, period), bucket_map in self._candles.items():
            if sym != symbol:
                continue
            bucket = int(utc_ts // period) * period
            c = bucket_map.get(bucket)
            if c is None:
                bucket_map[bucket] = {
                    "time": bucket,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": 1.0,
                }
            else:
                c["high"] = max(float(c["high"]), price)
                c["low"] = min(float(c["low"]), price)
                c["close"] = price
                c["volume"] = float(c["volume"]) + 1.0

    def _ingest_history(self, payload: dict[str, Any]) -> None:
        symbol = payload.get("asset")
        if not symbol:
            return
        symbol = str(symbol)
        period = int(payload.get("period") or self._subscribed.get(symbol) or 60)
        key = (symbol, period)
        bucket_map = self._candles.setdefault(key, {})

        # 1. Explicit OHLC candles array if present: [[time, open, close, high, low], ...]
        raw_candles = payload.get("candles")
        if isinstance(raw_candles, list):
            for row in raw_candles:
                if isinstance(row, list) and len(row) >= 5:
                    try:
                        ts = int(float(row[0]))
                        if ts > 10**12:
                            ts //= 1000
                        utc_ts = ts - self._server_time_offset
                        o, p2, p3, p4 = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                        c_val = p2
                        h_val = max(o, c_val, p3, p4)
                        l_val = min(o, c_val, p3, p4)
                        bucket = (utc_ts // period) * period
                        bucket_map[bucket] = {
                            "time": bucket,
                            "open": o,
                            "high": h_val,
                            "low": l_val,
                            "close": c_val,
                            "volume": 1.0,
                        }
                    except Exception:
                        continue

        # 2. FastHistory / loadHistoryPeriodFast OHLCV dicts in `data` or tick history in `history`
        raw_hist = payload.get("data") if isinstance(payload.get("data"), list) else payload.get("history")
        if isinstance(raw_hist, list):
            ticks: list[tuple[float, float]] = []
            for entry in raw_hist:
                if isinstance(entry, dict) and "time" in entry:
                    try:
                        ts = float(entry["time"])
                        if ts > 10**12:
                            ts /= 1000.0
                        utc_ts = int(ts) - self._server_time_offset
                        if "open" in entry and "close" in entry:
                            o = float(entry["open"])
                            c_val = float(entry["close"])
                            h_val = float(entry.get("high", max(o, c_val)))
                            l_val = float(entry.get("low", min(o, c_val)))
                            vol = float(entry.get("volume", 1.0) or 1.0)
                            bucket = (utc_ts // period) * period
                            bucket_map[bucket] = {
                                "time": bucket,
                                "open": o,
                                "high": max(o, c_val, h_val),
                                "low": min(o, c_val, l_val),
                                "close": c_val,
                                "volume": vol,
                            }
                        else:
                            price = float(entry.get("price", entry.get("close")))
                            ticks.append((ts, price))
                    except Exception:
                        continue
                elif isinstance(entry, list) and len(entry) >= 2:
                    try:
                        ts = float(entry[0])
                        if ts > 10**12:
                            ts /= 1000.0
                        ticks.append((ts, float(entry[1])))
                    except Exception:
                        continue
            if ticks:
                ticks.sort(key=lambda x: x[0])
                self._learn_offset(ticks[-1][0])
                for ts, price in ticks:
                    utc_ts = ts - self._server_time_offset
                    bucket = int(utc_ts // period) * period
                    c = bucket_map.get(bucket)
                    if c is None:
                        bucket_map[bucket] = {
                            "time": bucket,
                            "open": price,
                            "high": price,
                            "low": price,
                            "close": price,
                            "volume": 1.0,
                        }
                    else:
                        c["high"] = max(float(c["high"]), price)
                        c["low"] = min(float(c["low"]), price)
                        c["close"] = price
                        c["volume"] = float(c["volume"]) + 1.0
                self._last_ticks[symbol] = (ticks[-1][0] - self._server_time_offset, ticks[-1][1])

        # Trim to most recent 600 candles
        if len(bucket_map) > 600:
            for old_k in sorted(bucket_map.keys())[:-600]:
                del bucket_map[old_k]

        if len(bucket_map) >= 20:
            ev = self._history_events.get(key)
            if ev:
                ev.set()

    async def fetch_candles(self, symbol: str, period_sec: int = 60, limit: int = 200) -> pd.DataFrame:
        if not self._auth_payload:
            raise RuntimeError(
                "Pocket Option SSID не подключён. Нажми «🔌 PO SSID» вверху сайта и вставь Demo SSID."
            )

        if not self._authenticated:
            try:
                await asyncio.wait_for(self._auth_event.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                pass
            if not self._authenticated:
                raise RuntimeError(
                    self._last_error or "Pocket Option не авторизован. Обнови Demo SSID в настройках."
                )

        key = (symbol, period_sec)
        existing = self._candles.get(key, {})

        # Request history if we don't have enough candles yet (or subscribe in background if already warm)
        if len(existing) < min(limit, 50):
            ev = asyncio.Event()
            self._history_events[key] = ev
            self._subscribed[symbol] = period_sec
            broker_now = int(time.time()) + self._server_time_offset
            await self._emit("subfor", symbol)
            await self._emit("changeSymbol", {"asset": symbol, "period": period_sec})
            await self._emit(
                "loadHistoryPeriod",
                {
                    "asset": symbol,
                    "index": broker_now,
                    "time": broker_now,
                    "offset": max(limit * period_sec, 1800 if period_sec < 60 else 10800),
                    "period": period_sec,
                },
            )
            try:
                await asyncio.wait_for(ev.wait(), timeout=3.5)
            except asyncio.TimeoutError:
                pass
        elif self._subscribed.get(symbol) != period_sec:
            self._subscribed[symbol] = period_sec
            await self._emit("subfor", symbol)
            await self._emit("changeSymbol", {"asset": symbol, "period": period_sec})

        bucket_map = self._candles.get(key, {})
        if len(bucket_map) < 20:
            raise RuntimeError(
                f"Pocket Option пока не прислал свечи по {symbol} (получено {len(bucket_map)}). "
                "Проверь, что пара открыта на Pocket Option и SSID актуален."
            )

        rows = [bucket_map[k] for k in sorted(bucket_map.keys())[-limit:]]
        return pd.DataFrame(rows)

    async def open_demo_order(
        self,
        pair_or_symbol: str,
        direction: str,
        amount: float = 10.0,
        duration_seconds: int = 30,
    ) -> dict[str, Any]:
        """Place a DEMO-only order on Pocket Option for zero-latency strategy verification."""
        if not self._authenticated:
            raise RuntimeError("Pocket Option не подключён")
        if self._mode != "demo":
            raise RuntimeError("Автоставка разрешена только на ДЕМО-счёте (isDemo=1)")

        asset_info = self.resolve_asset(pair_or_symbol)
        symbol = asset_info["symbol"] if asset_info else pair_or_symbol
        action = "call" if direction.upper() == "CALL" else "put"
        amount = max(1.0, min(float(amount), 1000.0))
        duration_seconds = max(5, min(int(duration_seconds), 3600))

        self._req_counter = (self._req_counter + 1) % 1000
        request_id = int(time.time()) * 1000 + self._req_counter

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_orders[request_id] = fut
        self._oldest_order_fut = fut

        req_payload = {
            "asset": symbol,
            "amount": amount,
            "action": action,
            "isDemo": 1,
            "requestId": request_id,
            "optionType": 100,
            "time": duration_seconds,
        }
        await self._emit("openOrder", req_payload)

        try:
            ack = await asyncio.wait_for(fut, timeout=6.0)
        except asyncio.TimeoutError:
            self._pending_orders.pop(request_id, None)
            self._oldest_order_fut = None
            raise RuntimeError("Брокер не ответил на открытие сделки за 6 сек")

        # Refresh balance shortly after
        await self._emit("ps")
        return {
            "ok": True,
            "deal_id": ack.get("id"),
            "asset": ack.get("asset", symbol),
            "direction": direction.upper(),
            "amount": ack.get("amount", amount),
            "open_price": ack.get("openPrice"),
            "open_time": ack.get("openTimestamp"),
            "close_time": ack.get("closeTimestamp"),
            "balance": self._balance,
        }


# Global singleton used by FastAPI server & Telegram bot
po_client = PocketOptionQuoteClient()
