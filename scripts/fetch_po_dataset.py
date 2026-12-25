from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pandas as pd

from src.pocket_ws import PocketOptionQuoteClient

CACHE_DIR = Path("data/po_cache")

# All G10 major & cross OTC FX pairs (highest liquidity & tightest synthetic feeds)
G10_CURRENCIES = {"EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD"}

EXOTIC_BLOCK = {
    "QAR", "BDT", "PKR", "SYP", "EGP", "IDR", "THB", "VND", "PHP",
    "INR", "NGN", "ARS", "COP", "CLP", "MAD", "JOD", "OMR", "LBP",
    "DZD", "TND", "BHD", "YER", "UAH", "KES", "TZS", "IRR", "MYR",
}


def is_g10_fx(name: str) -> bool:
    clean = name.replace(" OTC", "").strip()
    if "/" not in clean:
        return False
    a, b = clean.split("/", 1)
    return a.strip() in G10_CURRENCIES and b.strip() in G10_CURRENCIES


async def fetch_deep_series(
    client: PocketOptionQuoteClient,
    symbol: str,
    period: int,
    target_candles: int = 1800,
) -> pd.DataFrame:
    rows: dict[int, dict[str, float | int]] = {}
    got_ev = asyncio.Event()
    orig_ingest = client._ingest_history

    def capture_ingest(payload: dict):
        orig_ingest(payload)
        if str(payload.get("asset")) == symbol and int(payload.get("period") or period) == period:
            raw_hist = payload.get("data") if isinstance(payload.get("data"), list) else payload.get("history")
            raw_candles = payload.get("candles")
            if isinstance(raw_candles, list):
                for r in raw_candles:
                    if isinstance(r, list) and len(r) >= 5:
                        ts = int(float(r[0]))
                        if ts > 10**12:
                            ts //= 1000
                        utc_ts = ts - client._server_time_offset
                        o, c_v, p3, p4 = float(r[1]), float(r[2]), float(r[3]), float(r[4])
                        b = (utc_ts // period) * period
                        rows[b] = {"time": b, "open": o, "high": max(o, c_v, p3, p4), "low": min(o, c_v, p3, p4), "close": c_v, "volume": 1.0}
            if isinstance(raw_hist, list):
                ticks = []
                for entry in raw_hist:
                    if isinstance(entry, dict) and "time" in entry:
                        ts = float(entry["time"])
                        if ts > 10**12:
                            ts /= 1000.0
                        utc_ts = int(ts) - client._server_time_offset
                        if "open" in entry and "close" in entry:
                            o = float(entry["open"])
                            c_v = float(entry["close"])
                            h_v = float(entry.get("high", max(o, c_v)))
                            l_v = float(entry.get("low", min(o, c_v)))
                            vol = float(entry.get("volume", 1.0) or 1.0)
                            b = (utc_ts // period) * period
                            rows[b] = {"time": b, "open": o, "high": max(o, c_v, h_v), "low": min(o, c_v, l_v), "close": c_v, "volume": vol}
                        else:
                            ticks.append((ts, float(entry.get("price", entry.get("close")))))
                    elif isinstance(entry, list) and len(entry) >= 2:
                        ts = float(entry[0])
                        if ts > 10**12:
                            ts /= 1000.0
                        ticks.append((ts, float(entry[1])))
                if ticks:
                    for ts, pr in ticks:
                        utc_ts = ts - client._server_time_offset
                        b = int(utc_ts // period) * period
                        c = rows.get(b)
                        if c is None:
                            rows[b] = {"time": b, "open": pr, "high": pr, "low": pr, "close": pr, "volume": 1.0}
                        else:
                            c["high"] = max(float(c["high"]), pr)
                            c["low"] = min(float(c["low"]), pr)
                            c["close"] = pr
                            c["volume"] = float(c["volume"]) + 1.0
            got_ev.set()

    client._ingest_history = capture_ingest  # type: ignore[method-assign]
    try:
        broker_now = int(time.time()) + client._server_time_offset
        cursor = broker_now
        steps = max(4, (target_candles // 140) + 3)
        stagnant = 0
        for step in range(steps):
            prev_n = len(rows)
            got_ev.clear()
            if step == 0:
                await client._emit("changeSymbol", {"asset": symbol, "period": period})
            await client._emit(
                "loadHistoryPeriod",
                {
                    "asset": symbol,
                    "index": cursor,
                    "time": cursor,
                    "offset": max(150 * period, 3600),
                    "period": period,
                },
            )
            try:
                await asyncio.wait_for(got_ev.wait(), timeout=3.0)
                await asyncio.sleep(0.25)
            except asyncio.TimeoutError:
                pass
            if len(rows) >= target_candles:
                break
            if len(rows) == prev_n:
                stagnant += 1
                if stagnant >= 2:
                    break
                cursor -= 150 * period
            else:
                stagnant = 0
                earliest_utc = min(rows.keys())
                cursor = earliest_utc + client._server_time_offset
    finally:
        client._ingest_history = orig_ingest  # type: ignore[method-assign]

    if not rows:
        return pd.DataFrame()
    ordered = [rows[k] for k in sorted(rows.keys())]
    return pd.DataFrame(ordered)


async def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c = PocketOptionQuoteClient()
    await c.start_from_saved()
    await asyncio.wait_for(c._auth_event.wait(), timeout=15.0)
    await asyncio.sleep(2.0)

    open_assets = c.get_open_assets()
    g10_pairs = [a for a in open_assets if str(a.get("category", "")).lower() == "currency" and is_g10_fx(a["name"])]
    crypto_pairs = [a for a in open_assets if str(a.get("category", "")).lower() == "cryptocurrency" and "otc" in a["name"].lower()]
    other_fx = [
        a for a in open_assets
        if str(a.get("category", "")).lower() == "currency"
        and not is_g10_fx(a["name"])
        and not any(ex in a["name"] for ex in EXOTIC_BLOCK)
    ][:6]

    targets = g10_pairs + other_fx + crypto_pairs[:6]
    print(f"Selected {len(g10_pairs)} G10 FX + {len(other_fx)} other FX + {min(6, len(crypto_pairs))} Crypto OTC = {len(targets)} assets")

    meta_summary = []
    for tf_name, period, count in [("15s", 15, 1800), ("30s", 30, 1800), ("1m", 60, 1800), ("5m", 300, 1200)]:
        tf_dir = CACHE_DIR / tf_name
        tf_dir.mkdir(parents=True, exist_ok=True)
        for idx, asset in enumerate(targets):
            sym = asset["symbol"]
            df = await fetch_deep_series(c, sym, period, target_candles=count)
            if len(df) >= 200:
                df.to_parquet(tf_dir / f"{sym}.parquet", index=False) if False else df.to_csv(tf_dir / f"{sym}.csv", index=False)
                print(f"[{tf_name}] {idx+1}/{len(targets)} {asset['name']} ({sym}, payout {asset['payout']}%): {len(df)} candles")
                meta_summary.append({"tf": tf_name, "name": asset["name"], "symbol": sym, "category": asset["category"], "payout": asset["payout"], "candles": len(df)})
            else:
                print(f"[{tf_name}] {idx+1}/{len(targets)} {asset['name']} SKIPPED (only {len(df)} candles)")

    (CACHE_DIR / "manifest.json").write_text(json.dumps(meta_summary, indent=2), encoding="utf-8")
    await c.stop()


if __name__ == "__main__":
    asyncio.run(main())
