from __future__ import annotations

import asyncio
import json
from pathlib import Path

from scripts.fetch_po_dataset import CACHE_DIR, fetch_deep_series
from src.market_data import fetch_binance_deep
from src.pocket_ws import PocketOptionQuoteClient

STOCK_COMMOD_TARGETS = [
    "Apple OTC",
    "Tesla OTC",
    "Microsoft OTC",
    "VISA OTC",
    "McDonald's OTC",
    "VIX OTC",
    "Gold OTC",
    "Silver OTC",
    "WTI Crude Oil OTC",
    "SP500 OTC",
    "US100 OTC",
    "Bitcoin OTC",
    "Ethereum OTC",
    "Solana OTC",
    "Litecoin OTC",
]

BINANCE_SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "ADAUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT", "DOTUSDT", "TRXUSDT"]


async def main() -> None:
    # 1. Fetch PO Stocks / Commodities / Major Crypto OTC
    c = PocketOptionQuoteClient()
    await c.start_from_saved()
    await asyncio.wait_for(c._auth_event.wait(), timeout=15.0)
    await asyncio.sleep(2.0)

    by_name = {a["name"]: a for a in c.get_open_assets()}
    targets = [by_name[n] for n in STOCK_COMMOD_TARGETS if n in by_name]
    print(f"Fetching {len(targets)} PO Stocks/Commodities/Crypto OTC...")

    extra_manifest = []
    for tf_name, period, count in [("15s", 15, 1600), ("1m", 60, 1600), ("5m", 300, 1200)]:
        tf_dir = CACHE_DIR / tf_name
        tf_dir.mkdir(parents=True, exist_ok=True)
        for asset in targets:
            sym = asset["symbol"]
            df = await fetch_deep_series(c, sym, period, target_candles=count)
            if len(df) >= 200:
                df.to_csv(tf_dir / f"{sym}.csv", index=False)
                print(f"[{tf_name}] {asset['name']} ({sym}, {asset['category']}, {asset['payout']}%): {len(df)}")
                extra_manifest.append({"tf": tf_name, "name": asset["name"], "symbol": sym, "category": asset["category"], "payout": asset["payout"], "candles": len(df)})
    await c.stop()

    # 2. Fetch real Binance 1m & 5m spot crypto (4000 candles each)
    bdir = CACHE_DIR / "binance"
    bdir.mkdir(parents=True, exist_ok=True)
    for interval in ("1m", "5m"):
        for s in BINANCE_SYMS:
            try:
                df = await fetch_binance_deep(s, interval=interval, total_candles=4000)
                if len(df) >= 500:
                    df.to_csv(bdir / f"{s}_{interval}.csv", index=False)
                    print(f"[Binance {interval}] {s}: {len(df)} candles")
            except Exception as exc:
                print(f"[Binance {interval}] {s} ERR: {exc}")

    (CACHE_DIR / "extra_manifest.json").write_text(json.dumps(extra_manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
