from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")

TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
WEBAPP_URL: str = os.getenv("WEBAPP_URL", "").strip().rstrip("/")
TWELVE_DATA_API_KEY: str = os.getenv("TWELVE_DATA_API_KEY", "").strip()
OTCHARTS_API_KEY: str = os.getenv("OTCHARTS_API_KEY", "").strip()
POCKET_OPTION_SSID: str = os.getenv("POCKET_OPTION_SSID", "").strip()
HOST: str = os.getenv("HOST", "0.0.0.0")
PORT: int = int(os.getenv("PORT", "8000"))
AUTO_SIGNAL_MIN_CONFIDENCE: float = float(os.getenv("AUTO_SIGNAL_MIN_CONFIDENCE", "0.62"))

# Real-market pairs that correspond to standard (non-OTC) pairs on Pocket Option
PAIRS: dict[str, dict] = {
    # Crypto 24/7 (Binance real-time, no API key required)
    "BTC/USD": {
        "name": "BTC/USD",
        "market": "crypto",
        "binance": "BTCUSDT",
        "twelve": "BTC/USD",
        "yahoo": "BTC-USD",
        "decimals": 2,
    },
    "ETH/USD": {
        "name": "ETH/USD",
        "market": "crypto",
        "binance": "ETHUSDT",
        "twelve": "ETH/USD",
        "yahoo": "ETH-USD",
        "decimals": 2,
    },
    "SOL/USD": {
        "name": "SOL/USD",
        "market": "crypto",
        "binance": "SOLUSDT",
        "twelve": "SOL/USD",
        "yahoo": "SOL-USD",
        "decimals": 2,
    },
    "XRP/USD": {
        "name": "XRP/USD",
        "market": "crypto",
        "binance": "XRPUSDT",
        "twelve": "XRP/USD",
        "yahoo": "XRP-USD",
        "decimals": 4,
    },
    "BNB/USD": {
        "name": "BNB/USD",
        "market": "crypto",
        "binance": "BNBUSDT",
        "twelve": "BNB/USD",
        "yahoo": "BNB-USD",
        "decimals": 2,
    },
    "LTC/USD": {
        "name": "LTC/USD",
        "market": "crypto",
        "binance": "LTCUSDT",
        "twelve": "LTC/USD",
        "yahoo": "LTC-USD",
        "decimals": 2,
    },
    "DOGE/USD": {
        "name": "DOGE/USD",
        "market": "crypto",
        "binance": "DOGEUSDT",
        "twelve": "DOGE/USD",
        "yahoo": "DOGE-USD",
        "decimals": 5,
    },
    "ADA/USD": {
        "name": "ADA/USD",
        "market": "crypto",
        "binance": "ADAUSDT",
        "twelve": "ADA/USD",
        "yahoo": "ADA-USD",
        "decimals": 4,
    },
    "AVAX/USD": {
        "name": "AVAX/USD",
        "market": "crypto",
        "binance": "AVAXUSDT",
        "twelve": "AVAX/USD",
        "yahoo": "AVAX-USD",
        "decimals": 2,
    },
    "LINK/USD": {
        "name": "LINK/USD",
        "market": "crypto",
        "binance": "LINKUSDT",
        "twelve": "LINK/USD",
        "yahoo": "LINK-USD",
        "decimals": 2,
    },
    "DOT/USD": {
        "name": "DOT/USD",
        "market": "crypto",
        "binance": "DOTUSDT",
        "twelve": "DOT/USD",
        "yahoo": "DOT-USD",
        "decimals": 3,
    },
    # Forex (Mon-Fri real market; Twelve Data API or Yahoo Finance fallback)
    "EUR/USD": {
        "name": "EUR/USD",
        "market": "forex",
        "twelve": "EUR/USD",
        "yahoo": "EURUSD=X",
        "decimals": 5,
    },
    "GBP/USD": {
        "name": "GBP/USD",
        "market": "forex",
        "twelve": "GBP/USD",
        "yahoo": "GBPUSD=X",
        "decimals": 5,
    },
    "USD/JPY": {
        "name": "USD/JPY",
        "market": "forex",
        "twelve": "USD/JPY",
        "yahoo": "USDJPY=X",
        "decimals": 3,
    },
    "AUD/USD": {
        "name": "AUD/USD",
        "market": "forex",
        "twelve": "AUD/USD",
        "yahoo": "AUDUSD=X",
        "decimals": 5,
    },
    "USD/CAD": {
        "name": "USD/CAD",
        "market": "forex",
        "twelve": "USD/CAD",
        "yahoo": "USDCAD=X",
        "decimals": 5,
    },
    "EUR/JPY": {
        "name": "EUR/JPY",
        "market": "forex",
        "twelve": "EUR/JPY",
        "yahoo": "EURJPY=X",
        "decimals": 3,
    },
    # Pocket Option OTC pairs (via OTCharts API)
    "EUR/USD OTC": {
        "name": "EUR/USD OTC",
        "market": "otc",
        "otcharts": "EURUSD_otc",
        "decimals": 5,
    },
    "GBP/USD OTC": {
        "name": "GBP/USD OTC",
        "market": "otc",
        "otcharts": "GBPUSD_otc",
        "decimals": 5,
    },
    "USD/JPY OTC": {
        "name": "USD/JPY OTC",
        "market": "otc",
        "otcharts": "USDJPY_otc",
        "decimals": 3,
    },
    "AUD/USD OTC": {
        "name": "AUD/USD OTC",
        "market": "otc",
        "otcharts": "AUDUSD_otc",
        "decimals": 5,
    },
    "USD/CAD OTC": {
        "name": "USD/CAD OTC",
        "market": "otc",
        "otcharts": "USDCAD_otc",
        "decimals": 5,
    },
    "EUR/JPY OTC": {
        "name": "EUR/JPY OTC",
        "market": "otc",
        "otcharts": "EURJPY_otc",
        "decimals": 3,
    },
    "AUD/CAD OTC": {
        "name": "AUD/CAD OTC",
        "market": "otc",
        "otcharts": "AUDCAD_otc",
        "decimals": 5,
    },
    "CHF/JPY OTC": {
        "name": "CHF/JPY OTC",
        "market": "otc",
        "otcharts": "CHFJPY_otc",
        "decimals": 3,
    },
    "BTC/USD OTC": {
        "name": "BTC/USD OTC",
        "market": "otc",
        "otcharts": "BTCUSD_otc",
        "decimals": 2,
    },
    "ETH/USD OTC": {
        "name": "ETH/USD OTC",
        "market": "otc",
        "otcharts": "ETHUSD_otc",
        "decimals": 2,
    },
}

TIMEFRAMES: dict[str, dict] = {
    "5s": {"binance": "1s", "resample_sec": 5, "twelve": "1min", "yahoo": "1m", "yahoo_period": "1d", "otcharts_tf": 5, "seconds": 5, "minutes": 5 / 60},
    "15s": {"binance": "1s", "resample_sec": 15, "twelve": "1min", "yahoo": "1m", "yahoo_period": "1d", "otcharts_tf": 15, "seconds": 15, "minutes": 15 / 60},
    "30s": {"binance": "1s", "resample_sec": 30, "twelve": "1min", "yahoo": "1m", "yahoo_period": "1d", "otcharts_tf": 30, "seconds": 30, "minutes": 0.5},
    "1m": {"binance": "1m", "twelve": "1min", "yahoo": "1m", "yahoo_period": "2d", "otcharts_tf": 60, "seconds": 60, "minutes": 1},
    "3m": {"binance": "3m", "twelve": "5min", "yahoo": "5m", "yahoo_period": "5d", "otcharts_tf": 180, "seconds": 180, "minutes": 3},
    "5m": {"binance": "5m", "twelve": "5min", "yahoo": "5m", "yahoo_period": "5d", "otcharts_tf": 300, "seconds": 300, "minutes": 5},
    "15m": {"binance": "15m", "twelve": "15min", "yahoo": "15m", "yahoo_period": "15d", "otcharts_tf": 900, "seconds": 900, "minutes": 15},
}

DEFAULT_PAYOUT_RATE: float = 0.85  # Typical 85% payout on Pocket Option
