from __future__ import annotations

import asyncio
import logging

import uvicorn

from src.bot import start_bot
from src.config import HOST, PORT, TELEGRAM_BOT_TOKEN
from src.demo_journal import init_db
from src.ml_model import load_model, train_model
from src.server import app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pocket_signal_runner")


async def main() -> None:
    init_db()

    # Ensure default ML model is trained on first launch
    model, _ = load_model("1m", 3)
    if model is None:
        logger.info("Training initial ML model (1m, horizon=3) on real market candles...")
        try:
            meta = await train_model(timeframe="1m", horizon=3)
            logger.info(
                "Initial ML model ready: %s train samples, out-of-sample winrate=%.2f%%",
                meta["train_samples"],
                meta["metrics"]["winrate"],
            )
        except Exception as exc:
            logger.warning("Initial ML training skipped (%s) — you can train from the app.", exc)

    config = uvicorn.Config(app, host=HOST, port=PORT, log_level="info")
    server = uvicorn.Server(config)

    tasks = [asyncio.create_task(server.serve())]
    if TELEGRAM_BOT_TOKEN:
        tasks.append(asyncio.create_task(start_bot()))
    else:
        logger.info("==========================================================")
        logger.info("WebApp запущен: http://127.0.0.1:%s", PORT)
        logger.info("Чтобы подключить Telegram-бота, добавь TELEGRAM_BOT_TOKEN в .env")
        logger.info("==========================================================")

    await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())
