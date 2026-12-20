from __future__ import annotations

import sqlite3
import time
from typing import Any

from .config import DATA_DIR, DEFAULT_PAYOUT_RATE
from .market_data import fetch_latest_price

DB_PATH = DATA_DIR / "trades.db"
INITIAL_DEMO_BALANCE = 1000.0


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS demo_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'web',
                pair TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                direction TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL,
                stake REAL NOT NULL DEFAULT 10.0,
                payout_rate REAL NOT NULL DEFAULT 0.85,
                expiration_minutes INTEGER NOT NULL DEFAULT 3,
                opened_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN',
                pnl REAL NOT NULL DEFAULT 0.0,
                confidence REAL NOT NULL DEFAULT 0.0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS subscribers (
                chat_id INTEGER PRIMARY KEY,
                enabled INTEGER NOT NULL DEFAULT 1,
                timeframe TEXT NOT NULL DEFAULT '1m',
                horizon INTEGER NOT NULL DEFAULT 3,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.commit()


def create_demo_trade(
    pair: str,
    timeframe: str,
    direction: str,
    entry_price: float,
    expiration_minutes: int = 3,
    stake: float = 10.0,
    payout_rate: float = DEFAULT_PAYOUT_RATE,
    confidence: float = 0.0,
    user_id: str = "web",
) -> dict[str, Any]:
    now = int(time.time())
    expires_at = now + int(expiration_minutes) * 60
    with _conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO demo_trades (
                user_id, pair, timeframe, direction, entry_price,
                stake, payout_rate, expiration_minutes, opened_at, expires_at, status, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
            """,
            (
                str(user_id),
                pair,
                timeframe,
                direction.upper(),
                float(entry_price),
                float(stake),
                float(payout_rate),
                int(expiration_minutes),
                now,
                expires_at,
                float(confidence),
            ),
        )
        trade_id = cur.lastrowid
        conn.commit()
        row = conn.execute("SELECT * FROM demo_trades WHERE id = ?", (trade_id,)).fetchone()
        return dict(row)


async def settle_expired_trades(user_id: str | None = None) -> list[dict[str, Any]]:
    """Check all expired OPEN trades against real market prices and settle them."""
    now = int(time.time())
    with _conn() as conn:
        if user_id:
            rows = conn.execute(
                "SELECT * FROM demo_trades WHERE status = 'OPEN' AND expires_at <= ? AND user_id = ?",
                (now, str(user_id)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM demo_trades WHERE status = 'OPEN' AND expires_at <= ?",
                (now,),
            ).fetchall()

    settled: list[dict[str, Any]] = []
    for row in rows:
        trade = dict(row)
        try:
            exit_price, _, _ = await fetch_latest_price(trade["pair"])
        except Exception:
            continue

        entry = float(trade["entry_price"])
        direction = trade["direction"]
        stake = float(trade["stake"])
        payout = float(trade["payout_rate"])

        if abs(exit_price - entry) < 1e-9:
            status = "DRAW"
            pnl = 0.0
        elif (direction == "CALL" and exit_price > entry) or (direction == "PUT" and exit_price < entry):
            status = "WIN"
            pnl = round(stake * payout, 2)
        else:
            status = "LOSS"
            pnl = round(-stake, 2)

        with _conn() as conn:
            conn.execute(
                "UPDATE demo_trades SET exit_price = ?, status = ?, pnl = ? WHERE id = ?",
                (exit_price, status, pnl, trade["id"]),
            )
            conn.commit()
        trade["exit_price"] = exit_price
        trade["status"] = status
        trade["pnl"] = pnl
        settled.append(trade)

    return settled


def get_trades_summary(user_id: str = "web", limit: int = 40) -> dict[str, Any]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM demo_trades WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (str(user_id), limit),
        ).fetchall()
        all_rows = conn.execute(
            "SELECT status, pnl FROM demo_trades WHERE user_id = ?",
            (str(user_id),),
        ).fetchall()

    wins = sum(1 for r in all_rows if r["status"] == "WIN")
    losses = sum(1 for r in all_rows if r["status"] == "LOSS")
    draws = sum(1 for r in all_rows if r["status"] == "DRAW")
    open_cnt = sum(1 for r in all_rows if r["status"] == "OPEN")
    total_pnl = round(sum(float(r["pnl"]) for r in all_rows), 2)
    closed = wins + losses
    winrate = round((wins / closed) * 100, 1) if closed > 0 else 0.0

    return {
        "balance": round(INITIAL_DEMO_BALANCE + total_pnl, 2),
        "initial_balance": INITIAL_DEMO_BALANCE,
        "total_pnl": total_pnl,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "open_count": open_cnt,
        "winrate": winrate,
        "trades": [dict(r) for r in rows],
    }


def reset_demo_trades(user_id: str = "web") -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM demo_trades WHERE user_id = ?", (str(user_id),))
        conn.commit()


# Telegram subscriber helpers
def set_subscriber(chat_id: int, enabled: bool, timeframe: str = "1m", horizon: int = 3) -> None:
    now = int(time.time())
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO subscribers (chat_id, enabled, timeframe, horizon, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET enabled = excluded.enabled, timeframe = excluded.timeframe, horizon = excluded.horizon
            """,
            (chat_id, 1 if enabled else 0, timeframe, horizon, now),
        )
        conn.commit()


def get_active_subscribers() -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM subscribers WHERE enabled = 1").fetchall()
        return [dict(r) for r in rows]


def is_subscribed(chat_id: int) -> bool:
    with _conn() as conn:
        row = conn.execute("SELECT enabled FROM subscribers WHERE chat_id = ?", (chat_id,)).fetchone()
        return bool(row and row["enabled"] == 1)
