from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    MenuButtonWebApp,
    Message,
    WebAppInfo,
)

from .chart_vision import analyze_chart_image
from .config import AUTO_SIGNAL_MIN_CONFIDENCE, PAIRS, TELEGRAM_BOT_TOKEN, WEBAPP_URL
from .demo_journal import (
    create_demo_trade,
    get_active_subscribers,
    get_trades_summary,
    init_db,
    is_subscribed,
    set_subscriber,
    settle_expired_trades,
)
from .market_data import fetch_latest_price
from .ml_model import backtest_pair, generate_signal, train_model
from .pocket_ws import po_client

logger = logging.getLogger("pocket_signal_bot")
router = Router()

# Cooldown map: (chat_id, pair) -> last_sent_timestamp
_LAST_ALERT: dict[tuple[int, str], float] = {}
ALERT_COOLDOWN_SEC = 300.0


def _main_keyboard(chat_id: int) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    if WEBAPP_URL.startswith("https://"):
        rows.append(
            [
                InlineKeyboardButton(
                    text="⚡ Открыть Mini App (Сигналы + График)",
                    web_app=WebAppInfo(url=WEBAPP_URL),
                )
            ]
        )
    sub_on = is_subscribed(chat_id)
    rows.extend(
        [
            [
                InlineKeyboardButton(text="🪙 Крипта 24/7", callback_data="menu:pairs:crypto"),
                InlineKeyboardButton(text="💱 Forex", callback_data="menu:pairs:forex"),
                InlineKeyboardButton(text="⚡ OTC", callback_data="menu:pairs:otc"),
            ],
            [
                InlineKeyboardButton(text="🔍 Найти лучший сигнал", callback_data="action:scan"),
                InlineKeyboardButton(text="📊 Демо-счёт", callback_data="action:stats"),
            ],
            [
                InlineKeyboardButton(
                    text=f"🔔 Авто-сигналы: {'ВКЛ ✅' if sub_on else 'ВЫКЛ ❌'}",
                    callback_data="action:toggle_auto",
                )
            ],
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _pairs_keyboard(market: str = "crypto") -> InlineKeyboardMarkup:
    pairs = [name for name, cfg in PAIRS.items() if cfg["market"] == market]
    buttons: list[InlineKeyboardButton] = [
        InlineKeyboardButton(text=p, callback_data=f"sig:{p}")
        for p in pairs
    ]
    rows = [buttons[i : i + 2] for i in range(0, len(buttons), 2)]
    other = "forex" if market == "crypto" else "crypto"
    other_lbl = "💱 Перейти к Forex" if other == "forex" else "🪙 Перейти к Крипте 24/7"
    rows.append([InlineKeyboardButton(text=other_lbl, callback_data=f"menu:pairs:{other}")])
    rows.append([InlineKeyboardButton(text="⬅️ Главное меню", callback_data="menu:home")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _format_signal_text(s: dict[str, Any]) -> str:
    if s["direction"] == "CALL":
        icon = "🟢 ВВЕРХ (CALL)"
    elif s["direction"] == "PUT":
        icon = "🔴 ВНИЗ (PUT)"
    else:
        icon = "⏸ ОЖИДАНИЕ (WAIT)"
    ml_txt = f"{s['ml_prob_up']}%" if s["ml_ready"] else "не обучена"
    trend_map = {"UP": "↗ Рост", "DOWN": "↘ Падение", "FLAT": "→ Флэт"}
    trend_txt = trend_map.get(s.get("trend_htf", "FLAT"), "→ Флэт")
    lines = [
        f"<b>{s['pair']}</b> · {s['timeframe']} · экспирация <b>{s['expiration_minutes']} мин</b>",
        f"Сигнал: <b>{icon}</b>",
        f"Уверенность: <b>{s['confidence']}%</b>",
        f"Цена входа: <code>{s['price']}</code>",
        f"ML (рост): {ml_txt} | Теханализ: {s['tech_score']:+d}/{s['tech_max']} | Тренд: {trend_txt}",
        f"Уровни: 🟢 <code>{s.get('support', '—')}</code> / 🔴 <code>{s.get('resistance', '—')}</code>",
        f"Источник: {s['source']}",
    ]
    if s.get("wait_reason") and s["direction"] == "WAIT":
        lines.append(f"\nℹ️ {s['wait_reason']}")
    elif s.get("warning"):
        lines.append(f"\n⚠️ {s['warning']}")
    lines.append("\n<i>Сверяй цену с обычной (не OTC) парой на Pocket Option.</i>")
    return "\n".join(lines)


@router.message(Command("ssid"))
async def cmd_ssid(message: Message) -> None:
    raw = (message.text or "").partition(" ")[2].strip()
    try:
        await message.delete()
    except Exception:
        pass
    if not raw:
        st = po_client.status()
        status_line = "🟢 Подключён" if st["authenticated"] else "⚪ Не подключён"
        await message.answer(
            f"🔌 <b>Pocket Option SSID</b>: {status_line}\n\n"
            "Чтобы получать живые OTC-котировки напрямую с Pocket Option, отправь:\n"
            '<code>/ssid 42["auth",{"sessionToken":"...","uid":"...",...}]</code>\n\n'
            "<i>Сообщение с твоим SSID бот удалит автоматически.</i>",
            parse_mode="HTML",
        )
        return
    wait_msg = await message.answer("🔄 Подключаюсь к Pocket Option по SSID...")
    try:
        st = await po_client.configure_ssid(raw, persist=True, wait_auth_sec=12.0)
        if st["authenticated"]:
            await wait_msg.edit_text(
                f"🟢 <b>Pocket Option подключён ({st['mode'].upper()})!</b>\n"
                "Теперь все OTC-пары в боте и Mini App получают живые котировки напрямую с брокера.",
                parse_mode="HTML",
            )
        else:
            await wait_msg.edit_text(
                f"⚠️ Не удалось авторизоваться: {st.get('error') or 'проверь актуальность SSID.'}",
                parse_mode="HTML",
            )
    except Exception as exc:
        await wait_msg.edit_text(f"❌ Ошибка SSID: {exc}")


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    text = (
        "👋 <b>Pocket Signal AI</b>\n\n"
        "Бот с обученной ML-моделью + теханализом (EMA, RSI, Bollinger, MACD, Stochastic) "
        "для тестирования на демо-счёте Pocket Option (обычные рыночные пары, не OTC).\n\n"
    )
    if WEBAPP_URL.startswith("https://"):
        text += (
            "Нажми <b>«📱 Открыть приложение»</b> ниже, чтобы открыть живой график, сканер, бэктест и демо-счёт прямо внутри Telegram.\n\n"
            "📸 <b>Анализ по скриншоту (в т.ч. OTC):</b> просто отправь в этот чат скриншот свечного графика Pocket Option — я разберу свечи, тренд, уровни и выдам сигнал!"
        )
    else:
        text += (
            "ℹ️ Чтобы кнопка <b>Mini App</b> появилась внутри Telegram, укажи HTTPS-адрес в <code>WEBAPP_URL</code> "
            "(например, через <code>cloudflared tunnel</code>). А пока можешь пользоваться всеми сигналами прямо в чате или открыть веб-приложение в браузере."
        )
    await message.answer(text, parse_mode="HTML", reply_markup=_main_keyboard(message.chat.id))


@router.callback_query(F.data == "menu:home")
async def cb_home(call: CallbackQuery) -> None:
    await call.message.edit_text(
        "🏠 <b>Главное меню Pocket Signal AI</b>",
        parse_mode="HTML",
        reply_markup=_main_keyboard(call.message.chat.id),
    )
    await call.answer()


@router.callback_query(F.data.startswith("menu:pairs"))
async def cb_pairs(call: CallbackQuery) -> None:
    parts = call.data.split(":")
    market = parts[2] if len(parts) >= 3 else "crypto"
    titles = {
        "crypto": "🪙 Выбери криптовалюту (24/7):",
        "forex": "💱 Выбери валютную пару (Forex, Пн–Пт):",
        "otc": "⚡ Выбери пару Pocket Option OTC (OTCharts API):",
    }
    title = titles.get(market, "Выбери пару:")
    await call.message.edit_text(
        f"<b>{title}</b>\nНажми на пару, чтобы получить свежий AI + теханализ сигнал (экспирация 3 мин).",
        parse_mode="HTML",
        reply_markup=_pairs_keyboard(market),
    )
    await call.answer()


@router.callback_query(F.data.startswith("sig:"))
async def cb_signal(call: CallbackQuery) -> None:
    pair = call.data.split(":", 1)[1]
    await call.answer("Анализирую свежие свечи...")
    try:
        sig = await generate_signal(pair, timeframe="1m", horizon=3, fresh=True)
        market = PAIRS.get(pair, {}).get("market", "crypto")
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="🟢 Демо CALL ($10)", callback_data=f"demo:{pair}:CALL:{sig['price']}"),
                    InlineKeyboardButton(text="🔴 Демо PUT ($10)", callback_data=f"demo:{pair}:PUT:{sig['price']}"),
                ],
                [
                    InlineKeyboardButton(text="⚡ Свежий сигнал", callback_data=f"sig:{pair}"),
                    InlineKeyboardButton(text="⬅️ Пары", callback_data=f"menu:pairs:{market}"),
                ],
            ]
        )
        await call.message.edit_text(_format_signal_text(sig), parse_mode="HTML", reply_markup=kb)
    except Exception as exc:
        await call.message.answer(f"Ошибка анализа {pair}: {exc}")


@router.callback_query(F.data.startswith("demo:"))
async def cb_demo_trade(call: CallbackQuery) -> None:
    _, pair, direction, price_str = call.data.split(":")
    trade = create_demo_trade(
        pair=pair,
        timeframe="1m",
        direction=direction,
        entry_price=float(price_str),
        expiration_minutes=3,
        stake=10.0,
        user_id=str(call.from_user.id),
    )
    await call.answer("Демо-сделка открыта!")
    await call.message.answer(
        f"📝 Демо-сделка #{trade['id']} открыта: <b>{pair} {direction}</b> по <code>{price_str}</code> (экспирация 3 мин).\n"
        f"Я автоматически проверю результат через 3 минуты.",
        parse_mode="HTML",
    )


@router.callback_query(F.data == "action:scan")
async def cb_scan(call: CallbackQuery) -> None:
    await call.answer("Сканирую рынок...")
    pairs_to_scan = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "DOGE/USD", "ADA/USD", "EUR/USD", "GBP/USD"]

    async def _one(p: str) -> dict[str, Any] | None:
        try:
            return await generate_signal(p, timeframe="1m", horizon=3)
        except Exception:
            return None

    raw = await asyncio.gather(*[_one(p) for p in pairs_to_scan])
    results = [r for r in raw if r is not None]
    results.sort(key=lambda r: (0 if r["direction"] != "WAIT" else 1, -r["confidence"]))

    lines = ["🔍 <b>Результаты сканера (1m · экспирация 3 мин):</b>\n"]
    for r in results:
        em = "🟢" if r["direction"] == "CALL" else "🔴" if r["direction"] == "PUT" else "⏳"
        lines.append(f"{em} <b>{r['pair']}</b> — {r['direction']} ({r['confidence']}%) | Цена: <code>{r['price']}</code>")

    await call.message.edit_text(
        "\n".join(lines),
        parse_mode="HTML",
        reply_markup=_main_keyboard(call.message.chat.id),
    )


@router.callback_query(F.data.startswith("action:bt:"))
async def cb_backtest(call: CallbackQuery) -> None:
    pair = call.data.split(":", 2)[2]
    await call.answer("Запускаю бэктест...")
    try:
        bt = await backtest_pair(pair, timeframe="1m", horizon=3)
        m = bt["metrics"]
        text = (
            f"🧠 <b>Бэктест {pair} (1m, экспирация {bt['expiration_minutes']} мин)</b>\n"
            f"Проверено свечей (out-of-sample): {m['test_samples']}\n"
            f"Сделок по фильтру: {m['filtered_trades']} (✅ {m['wins']} / ❌ {m['losses']})\n"
            f"Винрейт: <b>{m['winrate']}%</b> (безубыток при 85%: {m['breakeven_winrate']}%)\n"
            f"Демо P&L ($10/сделка): <b>{m['net_profit_demo']:+.2f}$</b>"
        )
        await call.message.edit_text(text, parse_mode="HTML", reply_markup=_main_keyboard(call.message.chat.id))
    except Exception as exc:
        await call.message.answer(f"Ошибка бэктеста: {exc}")


@router.callback_query(F.data == "action:stats")
async def cb_stats(call: CallbackQuery) -> None:
    uid = str(call.from_user.id)
    await settle_expired_trades(user_id=uid)
    s = get_trades_summary(user_id=uid)
    text = (
        "📊 <b>Твоя демо-статистика</b>\n\n"
        f"Баланс: <b>${s['balance']:.2f}</b> (P&L: {s['total_pnl']:+.2f}$)\n"
        f"Винрейт: <b>{s['winrate']}%</b>\n"
        f"Плюс: ✅ {s['wins']} | Минус: ❌ {s['losses']} | Открыто: ⏳ {s['open_count']}"
    )
    await call.message.edit_text(text, parse_mode="HTML", reply_markup=_main_keyboard(call.message.chat.id))
    await call.answer()


@router.callback_query(F.data == "action:toggle_auto")
async def cb_toggle_auto(call: CallbackQuery) -> None:
    chat_id = call.message.chat.id
    new_state = not is_subscribed(chat_id)
    set_subscriber(chat_id, enabled=new_state)
    await call.answer("Авто-сигналы включены!" if new_state else "Авто-сигналы выключены")
    await call.message.edit_reply_markup(reply_markup=_main_keyboard(chat_id))


async def _reply_with_chart_analysis(message: Message, image_bytes: bytes) -> None:
    res = await asyncio.to_thread(analyze_chart_image, image_bytes)
    if not res.get("ok"):
        await message.answer(f"⚠️ {res['error']}", parse_mode="HTML")
        return

    d = res["direction"]
    icon = "🟢 ВВЕРХ (CALL)" if d == "CALL" else "🔴 ВНИЗ (PUT)" if d == "PUT" else "⏳ ОЖИДАНИЕ"
    rec_exp = "2–3 мин" if d != "WAIT" else "пропустить вход"
    lines = [
        "📸 <b>Разбор скриншота графика</b>",
        f"Сигнал: <b>{icon}</b>",
        f"Уверенность: <b>{res['confidence']}%</b> (счёт: {res['score']:+d}/5)",
        f"Рекомендуемая экспирация: <b>{rec_exp}</b>",
        f"Распознано свечей: {res['candles_found']}\n",
        *res["reasons"],
        "\n<i>Анализ по картинке приближённый — сначала проверяй на демо-счёте.</i>",
    ]
    await message.answer("\n".join(lines), parse_mode="HTML")


@router.message(F.photo)
async def handle_chart_photo(message: Message, bot: Bot) -> None:
    # Use medium-high resolution (second largest when available) for 3x faster download & analysis
    photo = message.photo[-2] if len(message.photo) >= 2 else message.photo[-1]
    buf = await bot.download(photo)
    if buf is None:
        await message.answer("Не удалось скачать изображение.")
        return
    await _reply_with_chart_analysis(message, buf.read())


@router.message(F.document & F.document.mime_type.startswith("image/"))
async def handle_chart_document(message: Message, bot: Bot) -> None:
    buf = await bot.download(message.document)
    if buf is None:
        await message.answer("Не удалось скачать файл.")
        return
    await _reply_with_chart_analysis(message, buf.read())


async def _check_signal_outcome_later(bot: Bot, chat_id: int, sig: dict[str, Any]) -> None:
    """Wait for expiration and send honest WIN/LOSS check to the user."""
    await asyncio.sleep(sig["expiration_minutes"] * 60 + 5)
    try:
        exit_price, _, _ = await fetch_latest_price(sig["pair"])
        entry = float(sig["price"])
        won = (sig["direction"] == "CALL" and exit_price > entry) or (
            sig["direction"] == "PUT" and exit_price < entry
        )
        badge = "✅ ПЛЮС" if won else "❌ МИНУС"
        await bot.send_message(
            chat_id,
            f"🏁 <b>Итог авто-сигнала {sig['pair']} ({sig['direction']})</b>\n"
            f"Результат: <b>{badge}</b>\n"
            f"Вход: <code>{entry}</code> → Закрытие: <code>{exit_price}</code>",
            parse_mode="HTML",
        )
    except Exception:
        pass


async def _auto_scanner_loop(bot: Bot) -> None:
    """Background loop that scans pairs and notifies subscribed Telegram users."""
    scan_pairs = ["BTC/USD", "ETH/USD", "SOL/USD", "EUR/USD", "GBP/USD"]
    while True:
        try:
            subs = get_active_subscribers()
            # Also settle any expired demo trades in DB
            settled = await settle_expired_trades()
            for t in settled:
                if t["user_id"].isdigit():
                    badge = "✅ ПЛЮС" if t["status"] == "WIN" else "❌ МИНУС" if t["status"] == "LOSS" else "➖ ВОЗВРАТ"
                    try:
                        await bot.send_message(
                            int(t["user_id"]),
                            f"🏁 Демо-сделка #{t['id']} ({t['pair']} {t['direction']}): <b>{badge} ({t['pnl']:+.2f}$)</b>\n"
                            f"Вход: <code>{t['entry_price']}</code> → Закрытие: <code>{t['exit_price']}</code>",
                            parse_mode="HTML",
                        )
                    except Exception:
                        pass

            if subs:
                now = time.time()
                for pair in scan_pairs:
                    try:
                        sig = await generate_signal(pair, timeframe="1m", horizon=3)
                    except Exception:
                        continue
                    if sig["direction"] == "WAIT":
                        continue
                    if (sig["confidence"] / 100.0) < AUTO_SIGNAL_MIN_CONFIDENCE:
                        continue

                    for sub in subs:
                        cid = int(sub["chat_id"])
                        key = (cid, pair)
                        if now - _LAST_ALERT.get(key, 0.0) < ALERT_COOLDOWN_SEC:
                            continue
                        _LAST_ALERT[key] = now
                        try:
                            await bot.send_message(
                                cid,
                                "🚨 <b>АВТО-СИГНАЛ</b>\n\n" + _format_signal_text(sig),
                                parse_mode="HTML",
                            )
                            asyncio.create_task(_check_signal_outcome_later(bot, cid, sig))
                        except Exception:
                            pass
        except Exception as exc:
            logger.warning("Auto-scanner error: %s", exc)
        await asyncio.sleep(45)


async def start_bot() -> None:
    if not TELEGRAM_BOT_TOKEN:
        logger.info("TELEGRAM_BOT_TOKEN not set — running WebApp server only.")
        return

    init_db()
    bot = Bot(token=TELEGRAM_BOT_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)

    if WEBAPP_URL.startswith("https://"):
        try:
            await bot.set_chat_menu_button(
                menu_button=MenuButtonWebApp(
                    text="📱 Сигналы",
                    web_app=WebAppInfo(url=WEBAPP_URL),
                )
            )
        except Exception as exc:
            logger.warning("Could not set WebApp menu button: %s", exc)

    scanner_task = asyncio.create_task(_auto_scanner_loop(bot))
    logger.info("Telegram bot started.")
    try:
        await dp.start_polling(bot)
    finally:
        scanner_task.cancel()
        await bot.session.close()
