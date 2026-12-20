---
title: Pocket Signal AI
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Pocket Signal AI — Telegram-бот + Mini App

Приложение внутри Telegram (Mini App) + бот-сканер с обученной ML-моделью и теханализом для тестирования стратегии на **демо-счёте Pocket Option** (обычные рыночные пары, **не OTC**).

## Возможности
- **Живые котировки**:
  - Криптовалюты 24/7 (`BTC/USD`, `ETH/USD`, `SOL/USD`, `XRP/USD`, `BNB/USD`, `LTC/USD`) — **Binance API** (бесплатно, без ключа).
  - Forex в будни Пн–Пт (`EUR/USD`, `GBP/USD`, `USD/JPY`, `AUD/USD`, `USD/CAD`, `EUR/JPY`) — **Twelve Data** (бесплатный ключ) или резервный **Yahoo Finance**.
- **ML-ансамбль + теханализ**: `LogisticRegression + RandomForest + HistGradientBoosting` (28 признаков) + EMA 9/21/50, RSI, Bollinger Bands, MACD, Stochastic и фильтр флэта (ATR).
- **Честный бэктест (out-of-sample)** без подглядывания в будущее + кривая демо-баланса.
- **Демо-счёт с авто-проверкой** реальной цены закрытия по истечении экспирации.
- **Telegram Mini App** с живым свечным графиком (TradingView Lightweight Charts) и авто-сигналами в чат.

## Быстрый запуск (локально в браузере)
```bash
cd /Users/a1111/Downloads/myprogi/pocket_signal_app
./start.sh
```
Открой в браузере: `http://127.0.0.1:8000`

## Подключение к Telegram (как Mini App внутри бота)
1. Открой `@BotFather` в Telegram → `/newbot` → скопируй выданный токен.
2. Открой файл `.env` и впиши токен в `TELEGRAM_BOT_TOKEN=...`.
3. Чтобы Mini App открывался **прямо внутри Telegram**, ему нужен HTTPS-адрес. Проще всего поднять бесплатный туннель через Cloudflare (без регистрации):
   ```bash
   brew install cloudflared
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
   Скопируй выданный адрес вида `https://xxxx.trycloudflare.com` и вставь его в `.env`:
   ```env
   WEBAPP_URL=https://xxxx.trycloudflare.com
   ```
4. Перезапусти `./start.sh`, открой своего бота в Telegram и нажми `/start` → **«📱 Открыть приложение (Mini App)»**.

## Важное предупреждение
Никакая ML-модель или индикатор не гарантирует прибыль на бинарных опционах. Используй приложение для обучения и проверки на **демо-счёте** и всегда сверяй цену входа с обычной (не OTC) парой на Pocket Option.
