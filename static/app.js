// Telegram Mini App integration
const tg = window.Telegram?.WebApp;
if (tg) {
  tg.ready();
  tg.expand();
  try {
    tg.setHeaderColor("#0a0e17");
    tg.setBackgroundColor("#0a0e17");
  } catch (_) {}
}

const USER_ID = tg?.initDataUnsafe?.user?.id ? String(tg.initDataUnsafe.user.id) : "web";

const state = {
  pairs: [],
  market: "crypto",
  pair: "BTC/USD",
  tf: "1m",
  horizon: 3,
  mode: "balanced",
  stake: 10,
  lastSignal: null,
  chart: null,
  candleSeries: null,
  ema9Series: null,
  ema21Series: null,
};

function haptic(type = "light") {
  try {
    tg?.HapticFeedback?.impactOccurred(type);
  } catch (_) {}
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), 2600);
}

function initChart() {
  const container = document.getElementById("chart-container");
  state.chart = LightweightCharts.createChart(container, {
    width: container.clientWidth,
    height: 220,
    layout: {
      background: { color: "#0c1220" },
      textColor: "#8b9bb4",
    },
    grid: {
      vertLines: { color: "rgba(255,255,255,0.04)" },
      horzLines: { color: "rgba(255,255,255,0.04)" },
    },
    rightPriceScale: { borderColor: "rgba(255,255,255,0.08)" },
    timeScale: {
      borderColor: "rgba(255,255,255,0.08)",
      timeVisible: true,
      secondsVisible: false,
    },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
  });

  state.candleSeries = state.chart.addCandlestickSeries({
    upColor: "#10b981",
    downColor: "#f43f5e",
    borderVisible: false,
    wickUpColor: "#10b981",
    wickDownColor: "#f43f5e",
  });

  state.ema9Series = state.chart.addLineSeries({
    color: "#38bdf8",
    lineWidth: 1.5,
    priceLineVisible: false,
  });

  state.ema21Series = state.chart.addLineSeries({
    color: "#f59e0b",
    lineWidth: 1.5,
    priceLineVisible: false,
  });

  window.addEventListener("resize", () => {
    if (state.chart) {
      state.chart.applyOptions({ width: container.clientWidth });
    }
  });
}

function renderPairs() {
  const strip = document.getElementById("pair-strip");
  const filtered = state.pairs.filter((p) => p.market === state.market);
  if (!filtered.some((p) => p.name === state.pair) && filtered.length) {
    state.pair = filtered[0].name;
  }
  strip.innerHTML = filtered
    .map(
      (p) =>
        `<button class="pair-btn ${p.name === state.pair ? "active" : ""}" data-pair="${p.name}">${p.name}</button>`
    )
    .join("");

  strip.querySelectorAll(".pair-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.pair = btn.dataset.pair;
      renderPairs();
      document.getElementById("bt-pair-lbl").textContent = state.pair;
      loadActivePair();
    });
  });
}

async function loadActivePair() {
  document.getElementById("chart-pair").textContent = state.pair;
  document.getElementById("bt-pair-lbl").textContent = state.pair;
  try {
    const [candlesRes, sigRes] = await Promise.all([
      fetch(`/api/candles?pair=${encodeURIComponent(state.pair)}&tf=${state.tf}&limit=100`),
      fetch(`/api/signal?pair=${encodeURIComponent(state.pair)}&tf=${state.tf}&horizon=${state.horizon}&mode=${state.mode}`),
    ]);
    if (!candlesRes.ok || !sigRes.ok) throw new Error("Ошибка загрузки котировок");

    const cData = await candlesRes.json();
    const sData = await sigRes.json();
    state.lastSignal = sData;

    document.getElementById("data-source").textContent = `Источник: ${cData.source}`;
    document.getElementById("chart-price").textContent = sData.price;

    state.candleSeries.setData(cData.candles);
    state.ema9Series.setData(cData.ema9);
    state.ema21Series.setData(cData.ema21);
    state.chart.timeScale().fitContent();

    renderSignal(sData);
  } catch (err) {
    showToast(err.message || "Не удалось загрузить данные");
  }
}

function renderSignal(s) {
  const dirEl = document.getElementById("sig-direction");
  const barEl = document.getElementById("sig-bar");

  dirEl.className = `signal-dir ${s.direction}`;
  if (s.direction === "CALL") {
    dirEl.textContent = "🟢 CALL (ВВЕРХ)";
    barEl.style.background = "var(--call)";
  } else if (s.direction === "PUT") {
    dirEl.textContent = "🔴 PUT (ВНИЗ)";
    barEl.style.background = "var(--put)";
  } else {
    dirEl.textContent = "⏳ ОЖИДАНИЕ";
    barEl.style.background = "var(--wait)";
  }

  document.getElementById("sig-confidence").textContent = `${s.confidence}%`;
  barEl.style.width = `${Math.min(100, Math.max(8, s.confidence))}%`;
  document.getElementById("sig-entry").textContent = s.price;
  document.getElementById("sig-exp").textContent = `${s.expiration_minutes} мин`;
  document.getElementById("sig-ml").textContent = s.ml_ready ? `${s.ml_prob_up}%` : "не обучена";
  document.getElementById("sig-tech").textContent = `${s.tech_score > 0 ? "+" : ""}${s.tech_score} / ${s.tech_max}`;

  const warnEl = document.getElementById("sig-warning");
  if (s.warning) {
    warnEl.textContent = `⚠️ ${s.warning}`;
    warnEl.classList.remove("hidden");
  } else {
    warnEl.classList.add("hidden");
  }

  const indList = document.getElementById("ind-list");
  indList.innerHTML = s.indicators
    .map(
      (ind) => `
      <div class="ind-row">
        <div>
          <div class="ind-name">${ind.name}</div>
          <div class="ind-detail">${ind.detail}</div>
        </div>
        <span class="badge ${ind.bias}">${ind.bias}</span>
      </div>`
    )
    .join("");
}

async function openDemoTrade(direction) {
  if (!state.lastSignal) return;
  haptic("medium");
  try {
    const res = await fetch("/api/trades", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pair: state.pair,
        timeframe: state.tf,
        direction,
        entry_price: state.lastSignal.price,
        expiration_minutes: state.lastSignal.expiration_minutes,
        stake: state.stake,
        confidence: state.lastSignal.confidence,
        user_id: USER_ID,
      }),
    });
    if (!res.ok) throw new Error("Не удалось открыть демо-сделку");
    showToast(`Демо ${direction} по ${state.pair} ($${state.stake}) открыта!`);
    loadDemoTrades();
  } catch (err) {
    showToast(err.message);
  }
}

async function runScanner() {
  const list = document.getElementById("scanner-list");
  list.innerHTML = `<div class="empty-state">Сканирую пары (${state.tf})...</div>`;
  try {
    const res = await fetch(`/api/scan?tf=${state.tf}&horizon=${state.horizon}&market=all&mode=${state.mode}`);
    const data = await res.json();
    if (!data.results.length) {
      list.innerHTML = `<div class="empty-state">Нет доступных пар</div>`;
      return;
    }
    list.innerHTML = data.results
      .map(
        (r) => `
        <div class="scan-row" data-pair="${r.pair}" data-market="${r.market}">
          <div>
            <strong>${r.pair}</strong>
            <div class="trade-meta">Цена: ${r.price} · ML: ${r.ml_prob_up}% · Тех: ${r.tech_score}/${r.tech_max}</div>
          </div>
          <div style="text-align:right">
            <span class="badge ${r.direction}">${r.direction}</span>
            <div class="trade-meta">${r.confidence}%</div>
          </div>
        </div>`
      )
      .join("");

    list.querySelectorAll(".scan-row").forEach((row) => {
      row.addEventListener("click", () => {
        haptic("light");
        state.market = row.dataset.market;
        state.pair = row.dataset.pair;
        document.querySelectorAll("#market-filter .seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.market === state.market);
        });
        renderPairs();
        switchTab("signal");
        loadActivePair();
      });
    });
  } catch (err) {
    list.innerHTML = `<div class="empty-state">Ошибка сканирования</div>`;
  }
}

function drawEquityCurve(points) {
  const svg = document.getElementById("equity-svg");
  if (!points || points.length < 2) {
    svg.innerHTML = "";
    return;
  }
  const vals = points.map((p) => p.balance);
  const minV = Math.min(...vals, 990);
  const maxV = Math.max(...vals, 1010);
  const range = Math.max(1, maxV - minV);
  const W = 360;
  const H = 120;

  const coords = points.map((p, i) => {
    const x = (i / (points.length - 1)) * W;
    const y = H - 10 - ((p.balance - minV) / range) * (H - 20);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const baseLineY = H - 10 - ((1000 - minV) / range) * (H - 20);
  const lastVal = vals[vals.length - 1];
  const color = lastVal >= 1000 ? "#10b981" : "#f43f5e";

  svg.innerHTML = `
    <line x1="0" y1="${baseLineY.toFixed(1)}" x2="${W}" y2="${baseLineY.toFixed(1)}" stroke="rgba(255,255,255,0.18)" stroke-dasharray="4 4" />
    <polyline fill="none" stroke="${color}" stroke-width="2.5" points="${coords.join(" ")}" />
  `;
}

async function runBacktest() {
  const st = document.getElementById("bt-status");
  st.textContent = `Считаю бэктест для ${state.pair} (${state.tf})...`;
  try {
    const res = await fetch(`/api/backtest?pair=${encodeURIComponent(state.pair)}&tf=${state.tf}&horizon=${state.horizon}`);
    if (!res.ok) throw new Error("Ошибка бэктеста");
    const data = await res.json();
    const m = data.metrics;
    st.textContent = `Готово (${data.source}, проверено ${m.test_samples} свечей, экспирация ${data.expiration_minutes} мин)`;
    document.getElementById("bt-winrate").textContent = `${m.winrate}%`;
    document.getElementById("bt-counts").textContent = `${m.filtered_trades} (${m.wins}✅ / ${m.losses}❌)`;
    document.getElementById("bt-pnl").textContent = `${m.net_profit_demo >= 0 ? "+" : ""}$${m.net_profit_demo}`;
    drawEquityCurve(m.equity_curve);
  } catch (err) {
    st.textContent = err.message;
  }
}

async function trainModelNow() {
  const st = document.getElementById("bt-status");
  st.textContent = `Обучаю ансамбль ML на свежих свечах (${state.tf})... это займёт 5–15 сек.`;
  try {
    const res = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ timeframe: state.tf, horizon: state.horizon }),
    });
    if (!res.ok) throw new Error("Ошибка обучения модели");
    const data = await res.json();
    const m = data.meta.metrics;
    st.textContent = `Модель обучена на ${data.meta.train_samples} свечах (${data.meta.used_pairs.length} пар). Тест-винрейт: ${m.winrate}%`;
    document.getElementById("bt-winrate").textContent = `${m.winrate}%`;
    document.getElementById("bt-counts").textContent = `${m.filtered_trades} (${m.wins}✅ / ${m.losses}❌)`;
    document.getElementById("bt-pnl").textContent = `${m.net_profit_demo >= 0 ? "+" : ""}$${m.net_profit_demo}`;
    drawEquityCurve(m.equity_curve);
    showToast("ML-модель успешно обучена!");
    loadActivePair();
  } catch (err) {
    st.textContent = err.message;
  }
}

async function loadDemoTrades() {
  try {
    const res = await fetch(`/api/trades?user_id=${encodeURIComponent(USER_ID)}`);
    const data = await res.json();
    document.getElementById("demo-balance").textContent = `$${data.balance.toFixed(2)}`;
    const pnlEl = document.getElementById("demo-pnl");
    pnlEl.textContent = `${data.total_pnl >= 0 ? "+" : ""}$${data.total_pnl.toFixed(2)}`;
    pnlEl.style.color = data.total_pnl >= 0 ? "var(--call)" : "var(--put)";
    document.getElementById("demo-winrate").textContent = `${data.winrate}%`;
    document.getElementById("demo-wl").textContent = `${data.wins} / ${data.losses}`;

    const list = document.getElementById("trades-list");
    if (!data.trades.length) {
      list.innerHTML = `<div class="empty-state">Пока нет демо-сделок. Открой сделку во вкладке «Сигнал».</div>`;
      return;
    }
    const now = Math.floor(Date.now() / 1000);
    list.innerHTML = data.trades
      .map((t) => {
        const rem = Math.max(0, t.expires_at - now);
        const statusTxt =
          t.status === "OPEN"
            ? `⏳ ${Math.floor(rem / 60)}:${String(rem % 60).padStart(2, "0")}`
            : t.status === "WIN"
            ? `✅ +$${t.pnl}`
            : t.status === "LOSS"
            ? `❌ -$${Math.abs(t.pnl)}`
            : `➖ $0`;
        return `
          <div class="trade-item">
            <div>
              <strong>${t.pair} · ${t.direction}</strong>
              <div class="trade-meta">Вход: ${t.entry_price}${t.exit_price ? ` → ${t.exit_price}` : ""} · $${t.stake} (${t.expiration_minutes}м)</div>
            </div>
            <div class="status-${t.status}">${statusTxt}</div>
          </div>`;
      })
      .join("");
  } catch (_) {}
}

function switchTab(tab) {
  document.querySelectorAll(".tab-view").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
  document.getElementById(`tab-${tab}`).classList.add("active");
  document.querySelector(`.nav-btn[data-tab="${tab}"]`).classList.add("active");
  if (tab === "demo") loadDemoTrades();
  if (tab === "scanner") runScanner();
}

function bindEvents() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      switchTab(btn.dataset.tab);
    });
  });

  document.querySelectorAll("#market-filter .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.market = btn.dataset.market;
      document.querySelectorAll("#market-filter .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderPairs();
      loadActivePair();
    });
  });

  document.querySelectorAll("#tf-chips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.tf = btn.dataset.tf;
      document.querySelectorAll("#tf-chips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadActivePair();
    });
  });

  document.querySelectorAll("#horizon-chips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.horizon = Number(btn.dataset.h);
      document.querySelectorAll("#horizon-chips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadActivePair();
    });
  });

  document.querySelectorAll("#stake-chips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.stake = Number(btn.dataset.stake);
      document.querySelectorAll("#stake-chips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  document.querySelectorAll("#mode-chips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.mode = btn.dataset.mode;
      document.querySelectorAll("#mode-chips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadActivePair();
    });
  });

  document.getElementById("btn-find-best").addEventListener("click", async () => {
    haptic("medium");
    showToast("Ищу лучший активный сигнал...");
    try {
      const res = await fetch(`/api/scan?tf=${state.tf}&horizon=${state.horizon}&market=${state.market}&mode=${state.mode}`);
      const data = await res.json();
      const best = data.results.find((r) => r.direction !== "WAIT") || data.results[0];
      if (best) {
        state.pair = best.pair;
        renderPairs();
        await loadActivePair();
        showToast(`${best.pair}: ${best.direction} (${best.confidence}%)`);
      }
    } catch (_) {
      showToast("Не удалось просканировать рынок");
    }
  });

  document.getElementById("btn-refresh").addEventListener("click", () => {
    haptic("light");
    loadActivePair();
  });
  document.getElementById("btn-demo-call").addEventListener("click", () => openDemoTrade("CALL"));
  document.getElementById("btn-demo-put").addEventListener("click", () => openDemoTrade("PUT"));
  document.getElementById("btn-run-scan").addEventListener("click", runScanner);
  document.getElementById("btn-run-bt").addEventListener("click", runBacktest);
  document.getElementById("btn-train-ml").addEventListener("click", trainModelNow);
  document.getElementById("btn-reset-demo").addEventListener("click", async () => {
    await fetch(`/api/trades/reset?user_id=${encodeURIComponent(USER_ID)}`, { method: "POST" });
    showToast("Демо-счёт сброшен до $1000");
    loadDemoTrades();
  });
}

async function boot() {
  initChart();
  bindEvents();
  const res = await fetch("/api/pairs");
  const data = await res.json();
  state.pairs = data.pairs;
  renderPairs();
  await loadActivePair();
  loadDemoTrades();

  // Auto-refresh active chart/signal every 10s & demo countdown every 5s
  setInterval(() => {
    if (document.getElementById("tab-signal").classList.contains("active")) {
      loadActivePair();
    }
  }, 10000);

  setInterval(() => {
    if (document.getElementById("tab-demo").classList.contains("active")) {
      loadDemoTrades();
    }
  }, 5000);
}

boot();
