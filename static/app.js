// Telegram Mini App integration
const tg = window.Telegram?.WebApp;
if (tg) {
  tg.ready();
  tg.expand();
  try {
    tg.setHeaderColor("#060913");
    tg.setBackgroundColor("#060913");
  } catch (_) {}
}

const USER_ID = tg?.initDataUnsafe?.user?.id ? String(tg.initDataUnsafe.user.id) : "web";

// Rich visual metadata for each asset (icon, gradient, human label)
const ASSET_META = {
  "BTC/USD": { icon: "₿", bg: "linear-gradient(135deg,#f59e0b,#ea580c)", label: "Bitcoin" },
  "ETH/USD": { icon: "Ξ", bg: "linear-gradient(135deg,#6366f1,#4f46e5)", label: "Ethereum" },
  "SOL/USD": { icon: "◎", bg: "linear-gradient(135deg,#14b8a6,#8b5cf6)", label: "Solana" },
  "XRP/USD": { icon: "✕", bg: "linear-gradient(135deg,#334155,#0f172a)", label: "Ripple" },
  "BNB/USD": { icon: "◈", bg: "linear-gradient(135deg,#eab308,#ca8a04)", label: "BNB" },
  "LTC/USD": { icon: "Ł", bg: "linear-gradient(135deg,#64748b,#475569)", label: "Litecoin" },
  "DOGE/USD": { icon: "Ð", bg: "linear-gradient(135deg,#facc15,#d97706)", label: "Dogecoin" },
  "ADA/USD": { icon: "₳", bg: "linear-gradient(135deg,#2563eb,#1d4ed8)", label: "Cardano" },
  "AVAX/USD": { icon: "▲", bg: "linear-gradient(135deg,#ef4444,#b91c1c)", label: "Avalanche" },
  "LINK/USD": { icon: "⬡", bg: "linear-gradient(135deg,#3b82f6,#1e40af)", label: "Chainlink" },
  "DOT/USD": { icon: "●", bg: "linear-gradient(135deg,#ec4899,#be185d)", label: "Polkadot" },
  "EUR/USD": { icon: "€", bg: "linear-gradient(135deg,#2563eb,#0284c7)", label: "Euro / US Dollar" },
  "GBP/USD": { icon: "£", bg: "linear-gradient(135deg,#7c3aed,#4338ca)", label: "British Pound / USD" },
  "USD/JPY": { icon: "¥", bg: "linear-gradient(135deg,#e11d48,#9f1239)", label: "US Dollar / Yen" },
  "AUD/USD": { icon: "A$", bg: "linear-gradient(135deg,#0d9488,#0f766e)", label: "Australian Dollar / USD" },
  "USD/CAD": { icon: "C$", bg: "linear-gradient(135deg,#dc2626,#991b1b)", label: "US Dollar / CAD" },
  "EUR/JPY": { icon: "€¥", bg: "linear-gradient(135deg,#0ea5e9,#6366f1)", label: "Euro / Japanese Yen" },
  "EUR/USD OTC": { icon: "€", bg: "linear-gradient(135deg,#f59e0b,#2563eb)", label: "Pocket Option OTC" },
  "GBP/USD OTC": { icon: "£", bg: "linear-gradient(135deg,#f59e0b,#7c3aed)", label: "Pocket Option OTC" },
  "USD/JPY OTC": { icon: "¥", bg: "linear-gradient(135deg,#f59e0b,#e11d48)", label: "Pocket Option OTC" },
  "AUD/USD OTC": { icon: "A$", bg: "linear-gradient(135deg,#f59e0b,#0d9488)", label: "Pocket Option OTC" },
  "USD/CAD OTC": { icon: "C$", bg: "linear-gradient(135deg,#f59e0b,#dc2626)", label: "Pocket Option OTC" },
  "EUR/JPY OTC": { icon: "€¥", bg: "linear-gradient(135deg,#f59e0b,#6366f1)", label: "Pocket Option OTC" },
  "AUD/CAD OTC": { icon: "AC", bg: "linear-gradient(135deg,#f59e0b,#059669)", label: "Pocket Option OTC" },
  "CHF/JPY OTC": { icon: "₣¥", bg: "linear-gradient(135deg,#f59e0b,#0284c7)", label: "Pocket Option OTC" },
  "BTC/USD OTC": { icon: "₿", bg: "linear-gradient(135deg,#f59e0b,#ea580c)", label: "Bitcoin OTC (PO)" },
  "ETH/USD OTC": { icon: "Ξ", bg: "linear-gradient(135deg,#f59e0b,#6366f1)", label: "Ethereum OTC (PO)" },
};

function getAssetMeta(pair, pairObj = null) {
  if (ASSET_META[pair]) return ASSET_META[pair];
  const cat = pairObj?.category || pairObj?.market || "";
  if (cat.includes("crypto")) {
    return { icon: "₿", bg: "linear-gradient(135deg,#f59e0b,#6366f1)", label: "Криптовалюта" };
  }
  if (cat === "stock") {
    return { icon: "📈", bg: "linear-gradient(135deg,#0ea5e9,#2563eb)", label: "Акция" };
  }
  if (cat === "commodity") {
    return { icon: "🥇", bg: "linear-gradient(135deg,#eab308,#b45309)", label: "Сырьё" };
  }
  if (cat === "index") {
    return { icon: "🏛", bg: "linear-gradient(135deg,#8b5cf6,#4f46e5)", label: "Индекс" };
  }
  const clean = pair.replace(" OTC", "").slice(0, 3);
  return {
    icon: clean.slice(0, 2),
    bg: pairObj?.is_otc ? "linear-gradient(135deg,#f59e0b,#2563eb)" : "linear-gradient(135deg,#3b82f6,#06b6d4)",
    label: pairObj?.is_otc ? "Pocket Option OTC" : "Валютная пара",
  };
}

const state = {
  pairs: [],
  livePoCatalog: false,
  modalMarket: "currency",
  scannerMarket: "all",
  pair: "BTC/USD",
  tf: "1m",
  horizon: 3,
  mode: "strict",
  strategy: "ai_pro",
  stake: 10,
  lastSignal: null,
  signalCountdown: 0,
  countdownTimer: null,
  isAnalyzing: false,
  huntActive: false,
  huntTimer: null,
  huntAttempt: 0,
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

function hapticNotify(type = "success") {
  try {
    tg?.HapticFeedback?.notificationOccurred(type);
  } catch (_) {}
}

async function copyPairName(pairName) {
  const text = pairName || state.lastSignal?.pair || state.pair;
  if (!text) return;
  let ok = false;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      ok = true;
    }
  } catch (_) {}

  if (!ok) {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      ok = true;
    } catch (_) {}
  }

  if (ok) {
    haptic("light");
    const btn = document.getElementById("btn-copy-pair");
    const lbl = document.getElementById("btn-copy-pair-text");
    if (btn && lbl) {
      btn.classList.add("copied");
      lbl.textContent = "Скопировано ✓";
      clearTimeout(btn._t);
      btn._t = setTimeout(() => {
        btn.classList.remove("copied");
        lbl.textContent = "Копировать";
      }, 1800);
    }
    showToast(`📋 Скопировано: ${text}`);
  } else {
    showToast("Не удалось скопировать");
  }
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
    height: 210,
    layout: {
      background: { color: "#090f1d" },
      textColor: "#8a99b8",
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

function updateAssetTriggerUI() {
  const pairObj = state.pairs.find((p) => p.name === state.pair);
  const market = pairObj ? pairObj.market : "currency";
  const meta = getAssetMeta(state.pair, pairObj);

  const iconEl = document.getElementById("active-asset-icon");
  iconEl.textContent = meta.icon;
  iconEl.style.background = meta.bg;

  document.getElementById("active-pair-name").textContent = state.pair;
  const tagEl = document.getElementById("active-market-tag");
  const payoutTxt = pairObj?.payout ? ` · ${pairObj.payout}%` : "";
  if (pairObj?.is_otc) {
    tagEl.textContent = `OTC${payoutTxt}`;
    tagEl.className = "market-tag otc";
  } else if (market === "crypto") {
    tagEl.textContent = `Крипта${payoutTxt}`;
    tagEl.className = "market-tag crypto";
  } else if (market === "other") {
    tagEl.textContent = `${meta.label}${payoutTxt}`;
    tagEl.className = "market-tag forex";
  } else {
    tagEl.textContent = `Валюта${payoutTxt}`;
    tagEl.className = "market-tag forex";
  }

  document.getElementById("active-pair-sub").textContent = `${meta.label} · Нажми, чтобы сменить актив`;
  document.getElementById("chart-pair").textContent = state.pair;
  document.getElementById("bt-pair-lbl").textContent = state.pair;
  document.getElementById("standby-pair").textContent = state.pair;
}

function updateTfHint() {
  const isSec = state.tf.endsWith("s");
  let lbl = "";
  if (isSec) {
    const secs = parseInt(state.tf, 10) * state.horizon;
    lbl = `Турбо ${secs} сек · Свечи ${state.tf}`;
  } else {
    const mins = state.tf === "1m" ? state.horizon : state.tf === "5m" ? 5 * state.horizon : 15 * state.horizon;
    lbl = `Pocket Option ${mins} мин · ML ✓`;
  }
  document.getElementById("tf-hint").textContent = lbl;
  if (state.chart) {
    state.chart.applyOptions({ timeScale: { timeVisible: true, secondsVisible: isSec } });
  }
}

function playSignalChime() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    [587.33, 880].forEach((freq, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + i * 0.11);
      gain.gain.setValueAtTime(0.001, now + i * 0.11);
      gain.gain.exponentialRampToValueAtTime(0.14, now + i * 0.11 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + i * 0.11 + 0.24);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + i * 0.11);
      osc.stop(now + i * 0.11 + 0.25);
    });
  } catch (_) {}
}

function stopHunt() {
  state.huntActive = false;
  clearTimeout(state.huntTimer);
  state.huntTimer = null;
  state.isAnalyzing = false;
  const btn = document.getElementById("btn-get-signal");
  if (btn) btn.disabled = false;
  document.getElementById("hunt-meta")?.classList.add("hidden");
  document.getElementById("btn-stop-hunt")?.classList.add("hidden");
}

function showStandby() {
  stopHunt();
  clearInterval(state.countdownTimer);
  document.getElementById("signal-standby").classList.remove("hidden");
  document.getElementById("signal-loading").classList.add("hidden");
  document.getElementById("signal-result").classList.add("hidden");
  const card = document.getElementById("signal-card");
  card.className = "card glass signal-card";
  document.getElementById("ambient-glow").className = "ambient-glow";
}

function renderModalList() {
  const listEl = document.getElementById("asset-list");
  const q = document.getElementById("asset-search").value.trim().toLowerCase();

  const filtered = state.pairs.filter((p) => {
    if (state.modalMarket !== "all") {
      if (state.modalMarket === "currency") {
        if (p.market !== "currency" && p.market !== "forex" && p.market !== "otc") return false;
      } else if (p.market !== state.modalMarket) {
        return false;
      }
    }
    if (!q) return true;
    const meta = getAssetMeta(p.name, p);
    return (
      p.name.toLowerCase().includes(q) ||
      (p.symbol && p.symbol.toLowerCase().includes(q)) ||
      meta.label.toLowerCase().includes(q)
    );
  });

  if (!filtered.length) {
    listEl.innerHTML = `<div class="empty-state">Ничего не найдено по запросу «${q}»</div>`;
    return;
  }

  listEl.innerHTML = filtered
    .map((p) => {
      const meta = getAssetMeta(p.name, p);
      const isAct = p.name === state.pair;
      const catMap = {
        currency: "Валюта",
        cryptocurrency: "Крипта",
        crypto: "Крипта",
        stock: "Акция",
        commodity: "Сырьё",
        index: "Индекс",
      };
      const catLbl = catMap[p.category || p.market] || meta.label;
      const otcSuffix = p.is_otc ? " · OTC" : "";
      const payoutHtml = p.payout ? `<span class="payout-pill">${p.payout}%</span>` : "";
      return `
        <button class="asset-option ${isAct ? "active" : ""}" data-pair="${p.name}" type="button">
          <div class="asset-opt-left">
            <div class="asset-opt-icon" style="background:${meta.bg}">${meta.icon}</div>
            <div>
              <div class="asset-opt-name">${p.name}</div>
              <div class="asset-opt-desc">${catLbl}${otcSuffix}</div>
            </div>
          </div>
          <div class="asset-opt-right">
            ${payoutHtml}
            ${isAct ? '<span class="asset-opt-check">✓</span>' : ""}
          </div>
        </button>`;
    })
    .join("");

  listEl.querySelectorAll(".asset-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("medium");
      state.pair = btn.dataset.pair;
      closeAssetModal();
      updateAssetTriggerUI();
      showStandby();
      loadChartOnly();
    });
  });
}

function openAssetModal() {
  haptic("light");
  const modal = document.getElementById("asset-modal");
  document.getElementById("asset-search").value = "";
  renderModalList();
  modal.classList.remove("hidden");
}

function closeAssetModal() {
  document.getElementById("asset-modal").classList.add("hidden");
}

async function loadChartOnly() {
  try {
    const res = await fetch(`/api/candles?pair=${encodeURIComponent(state.pair)}&tf=${state.tf}&limit=100`);
    if (!res.ok) return;
    const cData = await res.json();
    document.getElementById("data-source").textContent = `Источник: ${cData.source}`;
    if (cData.candles && cData.candles.length) {
      const last = cData.candles[cData.candles.length - 1];
      document.getElementById("chart-price").textContent = last.close;
      document.getElementById("active-pair-price").textContent = last.close;
    }
    state.candleSeries.setData(cData.candles);
    state.ema9Series.setData(cData.ema9);
    state.ema21Series.setData(cData.ema21);
    state.chart.timeScale().fitContent();
  } catch (_) {}
}

async function requestFreshSignal() {
  if (state.isAnalyzing || state.huntActive) return;
  haptic("medium");

  // In "strict" (Автопоиск сильного) mode, actively hunt until a strong CALL/PUT is found — never stop on WAIT!
  if (state.mode === "strict") {
    startAutoHunt();
    return;
  }

  state.isAnalyzing = true;
  const btn = document.getElementById("btn-get-signal");
  btn.disabled = true;

  document.getElementById("signal-standby").classList.add("hidden");
  document.getElementById("signal-result").classList.add("hidden");
  document.getElementById("signal-loading").classList.remove("hidden");
  document.getElementById("loading-title").textContent = `Анализирую ${state.pair}...`;
  document.getElementById("loading-sub").textContent = "Свежие котировки · RSI(7) · Серия свечей · Bollinger";
  document.getElementById("hunt-meta").classList.add("hidden");
  document.getElementById("btn-stop-hunt").classList.add("hidden");

  try {
    const [candlesRes, sigRes] = await Promise.all([
      fetch(`/api/candles?pair=${encodeURIComponent(state.pair)}&tf=${state.tf}&limit=100`),
      fetch(
        `/api/signal?pair=${encodeURIComponent(state.pair)}&tf=${state.tf}&horizon=${state.horizon}&mode=always&strategy=${state.strategy}&fresh=true`
      ),
    ]);
    if (!sigRes.ok) {
      let errMsg = "Не удалось получить свежие котировки";
      try {
        const errJson = await sigRes.json();
        if (errJson?.detail) errMsg = errJson.detail;
      } catch (_) {}
      throw new Error(errMsg);
    }
    if (!candlesRes.ok) {
      throw new Error("Не удалось загрузить график");
    }

    const cData = await candlesRes.json();
    const sData = await sigRes.json();
    state.lastSignal = sData;

    document.getElementById("data-source").textContent = `Источник: ${cData.source}`;
    document.getElementById("chart-price").textContent = sData.price;
    document.getElementById("active-pair-price").textContent = sData.price;

    state.candleSeries.setData(cData.candles);
    state.ema9Series.setData(cData.ema9);
    state.ema21Series.setData(cData.ema21);
    state.chart.timeScale().fitContent();

    renderSignal(sData);
    hapticNotify("success");
  } catch (err) {
    showStandby();
    showToast(err.message || "Ошибка анализа");
    hapticNotify("error");
  } finally {
    state.isAnalyzing = false;
    btn.disabled = false;
  }
}

async function startAutoHunt() {
  stopHunt();
  state.huntActive = true;
  state.huntAttempt = 0;

  const btn = document.getElementById("btn-get-signal");
  btn.disabled = true;

  const pairObj = state.pairs.find((p) => p.name === state.pair);
  const activeMarket = pairObj ? pairObj.market : "all";
  const marketLabels = {
    currency: "валютным парам PO",
    crypto: "крипто-парам PO",
    other: "акциям и сырью PO",
    otc: "OTC-парам PO",
    forex: "Forex-парам",
  };
  const marketLabel = marketLabels[activeMarket] || "открытым парам PO";

  document.getElementById("signal-standby").classList.add("hidden");
  document.getElementById("signal-result").classList.add("hidden");
  document.getElementById("signal-loading").classList.remove("hidden");
  document.getElementById("loading-title").textContent = `📡 Ищу сильный сигнал...`;
  document.getElementById("loading-sub").textContent = `Радар сканирует по всем ${marketLabel} каждые 4 сек (без «Ожидания»)`;
  document.getElementById("hunt-meta").classList.remove("hidden");
  document.getElementById("btn-stop-hunt").classList.remove("hidden");

  const step = async () => {
    if (!state.huntActive) return;
    state.huntAttempt += 1;
    const metaEl = document.getElementById("hunt-meta");
    metaEl.textContent = `Скан #${state.huntAttempt} · проверяю ${state.pair} и все пары (${activeMarket.toUpperCase()})...`;

    try {
      // 1. Check current selected pair first
      const curRes = await fetch(
        `/api/signal?pair=${encodeURIComponent(state.pair)}&tf=${state.tf}&horizon=${state.horizon}&mode=strict&strategy=${state.strategy}&fresh=true`
      );
      if (curRes.ok) {
        const curSig = await curRes.json();
        if (curSig.direction !== "WAIT") {
          await deliverHuntedSignal(curSig);
          return;
        }
      }

      if (!state.huntActive) return;

      // 2. Scan all pairs in the same market for an active strong signal
      const scanRes = await fetch(
        `/api/scan?tf=${state.tf}&horizon=${state.horizon}&market=${activeMarket}&mode=strict&strategy=${state.strategy}&fresh=true`
      );
      if (scanRes.ok) {
        const scanData = await scanRes.json();
        const found = (scanData.results || []).find((r) => r.direction !== "WAIT");
        if (found) {
          state.pair = found.pair;
          updateAssetTriggerUI();
          await deliverHuntedSignal(found);
          return;
        }
        const closest = (scanData.results || [])[0];
        if (closest) {
          metaEl.textContent = `Скан #${state.huntAttempt} · ждём экстремум · ближе всех ${closest.pair} (${closest.confidence}%)`;
        } else {
          metaEl.textContent = `Скан #${state.huntAttempt} · жду сильный сигнал...`;
        }
      }
    } catch (_) {
      metaEl.textContent = `Скан #${state.huntAttempt} · повторная проверка через 4 сек...`;
    }

    if (state.huntActive) {
      state.huntTimer = setTimeout(step, 4000);
    }
  };

  step();
}

async function deliverHuntedSignal(sData) {
  stopHunt();
  state.lastSignal = sData;
  document.getElementById("chart-price").textContent = sData.price;
  document.getElementById("active-pair-price").textContent = sData.price;
  document.getElementById("data-source").textContent = `Источник: ${sData.source}`;
  renderSignal(sData);
  loadChartOnly();
  playSignalChime();
  hapticNotify("success");
  showToast(`🔥 Найден сильный сигнал: ${sData.pair} → ${sData.direction} (${sData.confidence}%)`);
}

function startSignalCountdown(seconds = 60) {
  clearInterval(state.countdownTimer);
  state.signalCountdown = seconds;
  const el = document.getElementById("sig-timer");
  const update = () => {
    if (state.signalCountdown <= 0) {
      el.textContent = "↻ Обнови";
      clearInterval(state.countdownTimer);
      return;
    }
    const m = Math.floor(state.signalCountdown / 60);
    const s = String(state.signalCountdown % 60).padStart(2, "0");
    el.textContent = `⏱ ${m}:${s}`;
    state.signalCountdown -= 1;
  };
  update();
  state.countdownTimer = setInterval(update, 1000);
}

function renderSignal(s) {
  document.getElementById("signal-standby").classList.add("hidden");
  document.getElementById("signal-loading").classList.add("hidden");
  document.getElementById("signal-result").classList.remove("hidden");

  const card = document.getElementById("signal-card");
  card.className = `card glass signal-card state-${s.direction}`;
  document.getElementById("ambient-glow").className = `ambient-glow glow-${s.direction}`;

  const dirEl = document.getElementById("sig-direction");
  const strEl = document.getElementById("sig-strength");
  const arcEl = document.getElementById("sig-gauge-arc");

  dirEl.className = `signal-dir ${s.direction}`;
  strEl.className = `strength-pill ${s.direction}`;

  if (s.direction === "CALL") {
    dirEl.textContent = "▲ ВВЕРХ (CALL)";
    strEl.textContent =
      s.signal_strength === "STRONG"
        ? "СИЛЬНЫЙ СИГНАЛ"
        : s.signal_strength === "WEAK"
        ? "УМЕРЕННЫЙ CALL"
        : "СИГНАЛ CALL";
    arcEl.style.stroke = "#10b981";
  } else if (s.direction === "PUT") {
    dirEl.textContent = "▼ ВНИЗ (PUT)";
    strEl.textContent =
      s.signal_strength === "STRONG"
        ? "СИЛЬНЫЙ СИГНАЛ"
        : s.signal_strength === "WEAK"
        ? "УМЕРЕННЫЙ PUT"
        : "СИГНАЛ PUT";
    arcEl.style.stroke = "#f43f5e";
  } else {
    dirEl.textContent = "⏸ ОЖИДАНИЕ";
    strEl.textContent = "ЛУЧШЕ ПОДОЖДАТЬ";
    arcEl.style.stroke = "#f59e0b";
  }

  const expLabel = s.expiration_label || `${s.expiration_minutes} мин`;
  document.getElementById("sig-pair-line").textContent = `${s.pair} · ${expLabel} · ${s.strategy_name || ""}`;

  // Circular gauge (circumference = 2 * pi * 33 ≈ 207.3)
  const conf = Math.min(100, Math.max(0, Number(s.confidence) || 0));
  document.getElementById("sig-confidence").textContent = `${conf.toFixed(1)}%`;
  const offset = 207.3 - (207.3 * conf) / 100;
  requestAnimationFrame(() => {
    arcEl.style.strokeDashoffset = offset.toFixed(1);
  });

  startSignalCountdown(s.expiration_seconds && s.expiration_seconds < 60 ? s.expiration_seconds : 60);

  // Wait explanation box
  const waitBox = document.getElementById("sig-wait-box");
  if (s.direction === "WAIT" && s.wait_reason) {
    document.getElementById("sig-wait-reason").textContent = s.wait_reason;
    waitBox.classList.remove("hidden");
  } else {
    waitBox.classList.add("hidden");
  }

  // Warning
  const warnEl = document.getElementById("sig-warning");
  if (s.warning && s.direction !== "WAIT") {
    warnEl.textContent = `⚠️ ${s.warning}`;
    warnEl.classList.remove("hidden");
  } else {
    warnEl.classList.add("hidden");
  }

  // Telemetry
  document.getElementById("sig-entry").textContent = s.price;
  document.getElementById("sig-exp").textContent = s.expiration_label || `${s.expiration_minutes} мин`;
  document.getElementById("sig-ml").textContent = s.ml_ready ? `${s.ml_prob_up}%` : "—";

  const trendEl = document.getElementById("sig-trend");
  if (s.trend_htf === "UP") {
    trendEl.textContent = "↗ Рост";
    trendEl.style.color = "var(--call-bright)";
  } else if (s.trend_htf === "DOWN") {
    trendEl.textContent = "↘ Падение";
    trendEl.style.color = "var(--put-bright)";
  } else {
    trendEl.textContent = "→ Флэт";
    trendEl.style.color = "var(--wait)";
  }

  document.getElementById("sig-support").textContent = s.support ?? "—";
  document.getElementById("sig-resistance").textContent = s.resistance ?? "—";
  document.getElementById("sig-tech").textContent = `${s.tech_score > 0 ? "+" : ""}${s.tech_score} / ${s.tech_max}`;

  // Indicators
  const indList = document.getElementById("ind-list");
  indList.innerHTML = s.indicators
    .map(
      (ind) => `
      <div class="ind-row">
        <div>
          <div class="ind-name">${ind.name}</div>
          <div class="ind-detail">${ind.detail}</div>
        </div>
        <span class="badge ${ind.bias}">${ind.bias === "CALL" ? "ВВЕРХ" : ind.bias === "PUT" ? "ВНИЗ" : "НЕЙТР."}</span>
      </div>`
    )
    .join("");
}

async function findBestSignal() {
  haptic("medium");
  showToast("Сканирую пары, ищу самый точный сигнал...");
  try {
    const res = await fetch(
      `/api/scan?tf=${state.tf}&horizon=${state.horizon}&market=all&mode=${state.mode}&strategy=${state.strategy}`
    );
    if (!res.ok) throw new Error("Ошибка сканера");
    const data = await res.json();
    const best = data.results.find((r) => r.direction !== "WAIT") || data.results[0];
    if (!best) {
      showToast("Нет доступных пар");
      return;
    }
    state.pair = best.pair;
    updateAssetTriggerUI();
    await requestFreshSignal();
    showToast(
      best.direction !== "WAIT"
        ? `Найдено: ${best.pair} → ${best.direction} (${best.confidence}%)`
        : `Сейчас активных сигналов нет (лучшая: ${best.pair})`
    );
  } catch (err) {
    showToast(err.message || "Не удалось просканировать рынок");
  }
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
    hapticNotify("success");
    loadDemoTrades();
  } catch (err) {
    showToast(err.message);
  }
}

async function runScanner() {
  const list = document.getElementById("scanner-list");
  list.innerHTML = `<div class="empty-state">Сканирую рынок (${state.tf})...</div>`;
  try {
    const res = await fetch(
      `/api/scan?tf=${state.tf}&horizon=${state.horizon}&market=${state.scannerMarket}&mode=${state.mode}&strategy=${state.strategy}`
    );
    const data = await res.json();
    if (!data.results.length) {
      list.innerHTML = `<div class="empty-state">Нет доступных пар</div>`;
      return;
    }
    list.innerHTML = data.results
      .map((r) => {
        const meta = getAssetMeta(r.pair);
        const dirText = r.direction === "CALL" ? "▲ CALL" : r.direction === "PUT" ? "▼ PUT" : "⏸ WAIT";
        return `
        <div class="scan-row" data-pair="${r.pair}">
          <div class="scan-left">
            <div class="scan-ico" style="background:${meta.bg}">${meta.icon}</div>
            <div>
              <strong>${r.pair}</strong>
              <div class="trade-meta">Цена: ${r.price} · ML: ${r.ml_prob_up}% · Тех: ${r.tech_score > 0 ? "+" : ""}${r.tech_score}/${r.tech_max}</div>
            </div>
          </div>
          <div style="text-align:right">
            <span class="badge ${r.direction}">${dirText}</span>
            <div class="trade-meta">${r.confidence}%</div>
          </div>
        </div>`;
      })
      .join("");

    list.querySelectorAll(".scan-row").forEach((row) => {
      row.addEventListener("click", () => {
        haptic("light");
        state.pair = row.dataset.pair;
        updateAssetTriggerUI();
        switchTab("signal");
        requestFreshSignal();
      });
    });
  } catch (_) {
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
  const areaCoords = `0,${H} ${coords.join(" ")} ${W},${H}`;

  svg.innerHTML = `
    <defs>
      <linearGradient id="eqGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${color}" stop-opacity="0.32" />
        <stop offset="100%" stop-color="${color}" stop-opacity="0" />
      </linearGradient>
    </defs>
    <line x1="0" y1="${baseLineY.toFixed(1)}" x2="${W}" y2="${baseLineY.toFixed(1)}" stroke="rgba(255,255,255,0.16)" stroke-dasharray="4 4" />
    <polygon fill="url(#eqGrad)" points="${areaCoords}" />
    <polyline fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round" points="${coords.join(" ")}" />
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
    st.textContent = `Готово (${data.source}, ${m.test_samples} свечей, экспирация ${data.expiration_minutes} мин)`;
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
  st.textContent = `Обучаю ансамбль ML на свежих свечах (${state.tf})... 5–15 сек.`;
  try {
    const res = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ timeframe: state.tf, horizon: state.horizon }),
    });
    if (!res.ok) throw new Error("Ошибка обучения модели");
    const data = await res.json();
    const m = data.meta.metrics;
    st.textContent = `Обучена на ${data.meta.train_samples} свечах (${data.meta.used_pairs.length} пар). Винрейт: ${m.winrate}%`;
    document.getElementById("bt-winrate").textContent = `${m.winrate}%`;
    document.getElementById("bt-counts").textContent = `${m.filtered_trades} (${m.wins}✅ / ${m.losses}❌)`;
    document.getElementById("bt-pnl").textContent = `${m.net_profit_demo >= 0 ? "+" : ""}$${m.net_profit_demo}`;
    drawEquityCurve(m.equity_curve);
    showToast("ML-модель успешно обучена!");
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
    pnlEl.textContent = `${data.total_pnl >= 0 ? "+" : ""}$${data.total_pnl.toFixed(2)} за всё время`;
    pnlEl.style.color = data.total_pnl >= 0 ? "var(--call-bright)" : "var(--put-bright)";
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

async function refreshPoStatus() {
  try {
    const res = await fetch("/api/po/status");
    if (!res.ok) return;
    const st = await res.json();
    const pill = document.getElementById("btn-open-ssid");
    const pillText = document.getElementById("po-pill-text");
    const box = document.getElementById("ssid-status-box");

    if (st.authenticated) {
      pill.classList.add("connected");
      pillText.textContent = `PO ${st.mode.toUpperCase()}`;
      box.className = "ssid-status-box ok";
      box.textContent = `🟢 Подключено к Pocket Option (${st.mode.toUpperCase()}) · OTC-котировки активны`;
    } else if (st.error) {
      pill.classList.remove("connected");
      pillText.textContent = "PO SSID";
      box.className = "ssid-status-box err";
      box.textContent = `⚠️ ${st.error}`;
    } else {
      pill.classList.remove("connected");
      pillText.textContent = "PO SSID";
      box.className = "ssid-status-box";
      box.textContent = "Статус: не подключён (вставь Demo SSID для OTC-котировок)";
    }
  } catch (_) {}
}

async function submitSsid() {
  const input = document.getElementById("ssid-input");
  const raw = input.value.trim();
  if (!raw) {
    showToast("Вставь строку SSID из DevTools");
    return;
  }
  const btn = document.getElementById("btn-save-ssid");
  const txt = document.getElementById("btn-save-ssid-text");
  btn.disabled = true;
  txt.textContent = "⏳ Подключаюсь к Pocket Option...";
  try {
    const res = await fetch("/api/po/ssid", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ssid: raw }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Ошибка SSID");
    await refreshPoStatus();
    if (data.ok) {
      input.value = "";
      document.getElementById("ssid-modal").classList.add("hidden");
      showToast("🟢 Pocket Option подключён! Загружаю открытые пары...");
      hapticNotify("success");
      await loadPairsCatalog();
    } else {
      showToast(data.status?.error || "Не удалось авторизоваться — проверь SSID");
      hapticNotify("warning");
    }
  } catch (err) {
    showToast(err.message || "Ошибка подключения");
    hapticNotify("error");
  } finally {
    btn.disabled = false;
    txt.textContent = "🔌 Подключить и проверить";
  }
}

function bindEvents() {
  // Bottom Nav
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      switchTab(btn.dataset.tab);
    });
  });

  // Asset Picker Modal
  document.getElementById("btn-open-picker").addEventListener("click", openAssetModal);
  document.getElementById("btn-close-picker").addEventListener("click", closeAssetModal);
  document.getElementById("asset-modal").addEventListener("click", (e) => {
    if (e.target.id === "asset-modal") closeAssetModal();
  });

  // Pocket Option SSID Modal
  document.getElementById("btn-open-ssid").addEventListener("click", () => {
    haptic("light");
    refreshPoStatus();
    document.getElementById("ssid-modal").classList.remove("hidden");
  });
  document.getElementById("btn-close-ssid").addEventListener("click", () => {
    document.getElementById("ssid-modal").classList.add("hidden");
  });
  document.getElementById("ssid-modal").addEventListener("click", (e) => {
    if (e.target.id === "ssid-modal") document.getElementById("ssid-modal").classList.add("hidden");
  });
  document.getElementById("btn-save-ssid").addEventListener("click", submitSsid);
  document.getElementById("asset-search").addEventListener("input", renderModalList);

  document.querySelectorAll("#modal-market-tabs .mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.modalMarket = btn.dataset.market;
      document.querySelectorAll("#modal-market-tabs .mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderModalList();
    });
  });

  // Expiration Presets (seconds + minutes)
  const allExpBtns = document.querySelectorAll("#exp-presets-sec .exp-btn, #exp-presets .exp-btn");
  allExpBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.tf = btn.dataset.tf;
      state.horizon = Number(btn.dataset.h);
      allExpBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");

      // Auto-select Turbo Scalp when choosing 5s/15s/30s for best accuracy
      if (state.tf.endsWith("s") && state.strategy !== "turbo_scalp") {
        state.strategy = "turbo_scalp";
        document.querySelectorAll("#strategy-chips .strat-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.strategy === "turbo_scalp");
        });
      }
      updateTfHint();
      loadChartOnly();
    });
  });

  // Strategy Selector
  document.querySelectorAll("#strategy-chips .strat-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.strategy = btn.dataset.strategy;
      document.querySelectorAll("#strategy-chips .strat-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  // Mode Filter
  document.querySelectorAll("#mode-chips .mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.mode = btn.dataset.mode;
      document.querySelectorAll("#mode-chips .mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  // Scanner Market Filter
  document.querySelectorAll("#scanner-market-filter .mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.scannerMarket = btn.dataset.market;
      document.querySelectorAll("#scanner-market-filter .mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      runScanner();
    });
  });

  // Primary Signal CTA & Find Best
  document.getElementById("btn-get-signal").addEventListener("click", requestFreshSignal);
  document.getElementById("btn-copy-pair").addEventListener("click", () => copyPairName());
  document.getElementById("sig-pair-line").addEventListener("click", () => copyPairName());
  document.getElementById("btn-stop-hunt").addEventListener("click", () => {
    haptic("light");
    showStandby();
    showToast("Автопоиск остановлен");
  });
  document.getElementById("btn-find-best").addEventListener("click", startAutoHunt);
  document.getElementById("btn-wait-find-best").addEventListener("click", startAutoHunt);

  // Stake Chips
  document.querySelectorAll("#stake-chips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      state.stake = Number(btn.dataset.stake);
      document.querySelectorAll("#stake-chips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  document.getElementById("btn-refresh").addEventListener("click", () => {
    haptic("light");
    loadChartOnly();
    showToast("График обновлён");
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

async function loadPairsCatalog() {
  const res = await fetch("/api/pairs");
  const data = await res.json();
  state.pairs = data.pairs || [];
  state.livePoCatalog = Boolean(data.live_po_catalog);
  if (state.pairs.length && !state.pairs.some((p) => p.name === state.pair)) {
    state.pair = state.pairs[0].name;
  }
  const subEl = document.getElementById("sheet-sub-text");
  if (subEl && state.livePoCatalog) {
    subEl.textContent = `Открыто сейчас на Pocket Option: ${state.pairs.length} активов (отсортировано по %)`;
  }
  updateAssetTriggerUI();
}

async function boot() {
  initChart();
  bindEvents();
  updateTfHint();
  try {
    await loadPairsCatalog();
    await loadChartOnly();
    loadDemoTrades();
    refreshPoStatus();
  } catch (_) {
    showToast("Не удалось подключиться к серверу");
  }

  // Keep live chart price fresh every 12s without overwriting the user's signal card
  setInterval(() => {
    if (document.getElementById("tab-signal").classList.contains("active")) {
      loadChartOnly();
    }
  }, 12000);

  setInterval(() => {
    if (document.getElementById("tab-demo").classList.contains("active")) {
      loadDemoTrades();
    }
  }, 5000);
}

boot();
