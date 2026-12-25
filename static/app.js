// Telegram Mini App integration
const tg = window.Telegram?.WebApp;
if (tg) {
  tg.ready();
  tg.expand();
  try {
    tg.setHeaderColor("#07090f");
    tg.setBackgroundColor("#07090f");
  } catch (_) {}
}

const USER_ID = tg?.initDataUnsafe?.user?.id ? String(tg.initDataUnsafe.user.id) : "web";

const state = {
  pairs: [],
  livePoCatalog: false,
  poMode: "demo",
  poAuthenticated: false,
  modalMarket: "currency",
  scannerMarket: "currency",
  pair: "Gold OTC",
  tf: "1m",
  horizon: 3,
  stake: Number(localStorage.getItem("po_stake") || 10),
  lastSignal: null,
  countdownTimer: null,
  guardTimer: null,
  signalCountdown: 0,
  huntActive: false,
  huntTimer: null,
  huntAttempt: 0,
  recentPairs: {}, // pair -> timestamp (3-min cooldown so radar doesn't repeat the same pair)
  chart: null,
  candleSeries: null,
  ema9Series: null,
  ema21Series: null,
};

function haptic(type = "light") {
  try { tg?.HapticFeedback?.impactOccurred(type); } catch (_) {}
}

function hapticNotify(type = "success") {
  try { tg?.HapticFeedback?.notificationOccurred(type); } catch (_) {}
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), 2400);
}

function playChime() {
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

async function copyPairName(pairName) {
  const text = pairName || state.lastSignal?.pair || state.pair;
  if (!text) return;
  let ok = false;
  try {
    if (navigator.clipboard?.writeText) {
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
    btn.classList.add("copied");
    lbl.textContent = "✓ Скопировано";
    clearTimeout(btn._t);
    btn._t = setTimeout(() => {
      btn.classList.remove("copied");
      lbl.textContent = "📋 Копировать";
    }, 1800);
    showToast(`Скопировано: ${text}`);
  }
}

function initChart() {
  const container = document.getElementById("chart-container");
  state.chart = LightweightCharts.createChart(container, {
    width: container.clientWidth,
    height: 185,
    layout: { background: { color: "#0b0f19" }, textColor: "#7d8aa6" },
    grid: {
      vertLines: { color: "rgba(255,255,255,0.03)" },
      horzLines: { color: "rgba(255,255,255,0.03)" },
    },
    rightPriceScale: { borderColor: "rgba(255,255,255,0.06)" },
    timeScale: { borderColor: "rgba(255,255,255,0.06)", timeVisible: true, secondsVisible: false },
  });

  state.candleSeries = state.chart.addCandlestickSeries({
    upColor: "#10b981",
    downColor: "#f43f5e",
    borderVisible: false,
    wickUpColor: "#10b981",
    wickDownColor: "#f43f5e",
  });
  state.ema9Series = state.chart.addLineSeries({ color: "#38bdf8", lineWidth: 1.5, priceLineVisible: false });
  state.ema21Series = state.chart.addLineSeries({ color: "#f59e0b", lineWidth: 1.5, priceLineVisible: false });

  window.addEventListener("resize", () => {
    if (state.chart) state.chart.applyOptions({ width: container.clientWidth });
  });
}

function updateAssetUI() {
  const pObj = state.pairs.find((p) => p.name === state.pair);
  document.getElementById("active-pair-name").textContent = state.pair;
  document.getElementById("chart-pair").textContent = state.pair;
  const tag = document.getElementById("active-payout-tag");
  if (pObj?.payout) {
    tag.textContent = `${pObj.payout}%`;
    tag.classList.remove("hidden");
  } else {
    tag.classList.add("hidden");
  }
}

async function loadChartOnly() {
  try {
    const res = await fetch(`/api/candles?pair=${encodeURIComponent(state.pair)}&tf=${state.tf}&limit=90`);
    if (!res.ok) return;
    const cData = await res.json();
    document.getElementById("data-source").textContent = cData.source;
    if (cData.candles?.length) {
      document.getElementById("active-pair-price").textContent = cData.candles[cData.candles.length - 1].close;
    }
    state.candleSeries.setData(cData.candles);
    state.ema9Series.setData(cData.ema9);
    state.ema21Series.setData(cData.ema21);
    state.chart.applyOptions({ timeScale: { timeVisible: true, secondsVisible: state.tf.endsWith("s") } });
    state.chart.timeScale().fitContent();
  } catch (_) {}
}

function stopHunt() {
  state.huntActive = false;
  clearTimeout(state.huntTimer);
  clearInterval(state.guardTimer);
  state.huntTimer = null;
  state.guardTimer = null;
  document.getElementById("btn-get-signal").disabled = false;
}

function startEntryGuard(sig) {
  clearInterval(state.guardTimer);
  const el = document.getElementById("entry-guard");
  if (!el) return;
  el.classList.remove("hidden");
  el.className = "entry-guard ok";
  el.textContent = "✓ Цена актуальна — можно входить";

  const entry = Number(sig.price);
  let ticks = 0;
  state.guardTimer = setInterval(async () => {
    ticks += 1;
    if (ticks > 20 || !state.lastSignal || state.lastSignal.pair !== sig.pair) {
      clearInterval(state.guardTimer);
      return;
    }
    try {
      const res = await fetch(`/api/candles?pair=${encodeURIComponent(sig.pair)}&tf=${state.tf}&limit=40`);
      if (!res.ok) return;
      const c = await res.json();
      if (!c.candles?.length) return;
      const nowPrice = Number(c.candles[c.candles.length - 1].close);
      document.getElementById("active-pair-price").textContent = nowPrice;
      const movedAway =
        (sig.direction === "CALL" && nowPrice > entry) ||
        (sig.direction === "PUT" && nowPrice < entry);
      if (movedAway) {
        el.className = "entry-guard late";
        el.textContent = `⚠️ Цена уже ушла (${nowPrice}) — лучше пропусти вход`;
      } else {
        el.className = "entry-guard ok";
        el.textContent = `✓ Хорошая цена (${nowPrice}) — можно входить`;
      }
    } catch (_) {}
  }, 2000);
}

function startCountdown(sec = 60) {
  clearInterval(state.countdownTimer);
  state.signalCountdown = sec;
  const el = document.getElementById("sig-timer");
  const tick = () => {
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
  tick();
  state.countdownTimer = setInterval(tick, 1000);
}

function renderSignal(s) {
  const card = document.getElementById("signal-card");
  card.classList.remove("hidden");
  card.className = `card signal-card state-${s.direction}`;
  document.getElementById("signal-loading").classList.add("hidden");
  document.getElementById("signal-result").classList.remove("hidden");

  const dirEl = document.getElementById("sig-direction");
  dirEl.className = `sig-dir ${s.direction}`;
  dirEl.textContent = s.direction === "CALL" ? "▲ ВВЕРХ (CALL)" : "▼ ВНИЗ (PUT)";

  document.getElementById("sig-confidence").textContent = `${s.confidence}%`;
  document.getElementById("sig-pair-name").textContent = s.pair;

  const pTag = document.getElementById("sig-payout");
  if (s.payout) {
    pTag.textContent = `${s.payout}%`;
    pTag.classList.remove("hidden");
  } else {
    pTag.classList.add("hidden");
  }

  document.getElementById("sig-entry").textContent = s.price;
  document.getElementById("sig-exp").textContent = s.expiration_label || `${s.expiration_minutes} мин`;
  const oosEl = document.getElementById("sig-oos-badge");
  if (oosEl) {
    if (s.oos_winrate) {
      const evTxt = s.ev_pct > 0 ? ` · EV +${s.ev_pct}%` : "";
      oosEl.textContent = `OOS тест: ${s.oos_winrate}%${evTxt}`;
      oosEl.classList.remove("hidden");
    } else {
      oosEl.classList.add("hidden");
    }
  }
  startCountdown(s.expiration_seconds && s.expiration_seconds < 60 ? s.expiration_seconds : 60);
  startEntryGuard(s);

  const btnDemo = document.getElementById("btn-po-demo-bet");
  if (btnDemo) {
    if (state.poAuthenticated && state.poMode === "demo") {
      btnDemo.classList.remove("hidden");
      btnDemo.disabled = false;
      btnDemo.textContent = `⚡ Открыть Демо $${state.stake} (${s.direction}) в PO`;
    } else {
      btnDemo.classList.add("hidden");
    }
  }

  // Crisp 1-line summary of active triggers
  const activeInds = (s.indicators || []).filter((i) => i.bias === s.direction).map((i) => i.name);
  document.getElementById("sig-reason").textContent = activeInds.length
    ? `Подтверждение: ${activeInds.join(" · ")}`
    : "Откатной сигнал по текущему перегреву";

  document.getElementById("ind-list").innerHTML = (s.indicators || [])
    .map(
      (i) => `
      <div class="ind-row">
        <div>
          <div class="ind-name">${i.name}</div>
          <div class="ind-detail">${i.detail}</div>
        </div>
        <span class="badge ${i.bias}">${i.bias === "CALL" ? "ВВЕРХ" : i.bias === "PUT" ? "ВНИЗ" : "—"}</span>
      </div>`
    )
    .join("");
}

async function startSniperHunt() {
  if (state.huntActive) return;
  haptic("medium");
  state.huntActive = true;
  state.huntAttempt = 0;

  const searchAll = document.getElementById("chk-all-pairs").checked;
  const strategy = state.tf.endsWith("s") ? "turbo_scalp" : "ai_pro";

  const btn = document.getElementById("btn-get-signal");
  btn.disabled = true;

  const card = document.getElementById("signal-card");
  card.classList.remove("hidden");
  card.className = "card signal-card";
  document.getElementById("signal-result").classList.add("hidden");
  document.getElementById("signal-loading").classList.remove("hidden");

  const pairObj = state.pairs.find((p) => p.name === state.pair);
  const market = pairObj ? pairObj.market : "all";

  const step = async () => {
    if (!state.huntActive) return;
    state.huntAttempt += 1;
    const metaEl = document.getElementById("hunt-meta");
    metaEl.textContent = searchAll
      ? `Скан #${state.huntAttempt} · проверяю Sym-AI модели по проверенным парам...`
      : `Скан #${state.huntAttempt} · жду сильный вход по ${state.pair}...`;

    try {
      const nowMs = Date.now();
      const onCooldown = (pName) => nowMs - (state.recentPairs[pName] || 0) < 180000;

      // 1. Check current pair first (unless it just fired in last 3 min when searching all pairs)
      if (!searchAll || !onCooldown(state.pair)) {
        const curRes = await fetch(
          `/api/signal?pair=${encodeURIComponent(state.pair)}&tf=${state.tf}&horizon=${state.horizon}&mode=strict&strategy=${strategy}&fresh=true`
        );
        if (curRes.ok) {
          const curSig = await curRes.json();
          if (curSig.direction !== "WAIT") {
            finishHunt(curSig);
            return;
          }
          if (!searchAll && !curSig.edge_verified) {
            stopHunt();
            document.getElementById("signal-loading").classList.add("hidden");
            showToast(curSig.wait_reason || "Для этой пары и экспирации нет подтверждённого перевеса");
            return;
          }
        }
      }

      if (!state.huntActive) return;

      // 2. Scan clean high-payout pairs across validated classes
      if (searchAll) {
        const scanRes = await fetch(
          `/api/scan?tf=${state.tf}&horizon=${state.horizon}&market=all&mode=strict&strategy=${strategy}&fresh=true`
        );
        if (scanRes.ok) {
          const data = await scanRes.json();
          const allRows = data.results || [];
          const hit = allRows.find((r) => r.direction !== "WAIT" && !onCooldown(r.pair));
          if (hit) {
            state.pair = hit.pair;
            updateAssetUI();
            finishHunt(hit);
            return;
          }
          if (allRows.length > 0 && allRows.every((r) => !r.edge_verified)) {
            stopHunt();
            document.getElementById("signal-loading").classList.add("hidden");
            showToast("На этой экспирации OTC-рынок шумит — выбери 1м, 2м, 3м или 5м");
            return;
          }
          const best = allRows.find((r) => r.edge_verified && !onCooldown(r.pair)) || allRows[0];
          if (best) {
            metaEl.textContent = `Скан #${state.huntAttempt} · ближе всех ${best.pair} (${best.confidence}%${best.oos_winrate ? `, OOS ${best.oos_winrate}%` : ""})`;
          }
        }
      }
    } catch (_) {
      metaEl.textContent = `Скан #${state.huntAttempt} · повтор через 3.5 сек...`;
    }

    if (state.huntActive) {
      state.huntTimer = setTimeout(step, 3500);
    }
  };

  step();
}

function finishHunt(sig) {
  stopHunt();
  state.recentPairs[sig.pair] = Date.now();
  state.lastSignal = sig;
  document.getElementById("active-pair-price").textContent = sig.price;
  renderSignal(sig);
  loadChartOnly();
  playChime();
  hapticNotify("success");
  if (document.getElementById("chk-autocopy")?.checked) {
    copyPairName(sig.pair);
  }
}

function renderModalList() {
  const listEl = document.getElementById("asset-list");
  const q = document.getElementById("asset-search").value.trim().toLowerCase();
  const filtered = state.pairs.filter((p) => {
    if (state.modalMarket !== "all") {
      if (state.modalMarket === "currency") {
        if (p.market !== "currency" && p.market !== "forex" && p.market !== "otc") return false;
      } else if (p.market !== state.modalMarket) return false;
    }
    if (!q) return true;
    return p.name.toLowerCase().includes(q) || (p.symbol || "").toLowerCase().includes(q);
  });

  if (!filtered.length) {
    listEl.innerHTML = `<div class="empty-state">Ничего не найдено</div>`;
    return;
  }

  listEl.innerHTML = filtered
    .map(
      (p) => `
      <button class="asset-option ${p.name === state.pair ? "active" : ""}" data-pair="${p.name}" type="button">
        <span>${p.name}</span>
        ${p.payout ? `<span class="payout-tag">${p.payout}%</span>` : ""}
      </button>`
    )
    .join("");

  listEl.querySelectorAll(".asset-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      stopHunt();
      state.pair = btn.dataset.pair;
      document.getElementById("asset-modal").classList.add("hidden");
      document.getElementById("signal-card").classList.add("hidden");
      updateAssetUI();
      loadChartOnly();
    });
  });
}

async function runScanner() {
  const list = document.getElementById("scanner-list");
  list.innerHTML = `<div class="empty-state">Сканирую открытые пары...</div>`;
  try {
    const strategy = state.tf.endsWith("s") ? "turbo_scalp" : "ai_pro";
    const res = await fetch(
      `/api/scan?tf=${state.tf}&horizon=${state.horizon}&market=${state.scannerMarket}&mode=always&strategy=${strategy}&fresh=true`
    );
    const data = await res.json();
    const rows = data.results || [];
    if (!rows.length) {
      list.innerHTML = `<div class="empty-state">Нет открытых пар</div>`;
      return;
    }
    list.innerHTML = rows
      .map(
        (r) => `
        <div class="list-item" data-pair="${r.pair}">
          <div>
            <strong>${r.pair}</strong> ${r.payout ? `<span class="payout-tag">${r.payout}%</span>` : ""}
            <div class="item-sub">Цена: ${r.price} · Сила: ${r.confidence}%</div>
          </div>
          <span class="badge ${r.direction}">${r.direction === "CALL" ? "▲ CALL" : "▼ PUT"}</span>
        </div>`
      )
      .join("");

    list.querySelectorAll(".list-item").forEach((el) => {
      el.addEventListener("click", () => {
        haptic("light");
        state.pair = el.dataset.pair;
        updateAssetUI();
        switchTab("signal");
        loadChartOnly();
      });
    });
  } catch (_) {
    list.innerHTML = `<div class="empty-state">Ошибка сканера</div>`;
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
        stake: 10,
        confidence: state.lastSignal.confidence,
        user_id: USER_ID,
      }),
    });
    if (!res.ok) throw new Error("Ошибка");
    showToast(`Демо ${direction} (${state.pair}) открыта`);
    loadDemoTrades();
  } catch (_) {
    showToast("Не удалось открыть сделку");
  }
}

async function loadDemoTrades() {
  try {
    const res = await fetch(`/api/trades?user_id=${encodeURIComponent(USER_ID)}`);
    const data = await res.json();
    document.getElementById("demo-balance").textContent = `$${data.balance.toFixed(2)}`;
    const pnl = document.getElementById("demo-pnl");
    pnl.textContent = `${data.total_pnl >= 0 ? "+" : ""}$${data.total_pnl.toFixed(2)}`;
    pnl.style.color = data.total_pnl >= 0 ? "#34d399" : "#fb7185";
    document.getElementById("demo-winrate").textContent = `${data.winrate}%`;
    document.getElementById("demo-wl").textContent = `${data.wins} / ${data.losses}`;

    const list = document.getElementById("trades-list");
    if (!data.trades.length) {
      list.innerHTML = `<div class="empty-state">Сделок пока нет</div>`;
      return;
    }
    const now = Math.floor(Date.now() / 1000);
    list.innerHTML = data.trades
      .map((t) => {
        const rem = Math.max(0, t.expires_at - now);
        const st =
          t.status === "OPEN"
            ? `⏳ ${Math.floor(rem / 60)}:${String(rem % 60).padStart(2, "0")}`
            : t.status === "WIN"
            ? `+$${t.pnl}`
            : t.status === "LOSS"
            ? `-$${Math.abs(t.pnl)}`
            : `$0`;
        return `
          <div class="list-item">
            <div>
              <strong>${t.pair} · ${t.direction}</strong>
              <div class="item-sub">${t.entry_price}${t.exit_price ? ` → ${t.exit_price}` : ""} · ${t.expiration_minutes}м</div>
            </div>
            <div class="status-${t.status}">${st}</div>
          </div>`;
      })
      .join("");
  } catch (_) {}
}

function setStake(val) {
  const num = Math.max(1, Math.min(1000, Math.round(Number(val) || 10)));
  state.stake = num;
  try { localStorage.setItem("po_stake", String(num)); } catch (_) {}
  const inp = document.getElementById("stake-input");
  if (inp && Number(inp.value) !== num) inp.value = String(num);
  document.querySelectorAll("#stake-chips .stake-chip").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.stake) === num);
  });
  const btnDemo = document.getElementById("btn-po-demo-bet");
  if (btnDemo && state.lastSignal && !btnDemo.disabled) {
    btnDemo.textContent = `⚡ Открыть Демо $${num} (${state.lastSignal.direction}) в PO`;
  }
}

async function placePoDemoBet() {
  const s = state.lastSignal;
  if (!s) return;
  const stake = state.stake;
  const btn = document.getElementById("btn-po-demo-bet");
  btn.disabled = true;
  btn.textContent = `⏳ Ставлю $${stake} в Pocket Option...`;
  try {
    const res = await fetch("/api/po/demo_order", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pair: s.pair,
        direction: s.direction,
        amount: stake,
        duration_seconds: s.expiration_seconds || 30,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Ошибка сделки");
    btn.textContent = `✓ $${stake} открыта @ ${data.open_price || s.price}`;
    showToast(`✓ Демо $${stake} (${s.pair} ${s.direction}) открыта!`);
    hapticNotify("success");
    const expWaitMs = ((s.expiration_seconds || 30) + 2) * 1000;
    setTimeout(refreshPoStatus, 1000);
    setTimeout(refreshPoStatus, expWaitMs);
  } catch (e) {
    btn.disabled = false;
    btn.textContent = `⚡ Открыть Демо $${stake} (${s.direction}) в PO`;
    showToast(e.message);
    hapticNotify("error");
  }
}

async function refreshPoStatus() {
  try {
    const res = await fetch("/api/po/status");
    if (!res.ok) return;
    const st = await res.json();
    state.poAuthenticated = Boolean(st.authenticated);
    state.poMode = st.mode || "demo";
    const pill = document.getElementById("btn-open-ssid");
    const txt = document.getElementById("po-pill-text");
    const dot = document.getElementById("brand-dot");
    const box = document.getElementById("ssid-status-box");
    const dealsStrip = document.getElementById("deals-strip");
    if (st.authenticated) {
      pill.classList.add("connected");
      dot.classList.add("ok");
      const balStr = st.balance !== null && st.balance !== undefined ? ` · $${st.balance}` : "";
      txt.textContent = `PO ${st.mode.toUpperCase()}${balStr}`;
      box.className = "ssid-status ok";
      box.textContent = `🟢 Подключено (${st.mode.toUpperCase()}${balStr}) · ${st.open_assets || 0} открытых активов`;
      if (dealsStrip && Array.isArray(st.recent_deals) && st.recent_deals.length) {
        dealsStrip.classList.remove("hidden");
        dealsStrip.innerHTML = st.recent_deals
          .slice(0, 4)
          .map((d) => `<span class="deal-chip ${d.won ? "win" : "loss"}">${d.won ? "+" : ""}$${d.profit}</span>`)
          .join("");
      }
    } else {
      pill.classList.remove("connected");
      dot.classList.remove("ok");
      txt.textContent = "PO SSID";
      box.className = st.error ? "ssid-status err" : "ssid-status";
      box.textContent = st.error ? `⚠️ ${st.error}` : "Не подключено";
    }
  } catch (_) {}
}

async function loadPairsCatalog() {
  const res = await fetch("/api/pairs");
  const data = await res.json();
  state.pairs = data.pairs || [];
  state.livePoCatalog = Boolean(data.live_po_catalog);
  if (state.pairs.length && !state.pairs.some((p) => p.name === state.pair)) {
    state.pair = state.pairs[0].name;
  }
  const sub = document.getElementById("sheet-sub-text");
  if (sub && state.livePoCatalog) {
    sub.textContent = `Открыто на Pocket Option: ${state.pairs.length} активов`;
  }
  updateAssetUI();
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
  document.querySelectorAll("#exp-presets .exp-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      stopHunt();
      state.tf = btn.dataset.tf;
      state.horizon = Number(btn.dataset.h);
      document.querySelectorAll("#exp-presets .exp-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadChartOnly();
    });
  });

  document.getElementById("btn-get-signal").addEventListener("click", startSniperHunt);
  document.getElementById("btn-po-demo-bet").addEventListener("click", placePoDemoBet);

  // Stake selector
  setStake(state.stake);
  document.querySelectorAll("#stake-chips .stake-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      haptic("light");
      setStake(btn.dataset.stake);
    });
  });
  document.getElementById("stake-input").addEventListener("change", (e) => {
    setStake(e.target.value);
  });
  document.getElementById("btn-stop-hunt").addEventListener("click", () => {
    stopHunt();
    document.getElementById("signal-card").classList.add("hidden");
  });
  document.getElementById("btn-copy-pair").addEventListener("click", () => copyPairName());

  document.getElementById("btn-toggle-details").addEventListener("click", () => {
    const body = document.getElementById("details-body");
    const arr = document.getElementById("details-arrow");
    const hidden = body.classList.toggle("hidden");
    arr.textContent = hidden ? "⌄" : "⌃";
  });

  // Asset modal
  document.getElementById("btn-open-picker").addEventListener("click", () => {
    haptic("light");
    document.getElementById("asset-search").value = "";
    renderModalList();
    document.getElementById("asset-modal").classList.remove("hidden");
  });
  document.getElementById("btn-close-picker").addEventListener("click", () =>
    document.getElementById("asset-modal").classList.add("hidden")
  );
  document.getElementById("asset-modal").addEventListener("click", (e) => {
    if (e.target.id === "asset-modal") document.getElementById("asset-modal").classList.add("hidden");
  });
  document.getElementById("asset-search").addEventListener("input", renderModalList);
  document.querySelectorAll("#modal-market-tabs .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.modalMarket = btn.dataset.market;
      document.querySelectorAll("#modal-market-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderModalList();
    });
  });

  // SSID modal
  document.getElementById("btn-open-ssid").addEventListener("click", () => {
    refreshPoStatus();
    document.getElementById("ssid-modal").classList.remove("hidden");
  });
  document.getElementById("btn-close-ssid").addEventListener("click", () =>
    document.getElementById("ssid-modal").classList.add("hidden")
  );
  document.getElementById("ssid-modal").addEventListener("click", (e) => {
    if (e.target.id === "ssid-modal") document.getElementById("ssid-modal").classList.add("hidden");
  });
  document.getElementById("btn-save-ssid").addEventListener("click", async () => {
    const raw = document.getElementById("ssid-input").value.trim();
    if (!raw) return showToast("Вставь строку SSID");
    const btn = document.getElementById("btn-save-ssid");
    btn.disabled = true;
    btn.textContent = "Подключаюсь...";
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
        document.getElementById("ssid-input").value = "";
        document.getElementById("ssid-modal").classList.add("hidden");
        await loadPairsCatalog();
        loadChartOnly();
        showToast("🟢 Pocket Option подключён");
      } else {
        showToast(data.status?.error || "Проверь SSID");
      }
    } catch (e) {
      showToast(e.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Подключить";
    }
  });
}

async function boot() {
  initChart();
  bindEvents();
  try {
    await loadPairsCatalog();
    await loadChartOnly();
    refreshPoStatus();
  } catch (_) {}

  setInterval(() => {
    loadChartOnly();
  }, 10000);
}

boot();
