/* ══════════════════════════════════════════
   EV Deal Predictor — Dashboard JS
   Tab navigation + Deal Check + Price Pred + Charts
══════════════════════════════════════════ */

// ── Tab switching ─────────────────────────────────────────────────────────────

function switchTab(tabName, btn) {
  // Hide all panels
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.add("hidden"));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));

  // Deactivate all nav items + tab pills
  document.querySelectorAll(".nav-item, .tab-pill").forEach(el => el.classList.remove("active"));

  // Show target panel
  const panel = document.getElementById("tab-" + tabName);
  if (panel) { panel.classList.remove("hidden"); panel.classList.add("active"); }

  // Activate clicked button + sibling (sidebar + topbar share data-tab)
  document.querySelectorAll(`[data-tab="${tabName}"]`).forEach(el => el.classList.add("active"));

  // Lazy-load charts only when analytics tab is opened
  if (tabName === "charts" && !window._chartsLoaded) {
    loadCharts();
    window._chartsLoaded = true;
  }
}


// ── Deal Checker ─────────────────────────────────────────────────────────────

async function predict() {
  const city          = document.getElementById("city").value;
  const make          = document.getElementById("make").value;
  const model_year    = document.getElementById("model_year").value;
  const msrp          = document.getElementById("msrp").value;
  const electric_range = document.getElementById("electric_range").value;
  const ev_type       = document.getElementById("ev_type").value;

  if (!city || !make || !model_year || !msrp || !electric_range) {
    showDealError("Please fill in all fields before analysing.");
    return;
  }

  showDealLoading();

  try {
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ city, make, model_year, msrp, electric_range, ev_type })
    });
    const data = await resp.json();
    if (data.error) { showDealError(data.error); return; }
    showDealResult(data);
  } catch (err) {
    showDealError("Network error — is Flask running?");
  }
}

function showDealLoading() {
  hide("placeholder"); hide("resultContent"); hide("resultError"); show("resultLoading");
  const btn = document.getElementById("predictBtn");
  btn.classList.add("loading");
  btn.querySelector(".btn-icon").textContent = "⏳";
}

function showDealResult(data) {
  const isGood = data.prediction === 1;
  const banner = document.getElementById("verdictBanner");
  banner.className = "verdict-banner" + (isGood ? "" : " bad");
  document.getElementById("verdictIcon").textContent = isGood ? "✅" : "❌";
  document.getElementById("verdictText").textContent = data.label;

  const prob = data.probability;
  document.getElementById("probBar").style.width = prob + "%";
  document.getElementById("probValue").textContent = prob + "%";

  const list = document.getElementById("factorsList");
  list.innerHTML = "";
  (data.factors || []).forEach(f => {
    const li = document.createElement("li");
    li.textContent = `${f.icon}  ${f.text}`;
    list.appendChild(li);
  });

  hide("resultLoading"); hide("placeholder"); hide("resultError"); show("resultContent");
  resetPredictBtn();
}

function showDealError(msg) {
  document.getElementById("errorMsg").textContent = msg;
  hide("resultLoading"); hide("resultContent"); hide("placeholder"); show("resultError");
  resetPredictBtn();
}

function resetDeal() {
  hide("resultContent"); hide("resultError"); hide("resultLoading"); show("placeholder");
}

function resetPredictBtn() {
  const btn = document.getElementById("predictBtn");
  btn.classList.remove("loading");
  btn.querySelector(".btn-icon").textContent = "🔍";
}


// ── Price Predictor ───────────────────────────────────────────────────────────

async function predictPrice() {
  const make          = document.getElementById("p_make").value;
  const model_year    = document.getElementById("p_year").value;
  const electric_range = document.getElementById("p_range").value;
  const ev_type       = document.getElementById("p_evtype").value;
  const msrp          = document.getElementById("p_msrp").value;

  if (!make || !model_year || !electric_range) {
    showPriceError("Please fill in Make, Year and Range.");
    return;
  }

  showPriceLoading();

  try {
    const resp = await fetch("/predict-price", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ make, model_year, electric_range, ev_type, msrp })
    });
    const data = await resp.json();
    if (data.error) { showPriceError(data.error); return; }
    showPriceResult(data);
  } catch (err) {
    showPriceError("Network error — is Flask running?");
  }
}

function showPriceLoading() {
  hide("pricePlaceholder"); hide("priceResultContent"); hide("priceError"); show("priceLoading");
  const btn = document.getElementById("priceBtn");
  btn.classList.add("loading");
  btn.querySelector(".btn-icon").textContent = "⏳";
}

function showPriceResult(data) {
  document.getElementById("priceValue").textContent = "$" + Number(data.predicted_price).toLocaleString();
  document.getElementById("priceLow").textContent   = "$" + Number(data.range_low).toLocaleString();
  document.getElementById("priceHigh").textContent  = "$" + Number(data.range_high).toLocaleString();

  if (data.mae) {
    document.getElementById("priceMAE").textContent = "±$" + Number(data.mae).toLocaleString();
  }

  const gapSection = document.getElementById("priceGapSection");
  if (data.deal_gap !== null && data.deal_gap !== undefined) {
    const gapCard  = document.getElementById("gapCard");
    const isOver   = data.deal_gap > 0;
    const absPct   = Math.abs(data.deal_gap_pct);
    const absGap   = Math.abs(data.deal_gap);

    gapCard.className = "gap-card " + (isOver ? "over" : "under");
    document.getElementById("gapIcon").textContent  = isOver ? "⚠️" : "🎉";
    document.getElementById("gapTitle").textContent = isOver
      ? `$${Number(absGap).toLocaleString()} above fair price`
      : `$${Number(absGap).toLocaleString()} below fair price`;
    document.getElementById("gapSub").textContent   = isOver
      ? `Listed ${absPct}% above our estimate — there may be room to negotiate.`
      : `Listed ${absPct}% below our estimate — this could be a great deal!`;

    gapSection.classList.remove("hidden");
  } else {
    gapSection.classList.add("hidden");
  }

  hide("priceLoading"); hide("pricePlaceholder"); hide("priceError"); show("priceResultContent");
  resetPriceBtn();
}

function showPriceError(msg) {
  document.getElementById("priceErrorMsg").textContent = msg;
  hide("priceLoading"); hide("priceResultContent"); hide("pricePlaceholder"); show("priceError");
  resetPriceBtn();
}

function resetPrice() {
  hide("priceResultContent"); hide("priceError"); hide("priceLoading"); show("pricePlaceholder");
}

function resetPriceBtn() {
  const btn = document.getElementById("priceBtn");
  btn.classList.remove("loading");
  btn.querySelector(".btn-icon").textContent = "💲";
}


// ── Load Model Stats ──────────────────────────────────────────────────────────

async function loadStats() {
  try {
    const resp = await fetch("/stats");
    const data = await resp.json();
    if (!data || !data.accuracy) return;

    const acc = (data.accuracy * 100).toFixed(1) + "%";
    setText("statAcc", acc);
    setText("dealAcc", acc);
    setText("statAuc", (data.roc_auc  * 100).toFixed(1) + "%");
    setText("statCv",  (data.cv_mean  * 100).toFixed(1) + "%");
    setText("statN",   (data.n_train  || 0).toLocaleString());

    const features  = data.features || [];
    const container = document.getElementById("featureBars");
    if (!features.length || !container) return;
    const maxImp = Math.max(...features.map(f => f[1]));
    container.innerHTML = features.map(([name, imp]) => `
      <div class="feature-row">
        <div class="feature-name">${name}</div>
        <div class="feature-bar-bg">
          <div class="feature-bar-fill" style="width:${(imp/maxImp*100).toFixed(1)}%"></div>
        </div>
        <div class="feature-pct">${(imp*100).toFixed(1)}%</div>
      </div>
    `).join("");
  } catch (e) {
    console.log("Stats not available yet.");
  }
}


// ── Charts ────────────────────────────────────────────────────────────────────

Chart.defaults.color       = "#6b7585";
Chart.defaults.borderColor = "#252b38";
Chart.defaults.font.family = "Space Grotesk";
Chart.defaults.plugins.legend.labels.boxWidth = 12;

const GREEN  = "#00e676";
const CYAN   = "#00bcd4";
const RED    = "#ff5252";
const PURPLE = "#ab47bc";
const ORANGE = "#ff9800";
const BLUE   = "#42a5f5";

async function loadCharts() {
  try {
    const resp = await fetch("/api/chart-data");
    const d    = await resp.json();

    renderSummary(d.summary);
    renderDonut(d.deal_counts);
    renderYear(d.year_counts);
    renderMsrp(d.msrp_hist);
    renderRange(d.range_hist);
    renderMakes(d.top_makes);
    renderCity(d.city_msrp);
    renderScatter(d.scatter);
  } catch (e) {
    console.log("Charts not available yet.");
  }
}

function renderSummary(s) {
  setText("sTotal", s.total.toLocaleString());
  setText("sGood",  s.good_deals.toLocaleString() + " (" + s.good_pct + "%)");
  setText("sMsrp",  "$" + s.avg_msrp.toLocaleString());
  setText("sRange", s.avg_range + " mi");
}

function renderDonut(counts) {
  new Chart(document.getElementById("chartDonut"), {
    type: "doughnut",
    data: {
      labels: ["Not a Deal", "Good Deal"],
      datasets: [{
        data: [counts.not_deal, counts.good_deal],
        backgroundColor: [RED + "cc", GREEN + "cc"],
        borderColor: [RED, GREEN], borderWidth: 2, hoverOffset: 8,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false, cutout: "65%",
      plugins: {
        legend: { position: "bottom" },
        tooltip: { callbacks: { label: ctx => ` ${ctx.label}: ${ctx.parsed.toLocaleString()} vehicles` } }
      }
    }
  });
}

function renderYear(data) {
  new Chart(document.getElementById("chartYear"), {
    type: "bar",
    data: {
      labels: data.map(r => r.year),
      datasets: [{ label: "Vehicles", data: data.map(r => r.count), backgroundColor: CYAN + "99", borderColor: CYAN, borderWidth: 1, borderRadius: 4 }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { grid: { color: "#252b38" } }, y: { grid: { color: "#252b38" }, beginAtZero: true } }
    }
  });
}

function renderMsrp(data) {
  new Chart(document.getElementById("chartMsrp"), {
    type: "bar",
    data: {
      labels: data.map(r => "$" + (r.bin/1000).toFixed(0) + "k"),
      datasets: [{ label: "Vehicles", data: data.map(r => r.count), backgroundColor: GREEN + "88", borderColor: GREEN, borderWidth: 1, borderRadius: 3 }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { grid: { color: "#252b38" }, ticks: { maxRotation: 45 } }, y: { grid: { color: "#252b38" }, beginAtZero: true } }
    }
  });
}

function renderRange(data) {
  new Chart(document.getElementById("chartRange"), {
    type: "bar",
    data: {
      labels: data.map(r => r.bin + " mi"),
      datasets: [{ label: "Vehicles", data: data.map(r => r.count), backgroundColor: PURPLE + "88", borderColor: PURPLE, borderWidth: 1, borderRadius: 3 }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { grid: { color: "#252b38" }, ticks: { maxRotation: 45 } }, y: { grid: { color: "#252b38" }, beginAtZero: true } }
    }
  });
}

function renderMakes(data) {
  const colors = [GREEN,CYAN,PURPLE,ORANGE,BLUE,RED,"#26a69a","#ef5350","#7e57c2","#ffa726"];
  new Chart(document.getElementById("chartMakes"), {
    type: "bar",
    data: {
      labels: data.map(r => r.make),
      datasets: [{ label: "Vehicles", data: data.map(r => r.count), backgroundColor: colors.map(c => c + "bb"), borderColor: colors, borderWidth: 1, borderRadius: 4 }]
    },
    options: {
      indexAxis: "y", responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { grid: { color: "#252b38" }, beginAtZero: true }, y: { grid: { color: "#252b38" } } }
    }
  });
}

function renderCity(data) {
  new Chart(document.getElementById("chartCity"), {
    type: "bar",
    data: {
      labels: data.map(r => r.city),
      datasets: [{ label: "Median MSRP ($)", data: data.map(r => r.median_msrp), backgroundColor: ORANGE + "99", borderColor: ORANGE, borderWidth: 1, borderRadius: 4 }]
    },
    options: {
      indexAxis: "y", responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#252b38" }, beginAtZero: true, ticks: { callback: v => "$" + (v/1000).toFixed(0) + "k" } },
        y: { grid: { color: "#252b38" } }
      }
    }
  });
}

function renderScatter(data) {
  const good    = data.filter(r => r.good_deal === 1);
  const notGood = data.filter(r => r.good_deal === 0);
  new Chart(document.getElementById("chartScatter"), {
    type: "scatter",
    data: {
      datasets: [
        { label: "Good Deal",  data: good.map(r => ({ x: r.msrp, y: r.range })),    backgroundColor: GREEN + "99", borderColor: GREEN, pointRadius: 5, pointHoverRadius: 7 },
        { label: "Not a Deal", data: notGood.map(r => ({ x: r.msrp, y: r.range })), backgroundColor: RED + "55",   borderColor: RED + "99", pointRadius: 3, pointHoverRadius: 5 }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { label: ctx => ` $${ctx.parsed.x.toLocaleString()} · ${ctx.parsed.y} mi` } } },
      scales: {
        x: { grid: { color: "#252b38" }, title: { display: true, text: "MSRP ($)", color: "#6b7585" }, ticks: { callback: v => "$" + (v/1000).toFixed(0) + "k" } },
        y: { grid: { color: "#252b38" }, title: { display: true, text: "Electric Range (mi)", color: "#6b7585" }, beginAtZero: true }
      }
    }
  });
}


// ── Helpers ───────────────────────────────────────────────────────────────────

function show(id) { document.getElementById(id)?.classList.remove("hidden"); }
function hide(id) { document.getElementById(id)?.classList.add("hidden"); }
function setText(id, val) { const el = document.getElementById(id); if (el) el.textContent = val; }


// ── Init ──────────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  loadStats();

  // Enter key submits whichever form is active
  document.querySelectorAll("input, select").forEach(el => {
    el.addEventListener("keydown", e => {
      if (e.key !== "Enter") return;
      const activeTab = document.querySelector(".tab-panel.active");
      if (!activeTab) return;
      if (activeTab.id === "tab-deal")   predict();
      if (activeTab.id === "tab-price")  predictPrice();
    });
  });
});
