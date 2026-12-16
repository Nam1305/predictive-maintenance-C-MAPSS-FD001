// Logic dashboard: hỏi backend định kỳ (polling) rồi cập nhật giao diện.
// Polling thay vì WebSocket cho đơn giản; 500 ms là đủ mượt với tốc độ mô phỏng vài cycle/giây.

const API = "/api";
const POLL_MS = 500;
const COLORS = { ok: "#3fb950", warning: "#e3a008", critical: "#f85149", maintenance: "#58a6ff", failed: "#a40e26" };
const STATUS_TEXT = { ok: "Bình thường", warning: "Cảnh báo", critical: "Nên bảo trì", maintenance: "Đang bảo trì", failed: "HỎNG" };

const S = {               // trạng thái phía client
  meta: null, sim: null, fleet: null,
  cards: new Map(),       // slot → phần tử DOM của thẻ (tạo 1 lần, sau đó chỉ cập nhật nội dung)
  detail: null,           // slot đang mở bảng chi tiết
  showTrue: false, sort: "slot",
};

const $ = (id) => document.getElementById(id);
const fmt = (v, d = 0) => (v == null ? "–" : Number(v).toFixed(d));

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(API + path, opt);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

// ------------------------------------------------------------------ khởi tạo
async function init() {
  S.meta = await api("/meta");
  const models = await api("/models");
  $("sel-model").innerHTML = models.models.map((m) =>
    `<option value="${m.name}" title="${m.description}">${m.label}</option>`).join("");
  $("sel-model").value = models.active;
  applySim(await api("/sim/state"));
  bindControls();
  await poll();
  // Link dạng http://localhost:8000/#E06 mở thẳng bảng chi tiết engine E06
  if (location.hash.length > 1) openDetail(location.hash.slice(1));
}

// Đồng bộ các nút điều khiển theo trạng thái server (vd. sau reset hoặc mở tab mới)
function applySim(sim) {
  S.sim = sim;
  $("btn-play").textContent = sim.running ? "⏸ Tạm dừng" : "▶ Chạy";
  $("btn-play").classList.toggle("btn-primary", !sim.running);
  document.body.classList.toggle("paused", !sim.running);
  $("sel-speed").value = String(sim.speed);
  const p = sim.policy;
  $("rng-warn").value = p.warning_rul; $("v-warn").textContent = p.warning_rul;
  $("rng-crit").value = p.critical_rul; $("v-crit").textContent = p.critical_rul;
  $("chk-auto").checked = p.auto_maintain;
  $("num-cp").value = p.cost_planned; $("num-cf").value = p.cost_failure;
}

function bindControls() {
  const control = async (body) => applySim(await api("/sim/control", body));
  $("btn-play").onclick = () => control({ action: S.sim.running ? "pause" : "start" });
  $("btn-step").onclick = async () => { await control({ action: "step" }); refresh(); };
  $("sel-speed").onchange = (e) => control({ action: "speed", speed: +e.target.value });
  $("btn-reset").onclick = async () => {
    await control({ action: "reset", fleet_size: +$("sel-size").value });
    S.cards.clear(); $("grid").innerHTML = ""; closeDetail(); refresh();
  };
  $("sel-model").onchange = async (e) => { await api("/models/active", { model: e.target.value }); refresh(); };
  $("chk-true").onchange = (e) => { S.showTrue = e.target.checked; render(); };
  $("sel-sort").onchange = (e) => { S.sort = e.target.value; render(); };

  // Chính sách: gửi lên server khi thả thanh trượt; ngưỡng đỏ không được vượt ngưỡng vàng
  const policy = async () => {
    let w = +$("rng-warn").value, c = +$("rng-crit").value;
    if (c > w) { c = w; $("rng-crit").value = c; }
    applySim(await api("/sim/policy", {
      warning_rul: w, critical_rul: c, auto_maintain: $("chk-auto").checked,
      cost_planned: +$("num-cp").value, cost_failure: +$("num-cf").value,
    }));
    refresh();
  };
  $("rng-warn").oninput = (e) => ($("v-warn").textContent = e.target.value);
  $("rng-crit").oninput = (e) => ($("v-crit").textContent = e.target.value);
  for (const id of ["rng-warn", "rng-crit", "chk-auto", "num-cp", "num-cf"]) $(id).onchange = policy;

  $("d-close").onclick = closeDetail;
  $("backdrop").onclick = closeDetail;
  $("d-maintain").onclick = () => maintain(S.detail);
  $("log").onclick = (e) => { const s = e.target.dataset.slot; if (s) openDetail(s); };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDetail();
    if (e.code === "Space" && e.target.tagName !== "INPUT" && e.target.tagName !== "SELECT") { e.preventDefault(); $("btn-play").click(); }
  });
}

// ------------------------------------------------------------------ polling
async function refresh() {
  try {
    S.fleet = await api("/fleet");
    $("conn").classList.remove("down"); $("conn").title = "Đã kết nối backend";
    render();
    if (S.detail) renderDetail(await api(`/engines/${S.detail}`));
  } catch (err) {
    $("conn").classList.add("down"); $("conn").title = "Mất kết nối backend: " + err.message;
  }
}
async function poll() { await refresh(); setTimeout(poll, POLL_MS); }

async function maintain(slot) {
  await api(`/engines/${slot}/maintain`, {});
  refresh();
}

// ------------------------------------------------------------------ render
function render() {
  const f = S.fleet;
  $("tick").textContent = f.tick;
  renderKpis(f.kpis);
  renderGrid(f.engines);
  renderLog(f.events);
}

function renderKpis(k) {
  const avgWaste = k.maintenances ? k.wasted_life / k.maintenances : null;
  const items = [
    ["Bình thường", k.ok, "ok", `${k.ok + k.warning + k.critical} engine đang chạy`],
    ["Cảnh báo", k.warning, "warning", `RUL ≤ ${S.sim.policy.warning_rul}`],
    ["Nên bảo trì", k.critical, "critical" + (k.critical ? " alarm" : ""), `RUL ≤ ${S.sim.policy.critical_rul}`],
    ["Đang bảo trì / sửa", k.maintenance + k.failed, "maintenance", `${k.maintenance} bảo trì · ${k.failed} sửa hỏng`],
    ["Bảo trì kế hoạch", k.maintenances, "maintenance", "tổng số lần (đúng lúc)"],
    ["Hỏng đột ngột", k.failures, "failed", "tổng số lần (bỏ lỡ)"],
    ["Cycle bỏ phí / lần", fmt(avgWaste, 1), "", "RUL thật còn lại khi dừng"],
    ["Tổng chi phí", fmt(k.cost, 1), "", `${k.cycles.toLocaleString()} cycle đã chạy`],
  ];
  $("kpis").innerHTML = items.map(([l, v, c, sub]) =>
    `<div class="kpi ${c}"><div class="k-label">${l}</div><div class="k-value">${v}</div><div class="k-sub">${sub}</div></div>`).join("");
}

// Mức "xuống cấp" của 1 sensor: số độ lệch chuẩn so với lúc khoẻ, theo chiều làm hỏng engine
function degradation(s, v) {
  const m = S.meta.sensor_meta[s];
  return ((v - m.healthy_mean) / (m.healthy_std || 1)) * m.direction;
}
// z → màu: ≤0.5 xanh mờ, ~2 vàng, ≥3.5 đỏ (nội suy tuyến tính giữa các mốc)
function zColor(z) {
  const stops = [[0.5, [46, 77, 58]], [2, [227, 160, 8]], [3.5, [248, 81, 73]]];
  if (z <= stops[0][0]) return `rgb(${stops[0][1]})`;
  for (let i = 1; i < stops.length; i++) {
    const [z1, c1] = stops[i], [z0, c0] = stops[i - 1];
    if (z <= z1) { const t = (z - z0) / (z1 - z0); return `rgb(${c0.map((a, j) => Math.round(a + (c1[j] - a) * t))})`; }
  }
  return `rgb(${stops[2][1]})`;
}

function riskKey(e) {   // để sắp xếp "nguy cơ cao trước"
  const r = { failed: -2, critical: -1 }[e.status];
  if (r != null) return r;
  if (e.status === "maintenance") return 1e6;
  return e.pred_rul ?? 1e5;
}

function renderGrid(engines) {
  const grid = $("grid");
  const list = S.sort === "risk" ? [...engines].sort((a, b) => riskKey(a) - riskKey(b)) : engines;
  for (const e of list) {
    let card = S.cards.get(e.slot);
    if (!card) { card = makeCard(e.slot); S.cards.set(e.slot, card); }
    grid.appendChild(card);   // appendChild phần tử đã có = di chuyển nó → giữ đúng thứ tự sắp xếp
    updateCard(card, e);
  }
}

function makeCard(slot) {
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = `
    <div class="c-head"><div class="c-slot">${slot}<span class="c-unit"></span></div><span class="pill"></span></div>
    <div class="c-body">
      <div class="c-main">
        <div class="c-rul"></div>
        <div class="c-meta"></div>
      </div>
      <div class="c-spark"></div>
      <div class="c-bar"><div></div></div>
      <div class="c-sensors"></div>
      <div class="c-foot"><span class="hint-sm"></span><button class="btn btn-danger c-btn">🔧 Bảo trì</button></div>
    </div>
    <div class="c-overlay"><div class="big"></div><div class="sub"></div></div>`;
  // Bấm nút bảo trì: dùng pointerdown để không bị mất click khi thẻ đang được cập nhật
  el.querySelector(".c-btn").addEventListener("pointerdown", (ev) => { ev.stopPropagation(); maintain(slot); });
  el.querySelector(".c-btn").addEventListener("click", (ev) => ev.stopPropagation());
  el.addEventListener("click", () => openDetail(slot));
  return el;
}

function updateCard(el, e) {
  const p = S.sim.policy;
  el.className = "card " + e.status;
  el.querySelector(".c-unit").textContent = `unit #${e.unit}`;
  const pill = el.querySelector(".pill");
  pill.className = "pill " + e.status; pill.textContent = STATUS_TEXT[e.status];

  const down = e.status === "maintenance" || e.status === "failed";
  el.querySelector(".c-body").hidden = down;
  el.querySelector(".c-overlay").hidden = !down;
  if (down) {
    el.querySelector(".c-overlay .big").textContent =
      e.status === "failed" ? `⚠ Hỏng tại cycle ${e.cycle}` : `🔧 Đang bảo trì`;
    el.querySelector(".c-overlay .sub").textContent = `Chạy lại sau ${e.downtime_left} tick` +
      (e.status === "maintenance" ? ` · RUL thật lúc dừng: ${e.true_rul}` : "");
    return;
  }

  el.querySelector(".c-rul").innerHTML = `${fmt(e.pred_rul)}<small>cycle còn lại</small>`;
  el.querySelector(".c-meta").innerHTML =
    `cycle <b>${e.cycle}</b>` + (S.showTrue ? `<br><span class="c-true">RUL thật ${Math.min(e.true_rul, 125)}${e.true_rul > 125 ? "+" : ""}</span>` : "");

  Charts.sparkline(el.querySelector(".c-spark"), e.spark, {
    color: COLORS[e.status],
    lines: [{ y: p.warning_rul, color: COLORS.warning }, { y: p.critical_rul, color: COLORS.critical }],
  });
  const bar = el.querySelector(".c-bar > div");
  bar.style.width = `${Math.max(2, ((e.pred_rul ?? 125) / 125) * 100)}%`;
  bar.style.background = COLORS[e.status];

  el.querySelector(".c-sensors").innerHTML = S.meta.sensors.map((s) => {
    const z = degradation(s, e.sensors[s]), m = S.meta.sensor_meta[s];
    return `<span style="background:${zColor(z)}" title="${s} ${m.tag} (${m.name}): ${e.sensors[s].toFixed(2)} · lệch ${z >= 0 ? "+" : ""}${z.toFixed(1)}σ"></span>`;
  }).join("");

  el.querySelector(".hint-sm").textContent =
    e.status === "critical" ? "Dừng máy ngay!" : e.status === "warning" ? "Lên lịch bảo trì" : `đời thứ ${e.life_no}`;
  el.querySelector(".c-btn").hidden = !(e.status === "critical" || e.status === "warning");
}

function renderLog(events) {
  $("log").innerHTML = events.map((ev) =>
    `<li class="${ev.kind}"><span class="t">#${ev.tick}</span>` +
    (ev.slot ? `<span class="s" data-slot="${ev.slot}">${ev.slot}</span>` : "") + `${ev.message}</li>`).join("");
}

// ------------------------------------------------------------------ bảng chi tiết
async function openDetail(slot) {
  S.detail = slot;
  $("drawer").hidden = false; $("backdrop").hidden = false;
  $("d-sensors").innerHTML = "";   // dựng lại khung sensor cho engine mới
  renderDetail(await api(`/engines/${slot}`));
}
function closeDetail() { S.detail = null; $("drawer").hidden = true; $("backdrop").hidden = true; }

function renderDetail(d) {
  const p = S.sim.policy, h = d.history;
  $("d-title").innerHTML = `${d.slot} <span class="pill ${d.status}">${STATUS_TEXT[d.status]}</span>`;
  $("d-sub").textContent = `Replay unit #${d.unit} (validation, model chưa thấy) · tuổi thọ thật ${d.total_life} cycle · đời thứ ${d.life_no} của vị trí này`;
  $("d-maintain").disabled = d.status === "maintenance" || d.status === "failed";

  const trueCapped = Math.min(d.true_rul, 125);
  const err = d.pred_rul == null ? null : d.pred_rul - trueCapped;
  $("d-stats").innerHTML = [
    ["Cycle hiện tại", d.cycle, ""],
    ["RUL dự đoán", fmt(d.pred_rul), d.status],
    ["RUL thật (cap 125)", trueCapped, ""],
    ["Sai số (dự đoán − thật)", err == null ? "–" : (err > 0 ? "+" : "") + err.toFixed(1), err > 0 ? "warning" : ""],
  ].map(([l, v, c]) => `<div class="kpi ${c}"><div class="k-label">${l}</div><div class="k-value">${v}</div>
     <div class="k-sub">${l.startsWith("Sai") ? (err > 0 ? "đoán muộn: nguy hiểm hơn" : "đoán sớm: an toàn hơn") : "&nbsp;"}</div></div>`).join("");

  Charts.lineChart($("d-rul"), {
    x: h.cycle, ymin: 0, ymax: 135,
    bands: [{ y0: 0, y1: p.critical_rul, color: "rgba(248,81,73,.10)" }, { y0: p.critical_rul, y1: p.warning_rul, color: "rgba(227,160,8,.07)" }],
    hlines: [{ y: p.warning_rul, color: COLORS.warning, label: "cảnh báo" }, { y: p.critical_rul, color: COLORS.critical, label: "nên bảo trì" }],
    series: [
      { values: h.pred_rul, color: "#58a6ff", width: 2, label: "RUL dự đoán" },
      { values: h.true_rul, color: "#c9d1d9", dash: "5 4", opacity: 0.7, label: "RUL thật" },
    ],
  });

  // 14 biểu đồ sensor nhỏ: giá trị thô (mờ) + trung bình trượt 10 cycle (đậm) + vùng khoẻ
  const box = $("d-sensors");
  if (!box.children.length) {
    box.innerHTML = S.meta.sensors.map((s) => {
      const m = S.meta.sensor_meta[s];
      return `<div class="s-card" id="sc-${s}"><div class="s-head"><b>${s} · ${m.tag} ${m.direction > 0 ? "↑" : "↓"}</b><span class="s-val"></span></div>
        <div class="s-name">${m.name} (${m.unit})</div><div class="s-chart"></div></div>`;
    }).join("");
  }
  for (const s of S.meta.sensors) {
    const m = S.meta.sensor_meta[s], raw = h.sensors[s];
    const smooth = raw.map((_, i) => { const w = raw.slice(Math.max(0, i - 9), i + 1); return w.reduce((a, b) => a + b, 0) / w.length; });
    const z = degradation(s, smooth[smooth.length - 1]);
    const card = $(`sc-${s}`);
    card.style.borderTopColor = zColor(z);
    card.querySelector(".s-val").textContent = `${raw[raw.length - 1].toFixed(2)} · ${z >= 0 ? "+" : ""}${z.toFixed(1)}σ`;
    Charts.lineChart(card.querySelector(".s-chart"), {
      x: h.cycle, compact: true,
      bands: [{ y0: m.healthy_mean - 2 * m.healthy_std, y1: m.healthy_mean + 2 * m.healthy_std, color: "rgba(139,148,158,.15)" }],
      series: [
        { values: smooth, color: zColor(Math.max(z, 1)), width: 1.8 },
        { values: raw, color: "#8b949e", width: 0.8, opacity: 0.45 },
      ],
    });
  }
}

init();
