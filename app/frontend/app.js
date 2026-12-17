// Logic dashboard: hỏi backend định kỳ (polling) rồi cập nhật giao diện.
// Polling thay vì WebSocket cho đơn giản; 500 ms là đủ mượt với tốc độ mô phỏng vài cycle/giây.

const API = "/api";
const POLL_MS = 500;

// Thông tin nhà máy hiển thị trên header / breadcrumb. Chỉ là cấu hình hiển thị → sửa ở đây cho đúng site thật.
const PLANT = { company: "Phạm Hoàng Nam", site: "Nhà máy Việt Nam", code: "VN01" };
// Mỗi Line gồm PER_LINE engine liên tiếp: E01–E04 → Line A, E05–E08 → Line B, ...
// Chỉ map ở frontend, backend vẫn dùng slot E01..E20 nên API không đổi.
const PER_LINE = 4;
const LINES = "ABCDEFGHIJ";

// Màu trạng thái lấy từ biến CSS (style.css) để JS và CSS luôn khớp nhau
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const COLORS = {};
// Màu nhận diện từng model (bảng màu categorical 3 slot đầu, đã kiểm tra phân biệt được cả với người mù màu).
// Màu gắn cố định theo MODEL, không theo thứ hạng: đổi model đang dùng thì màu không đổi.
const MODEL_COLORS = { linear_rolling: "#257de0", gradient_boosting: "#f47230", lstm: "#00b894" };
const STATUS_TEXT = { ok: "Bình thường", warning: "Cảnh báo", critical: "Nên bảo trì", maintenance: "Đang bảo trì", failed: "HỎNG" };

const S = {               // trạng thái phía client
  meta: null, sim: null, fleet: null,
  cards: new Map(),       // slot → phần tử DOM của thẻ (tạo 1 lần, sau đó chỉ cập nhật nội dung)
  groups: new Map(),      // tên nhóm (Line) → { wrap, head, grid }
  groupMode: null,        // "line" | "risk": đổi mode thì dựng lại các nhóm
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

// ------------------------------------------------------------------ cấu trúc nhà máy
// "E07" → { line: "B", code: "B-03" }
function assetOf(slot) {
  const i = parseInt(slot.slice(1), 10) - 1;
  const line = LINES[Math.floor(i / PER_LINE)] ?? "?";
  return { line, code: `${line}-${String((i % PER_LINE) + 1).padStart(2, "0")}` };
}

// Icon engine nhìn chính diện (turbofan): vỏ nacelle viền theo màu trạng thái, 12 cánh quạt quay,
// huy hiệu góc dưới phải đổi hình theo trạng thái. Trạng thái đặt qua thuộc tính data-st của <svg>.
function engineSVG() {
  const blades = Array.from({ length: 12 }, (_, i) =>
    `<path class="blade" transform="rotate(${i * 30})" d="M-4,-10 C-4,-20 -2,-30 1,-38 L10,-36 C6,-27 4,-18 4,-10 Z"/>`).join("");
  // Cờ lê (path theo Material Icons "build", Apache 2.0) cho huy hiệu bảo trì
  const wrench = "M22.7 19l-9.1-9.1c.9-2.3.4-5-1.5-6.9-2-2-5-2.4-7.4-1.3L9 6 6 9 1.6 4.7C.4 7.1.9 10.1 2.9 12.1c1.9 1.9 4.6 2.4 6.9 1.5l9.1 9.1c.4.4 1 .4 1.4 0l2.3-2.3c.5-.4.5-1.1.1-1.4z";
  return `<svg class="eng" data-st="ok" viewBox="-52 -52 104 104" aria-hidden="true">
    <circle class="nacelle" r="46"/>
    <circle class="duct" r="40"/>
    <g class="fan">${blades}
      <circle class="hub" r="13"/>
      <circle class="spinner" r="9"/>
      <path class="swirl" d="M0,-5 A5,5 0 0 1 4.3,2.5"/>
    </g>
    <path class="crack" d="M-30,-22 L-12,-6 L-18,4 L2,18 M12,-30 L6,-12 L18,-4"/>
    <g class="badge b-warning" transform="translate(34,34)">
      <path d="M0,-15 L14,11 L-14,11 Z" style="fill:var(--warning)" stroke="#fff" stroke-width="2.5" stroke-linejoin="round"/>
      <text y="8" text-anchor="middle" font-size="15" font-weight="800" fill="#1a1a1a">!</text></g>
    <g class="badge b-critical" transform="translate(34,34)">
      <path d="M0,-15 L15,0 L0,15 L-15,0 Z" style="fill:var(--critical)" stroke="#fff" stroke-width="2.5" stroke-linejoin="round"/>
      <text y="6" text-anchor="middle" font-size="15" font-weight="800" fill="#fff">!</text></g>
    <g class="badge b-maintenance" transform="translate(34,34)">
      <circle r="14" style="fill:var(--maintenance)" stroke="#fff" stroke-width="2.5"/>
      <path d="${wrench}" fill="#fff" transform="translate(-9,-9) scale(.75)"/></g>
    <g class="badge b-failed" transform="translate(34,34)">
      <rect x="-13" y="-13" width="26" height="26" rx="3" style="fill:var(--failed)" stroke="#fff" stroke-width="2.5"/>
      <path d="M-6,-6 L6,6 M6,-6 L-6,6" stroke="#fff" stroke-width="3" stroke-linecap="round"/></g>
  </svg>`;
}

// ------------------------------------------------------------------ đồng hồ + ca làm việc
// Ca 3 ca/ngày kiểu nhà máy: Ca 1 06–14h, Ca 2 14–22h, Ca 3 22–06h (giờ máy tính đang mở dashboard)
function tickClock() {
  const now = new Date(), h = now.getHours();
  const shift = h >= 6 && h < 14 ? 1 : h >= 14 && h < 22 ? 2 : 3;
  $("shift-label").textContent = `Ca ${shift} · ${now.toLocaleDateString("vi-VN")}`;
  $("clock").textContent = now.toLocaleTimeString("vi-VN", { hour12: false });
}

// ------------------------------------------------------------------ khởi tạo
async function init() {
  for (const k of ["normal", "warning", "critical", "maintenance", "failed", "accent", "muted"]) COLORS[k] = css(`--${k}`);
  COLORS.ok = COLORS.normal;   // ISA-101: trạng thái bình thường vẽ màu xám, không xanh lá
  $("plant-name").textContent = `${PLANT.site} · ${PLANT.code}`;
  tickClock(); setInterval(tickClock, 1000);

  S.meta = await api("/meta");
  const models = await api("/models");
  S.models = Object.fromEntries(models.models.map((m) => [m.name, m.label]));
  S.modelInfo = Object.fromEntries(models.models.map((m) => [m.name, m]));
  // Kèm val RMSE (notebook, 20 validation engine) ngay trong dropdown để chọn model có căn cứ
  $("sel-model").innerHTML = models.models.map((m) =>
    `<option value="${m.name}" title="${m.description}">${m.label}${m.metrics.val_rmse ? ` · val RMSE ${m.metrics.val_rmse.toFixed(1)}` : ""}</option>`).join("");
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
  $("sim-state").textContent = sim.running ? `RUNNING ${sim.speed}×` : "PAUSED";
  $("sim-state").classList.toggle("paused", !sim.running);
  // Cánh quạt quay nhanh hơn khi mô phỏng chạy nhanh (căn bậc 2 để không quay loạn ở 25×)
  document.documentElement.style.setProperty("--spin", `${(2.4 / Math.sqrt(sim.speed)).toFixed(2)}s`);
  $("sel-speed").value = String(sim.speed);
  const p = sim.policy;
  $("rng-warn").value = p.warning_rul; $("v-warn").textContent = p.warning_rul; $("sb-warn").textContent = p.warning_rul;
  $("rng-crit").value = p.critical_rul; $("v-crit").textContent = p.critical_rul; $("sb-crit").textContent = p.critical_rul;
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
    // Xoá thẻ + nhóm cũ: fleet mới có thể ít/nhiều engine hơn → số Line thay đổi
    S.cards.clear(); S.groups.clear(); S.groupMode = null; $("grid").innerHTML = ""; closeDetail(); refresh();
  };
  $("sel-model").onchange = (e) => setModel(e.target.value);
  // Nút "Dùng" trong bảng so sánh model
  $("d-cmp-table").onclick = (e) => { const m = e.target.dataset.use; if (m) setModel(m); };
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
    $("conn").classList.remove("down"); $("conn").textContent = "● ONLINE"; $("conn").title = "Đã kết nối backend";
    render();
    if (S.detail) renderDetail(await api(`/engines/${S.detail}`));
  } catch (err) {
    $("conn").classList.add("down"); $("conn").textContent = "● OFFLINE"; $("conn").title = "Mất kết nối backend: " + err.message;
  }
}
async function poll() { await refresh(); setTimeout(poll, POLL_MS); }

async function setModel(name) {
  await api("/models/active", { model: name });
  $("sel-model").value = name;
  refresh();
}

async function maintain(slot) {
  await api(`/engines/${slot}/maintain`, {});
  refresh();
}

// ------------------------------------------------------------------ render
function render() {
  const f = S.fleet;
  $("tick").textContent = f.tick;
  $("model-name").textContent = S.models?.[f.model] ?? f.model;
  const nLines = new Set(f.engines.map((e) => assetOf(e.slot).line)).size;
  $("crumbs").innerHTML = [PLANT.company, `${PLANT.site} (${PLANT.code})`, `<b>Tất cả line</b> · ${nLines} line · ${f.engines.length} engine`]
    .join('<span class="sep">›</span>');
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
// z → màu: ≤0.5 xám (bình thường, theo ISA-101), ~2 vàng, ≥3.5 đỏ (nội suy tuyến tính giữa các mốc)
function zColor(z) {
  const stops = [[0.5, [192, 199, 208]], [2, [227, 162, 0]], [3.5, [211, 47, 47]]];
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

// Lấy (hoặc tạo) khung 1 nhóm: tiêu đề Line + lưới thẻ bên dưới
function groupFor(key, title) {
  let g = S.groups.get(key);
  if (!g) {
    const wrap = document.createElement("div");
    wrap.className = "line-group";
    wrap.innerHTML = `<div class="line-head"><span class="line-name">${title}</span><span class="line-count"></span><span class="line-stats"></span></div>
      <div class="line-grid"></div>`;
    g = { wrap, head: wrap.querySelector(".line-head"), grid: wrap.querySelector(".line-grid") };
    S.groups.set(key, g);
  }
  return g;
}

// Đặt node vào đúng vị trí thứ index trong parent, CHỈ khi nó đang sai chỗ.
// Lý do: appendChild lại 1 node đã có = gỡ ra rồi gắn lại. Làm vậy cho mọi thẻ mỗi 500 ms, xen giữa là
// các lần đo kích thước (clientWidth trong sparkline) buộc trình duyệt tính lại layout → cơ chế
// scroll anchoring của trình duyệt bám theo thẻ đang bị di chuyển → trang bị kéo về đầu khi đang cuộn.
function place(parent, node, index) {
  if (parent.children[index] !== node) parent.insertBefore(node, parent.children[index] ?? null);
}

function renderGrid(engines) {
  // Chốt chặn cuối: nếu sắp xếp lại (vd. chế độ "nguy cơ cao trước") vẫn làm lệch scroll thì trả về chỗ cũ
  const y0 = window.scrollY;
  renderGroups(engines);
  if (window.scrollY !== y0) window.scrollTo(0, y0);
}

function renderGroups(engines) {
  const mode = S.sort === "risk" ? "risk" : "line";
  if (mode !== S.groupMode) { S.groups.clear(); $("grid").innerHTML = ""; S.groupMode = mode; }

  // Chế độ "nguy cơ cao trước": bỏ chia Line, xếp toàn fleet thành 1 danh sách
  const buckets = new Map();
  if (mode === "risk") buckets.set("ALL", [...engines].sort((a, b) => riskKey(a) - riskKey(b)));
  else for (const e of engines) {
    const line = assetOf(e.slot).line;
    if (!buckets.has(line)) buckets.set(line, []);
    buckets.get(line).push(e);
  }

  let gi = 0;
  for (const [key, list] of buckets) {
    const g = groupFor(key, key === "ALL" ? "TOÀN BỘ ENGINE · theo nguy cơ" : `LINE ${key} <span class="jp">ライン${key}</span>`);
    place($("grid"), g.wrap, gi++);
    const running = list.filter((e) => !["maintenance", "failed"].includes(e.status)).length;
    g.head.querySelector(".line-count").textContent = `${running}/${list.length} đang chạy`;
    // Tóm tắt trạng thái bất thường của line: chỉ hiện mức nào có engine
    g.head.querySelector(".line-stats").innerHTML = ["critical", "failed", "warning", "maintenance"]
      .map((st) => [st, list.filter((e) => e.status === st).length])
      .filter(([, n]) => n > 0)
      .map(([st, n]) => `<span class="pill ${st}">${n} ${STATUS_TEXT[st].toLowerCase()}</span>`).join("")
      || `<span class="pill ok">Tất cả bình thường</span>`;
    list.forEach((e, i) => {
      let card = S.cards.get(e.slot);
      if (!card) { card = makeCard(e.slot); S.cards.set(e.slot, card); }
      place(g.grid, card, i);   // chỉ di chuyển khi thứ tự thật sự đổi
      updateCard(card, e);
    });
  }
}

function makeCard(slot) {
  const el = document.createElement("div");
  el.className = "card";
  el.title = `Engine ${slot}`;
  el.innerHTML = `
    <div class="c-head"><div class="c-slot">${assetOf(slot).code}<span class="c-unit"></span></div><span class="pill"></span></div>
    <div class="c-top">
      <div class="c-icon">${engineSVG()}</div>
      <div class="c-info">
        <div class="c-main">
          <div class="c-rul"></div>
          <div class="c-meta"></div>
        </div>
        <div class="c-overlay"><div class="big"></div><div class="sub"></div></div>
      </div>
    </div>
    <div class="c-body">
      <div class="c-spark"></div>
      <div class="c-bar"><div></div></div>
      <div class="c-sensors"></div>
      <div class="c-foot"><span class="hint-sm"></span><button class="btn btn-danger c-btn">🔧 Bảo trì</button></div>
    </div>`;
  // Bấm nút bảo trì: dùng pointerdown để không bị mất click khi thẻ đang được cập nhật
  el.querySelector(".c-btn").addEventListener("pointerdown", (ev) => { ev.stopPropagation(); maintain(slot); });
  el.querySelector(".c-btn").addEventListener("click", (ev) => ev.stopPropagation());
  el.addEventListener("click", () => openDetail(slot));
  return el;
}

function updateCard(el, e) {
  const p = S.sim.policy;
  el.className = "card " + e.status;
  el.querySelector(".eng").setAttribute("data-st", e.status);   // icon đổi viền / huy hiệu / dừng quay theo trạng thái
  el.querySelector(".c-unit").textContent = `${e.slot} · unit #${e.unit}`;
  const pill = el.querySelector(".pill");
  pill.className = "pill " + e.status; pill.textContent = STATUS_TEXT[e.status];

  const down = e.status === "maintenance" || e.status === "failed";
  el.querySelector(".c-body").hidden = down;
  el.querySelector(".c-main").hidden = down;
  el.querySelector(".c-overlay").hidden = !down;
  if (down) {
    el.querySelector(".c-overlay .big").textContent =
      e.status === "failed" ? `Hỏng tại cycle ${e.cycle}` : `Đang bảo trì`;
    el.querySelector(".c-overlay .sub").textContent = `Chạy lại sau ${e.downtime_left} tick` +
      (e.status === "maintenance" ? ` · RUL thật lúc dừng: ${e.true_rul}` : "");
    return;
  }

  el.querySelector(".c-rul").innerHTML = `${fmt(e.pred_rul)}<small>cycle còn lại (RUL)</small>`;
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
    (ev.slot ? `<span class="s" data-slot="${ev.slot}" title="${ev.slot}">${assetOf(ev.slot).code}</span>` : "") + `${ev.message}</li>`).join("");
}

// ------------------------------------------------------------------ bảng chi tiết
async function openDetail(slot) {
  S.detail = slot;
  $("drawer").hidden = false; $("backdrop").hidden = false;
  $("d-icon").innerHTML = engineSVG();
  $("d-sensors").innerHTML = "";   // dựng lại khung sensor cho engine mới
  renderDetail(await api(`/engines/${slot}`));
}
function closeDetail() { S.detail = null; $("drawer").hidden = true; $("backdrop").hidden = true; }

function renderDetail(d) {
  const p = S.sim.policy, h = d.history, a = assetOf(d.slot);
  $("d-icon").querySelector(".eng").setAttribute("data-st", d.status);
  $("d-title").innerHTML = `${a.code} <span class="pill ${d.status}">${STATUS_TEXT[d.status]}</span>`;
  $("d-sub").textContent = `${PLANT.code} › Line ${a.line} › ${d.slot} · replay unit #${d.unit} (validation, model chưa thấy) · tuổi thọ thật ${d.total_life} cycle · đời thứ ${d.life_no} của vị trí này`;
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
    bands: [{ y0: 0, y1: p.critical_rul, color: "rgba(211,47,47,.08)" }, { y0: p.critical_rul, y1: p.warning_rul, color: "rgba(227,162,0,.08)" }],
    hlines: [{ y: p.warning_rul, color: COLORS.warning, label: "cảnh báo" }, { y: p.critical_rul, color: COLORS.critical, label: "nên bảo trì" }],
    series: [
      { values: h.pred_rul, color: COLORS.accent, width: 2, label: "RUL dự đoán" },
      { values: h.true_rul, color: COLORS.muted, dash: "5 4", opacity: 0.8, label: "RUL thật" },
    ],
    hover: true, fmt: (v) => v.toFixed(0),
  });
  renderCompare(d);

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
      bands: [{ y0: m.healthy_mean - 2 * m.healthy_std, y1: m.healthy_mean + 2 * m.healthy_std, color: "rgba(107,118,134,.13)" }],
      series: [
        // Đường trung bình trượt: navy khi còn trong vùng khoẻ, chuyển vàng → đỏ khi lệch nhiều
        { values: smooth, color: z < 1 ? COLORS.accent : zColor(z), width: 1.8 },
        { values: raw, color: "#8b949e", width: 0.8, opacity: 0.45 },
      ],
    });
  }
}

// ------------------------------------------------------------------ so sánh model trên 1 engine
const sign = (v, d = 1) => (v == null ? "–" : (v > 0 ? "+" : "") + v.toFixed(d));

function renderCompare(d) {
  const panel = $("d-compare-panel"), c = d.compare;
  const names = c ? Object.keys(c.models) : [];
  panel.hidden = names.length < 2;   // engine đang nằm xưởng, hoặc chỉ có 1 model thật → không có gì để so
  if (panel.hidden) return;
  const p = S.sim.policy, h = d.history, M = c.models;
  const short = (n) => S.modelInfo[n]?.short ?? n;
  const color = (n) => MODEL_COLORS[n] ?? COLORS.accent;

  $("d-cmp-legend").innerHTML = names.map((n) =>
    `<span><i class="swatch" style="background:${color(n)}"></i>${short(n)}${n === c.active ? " (đang dùng)" : ""}</span>`).join("") +
    `<span><i class="swatch dash"></i>RUL thật</span>`;

  Charts.lineChart($("d-cmp-chart"), {
    x: h.cycle, ymin: 0, ymax: 135, legend: false, endLabels: true, hover: true, fmt: (v) => v.toFixed(0),
    bands: [{ y0: 0, y1: p.critical_rul, color: "rgba(211,47,47,.08)" }, { y0: p.critical_rul, y1: p.warning_rul, color: "rgba(227,162,0,.08)" }],
    hlines: [{ y: p.warning_rul, color: COLORS.warning }, { y: p.critical_rul, color: COLORS.critical }],
    series: [
      // RUL thật đặt đầu: chấm "bây giờ" nằm trên đường thật, các model so với nó
      { values: h.true_rul, color: COLORS.muted, dash: "5 4", width: 1.8, label: "Thật" },
      ...names.map((n) => ({ values: M[n].pred, color: color(n), width: n === c.active ? 2.6 : 1.6, label: short(n) })),
    ],
  });

  // Ô "tốt nhất" mỗi cột được in đậm (so theo |giá trị| với sai số/bias, nhỏ nhất với các cột còn lại)
  const best = (key, abs = false) => {
    const vals = names.map((n) => M[n][key]).filter((v) => v != null).map((v) => (abs ? Math.abs(v) : v));
    return vals.length ? Math.min(...vals) : null;
  };
  const cls = (n, key, abs = false) => {
    const v = M[n][key], b = best(key, abs);
    return v != null && b != null && (abs ? Math.abs(v) : v) === b ? "best" : "";
  };
  const alarm = (a) => (a == null ? "chưa" : `cycle ${h.cycle[a.index]} <span class="muted">(thật còn ${a.true_rul})</span>`);

  $("d-cmp-table").innerHTML = `<table class="cmp-table">
    <thead><tr><th>Model</th><th>Val RMSE<br>(20 engine)</th><th>RUL dự đoán<br>bây giờ</th><th>Sai số<br>bây giờ</th>
      <th>RMSE<br>engine này</th><th>RMSE vùng<br>RUL ≤ 50</th><th>Bias</th><th>% cycle<br>đoán muộn</th><th>Độ rung</th>
      <th>Báo đỏ lần đầu<br>(RUL ≤ ${p.critical_rul})</th><th></th></tr></thead>
    <tbody>${names.map((n) => {
      const r = M[n], vr = S.modelInfo[n]?.metrics?.val_rmse;
      return `<tr class="${n === c.active ? "active" : ""}">
        <td><i class="swatch" style="background:${color(n)}"></i>${short(n)}${n === c.active ? '<span class="tag">đang dùng</span>' : ""}</td>
        <td>${vr == null ? "–" : vr.toFixed(1)}</td>
        <td>${fmt(r.now)}</td>
        <td class="${cls(n, "err_now", true)} ${r.err_now > 10 ? "late" : ""}">${sign(r.err_now)}</td>
        <td class="${cls(n, "rmse")}">${fmt(r.rmse, 1)}</td>
        <td class="${cls(n, "rmse_near")}">${fmt(r.rmse_near, 1)}</td>
        <td class="${cls(n, "bias", true)} ${r.bias > 5 ? "late" : ""}">${sign(r.bias)}</td>
        <td>${r.late_share == null ? "–" : r.late_share.toFixed(0) + "%"}</td>
        <td class="${cls(n, "jitter")}">${fmt(r.jitter, 2)}</td>
        <td>${alarm(r.first_critical)}</td>
        <td>${n === c.active ? "" : `<button class="btn" data-use="${n}">Dùng</button>`}</td></tr>`;
    }).join("")}</tbody></table>`;

  $("d-cmp-notes").innerHTML = compareNotes(d, names, M, short).map((t) => `<li>${t}</li>`).join("");
}

// Nhận xét tự động bằng luật đơn giản: chỉ ra model nào khác model nào, ở đâu, và điều đó nghĩa là gì
function compareNotes(d, names, M, short) {
  const p = S.sim.policy, notes = [], trueNow = Math.min(d.true_rul, 125);
  const by = (key, f = (v) => v) => names.filter((n) => M[n][key] != null).sort((a, b) => f(M[a][key]) - f(M[b][key]));

  const now = by("now");
  if (now.length >= 2) {
    const lo = now[0], hi = now[now.length - 1], spread = M[hi].now - M[lo].now;
    notes.push(`Bây giờ (RUL thật ${trueNow}${d.true_rul > 125 ? "+" : ""}): các model đoán từ <b>${M[lo].now.toFixed(0)}</b> (${short(lo)}) ` +
      `đến <b>${M[hi].now.toFixed(0)}</b> (${short(hi)}), chênh <b>${spread.toFixed(0)} cycle</b>.` +
      (spread > 20 ? " Chênh lớn: model bất đồng → nên mở sensor bên dưới xem engine đang ra sao." : ""));
  }
  const closest = by("err_now", Math.abs)[0];
  if (closest) notes.push(`Sát thực tế nhất lúc này: <b>${short(closest)}</b> (sai ${sign(M[closest].err_now, 0)} cycle).`);
  for (const n of names) {
    const e = M[n].err_now;
    if (e != null && e > 15 && trueNow <= p.warning_rul + 20)
      notes.push(`<span class="t-crit">${short(n)} đang đoán MUỘN ${e.toFixed(0)} cycle</span> ở giai đoạn gần ngưỡng: nếu dùng model này, cảnh báo sẽ đến trễ.`);
  }

  const young = d.history.true_rul.every((v) => v >= 125);
  if (young) {
    notes.push(`Engine còn khoẻ (RUL thật ≥ 125 suốt từ đầu): mọi model đều phải đoán ~125. Sai số giai đoạn này ít quan trọng; ` +
      `khác biệt thật sẽ lộ ra khi RUL thật xuống dưới ~50.`);
  } else {
    const near = by("rmse_near")[0], overall = by("rmse")[0];
    if (near) notes.push(`Ở vùng gần hỏng (RUL thật ≤ 50), <b>${short(near)}</b> sai ít nhất (RMSE ${M[near].rmse_near.toFixed(1)}).` +
      (overall && overall !== near ? ` Nhưng tính cả đời thì ${short(overall)} tốt nhất: model tốt "trung bình" chưa chắc tốt lúc cần.` : ""));
    if (overall) {
      const vr = S.modelInfo[overall]?.metrics?.val_rmse;
      if (vr) notes.push(`${short(overall)} trên engine này: RMSE ${M[overall].rmse.toFixed(1)} so với ${vr.toFixed(1)} trung bình 20 engine → ` +
        (M[overall].rmse < vr * 0.85 ? "engine này dễ đoán hơn trung bình." : M[overall].rmse > vr * 1.15 ? "engine này khó đoán hơn trung bình." : "ngang mức trung bình."));
    }
  }

  const late = by("bias").reverse()[0];
  if (late && M[late].bias > 3) notes.push(`${short(late)} có xu hướng đoán muộn trên engine này (bias ${sign(M[late].bias)}, ${M[late].late_share.toFixed(0)}% cycle đoán muộn).`);
  const jit = by("jitter"), calm = jit[0], shaky = jit[jit.length - 1];
  if (jit.length >= 2 && M[shaky].jitter > M[calm].jitter * 1.3)
    notes.push(`${short(shaky)} rung nhất (${M[shaky].jitter.toFixed(1)} cycle/bước), ${short(calm)} mượt nhất (${M[calm].jitter.toFixed(1)}): ` +
      `model mượt cho đèn cảnh báo ổn định hơn.`);

  const alarmed = names.filter((n) => M[n].first_critical);
  if (alarmed.length) {
    const s = alarmed.map((n) => `${short(n)} khi thật còn <b>${M[n].first_critical.true_rul}</b>`).join(", ");
    notes.push(`Báo đỏ lần đầu: ${s}. Số này là tuổi thọ bỏ phí nếu dừng máy ngay lúc báo.`);
  }
  if (trueNow <= p.critical_rul) for (const n of names.filter((q) => !M[q].first_critical))
    notes.push(`<span class="t-crit">${short(n)} CHƯA báo đỏ dù RUL thật chỉ còn ${trueNow}</span>: dùng model này engine sẽ hỏng trước khi được bảo trì.`);
  return notes;
}

init();
