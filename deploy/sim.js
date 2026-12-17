// Bản JS của app/backend/simulator.py + các route trong main.py, chạy NGAY TRÊN TRÌNH DUYỆT.
// Dùng cho bản deploy tĩnh (không có server Python): file này thay window.fetch, mọi request "/api/..."
// của app.js được trả lời tại chỗ, app.js và charts.js giữ nguyên không sửa dòng nào.
//
// Số dự đoán RUL KHÔNG tính ở đây: deploy/build_static.py đã chạy chính các model thật (Linear, GB, LSTM)
// cho mọi cycle của 20 validation unit, lưu trong data.json. File này chỉ lặp lại logic mô phỏng:
// tick, ngưỡng + hysteresis, bảo trì, hỏng, thay engine, chi phí, bảng so sánh model.
// Mỗi người mở trang có 1 fleet riêng (khác bản server: mọi người dùng chung 1 fleet).
(() => {
  "use strict";

  const realFetch = window.fetch.bind(window);
  let D = null;   // nội dung data.json
  const ready = realFetch("data.json").then((r) => r.json()).then((d) => { D = d; boot(); });

  // ------------------------------------------------------------------ số ngẫu nhiên có seed
  // Python dùng random.Random(seed); JS không có sẵn → mulberry32: nhỏ, nhanh, cùng seed thì cùng dãy số,
  // nên Reset luôn ra cùng 1 fleet ban đầu (giống bản server, dù dãy số khác Python)
  function makeRng(seed) {
    let a = seed >>> 0;
    const next = () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    return {
      randint: (lo, hi) => lo + Math.floor(next() * (hi - lo + 1)),   // gồm cả 2 đầu, như Python
      shuffle: (arr) => {   // Fisher–Yates
        for (let i = arr.length - 1; i > 0; i--) {
          const j = Math.floor(next() * (i + 1));
          [arr[i], arr[j]] = [arr[j], arr[i]];
        }
      },
    };
  }

  // ------------------------------------------------------------------ trạng thái fleet
  const F = {
    running: true, speed: 2,   // giống SimState trong main.py
    model: null, policy: null, tick: 0, events: [], stats: null, queue: [], engines: [], rng: null, unitIds: [],
  };
  const RANK = { ok: 0, warning: 1, critical: 2 };
  const HYST = 5;
  const DOWN = (e) => e.status === "maintenance" || e.status === "failed";

  // Engine chỉ lưu unit đang replay + vị trí pos (dòng hiện tại); mọi thứ khác tra trong data.json
  const U = (e) => D.units[e.unit];
  const cycleOf = (e) => U(e).cycle[e.pos];
  const trueRul = (e) => U(e).rul[e.pos];
  const isDone = (e) => e.pos >= U(e).cycle.length - 1;   // tới cycle cuối: sau cycle này engine hỏng
  const predRul = (e, model = F.model) => U(e).pred[model][e.pos];

  function boot() {
    F.model = D.default_model;
    F.policy = { ...D.policy };
    F.unitIds = Object.keys(D.units).map(Number).sort((a, b) => a - b);
    reset(12, 42);
    loop();
  }

  function loop() {
    // Giống sim_loop: mỗi 1/speed giây 1 tick. Lỗi 1 tick thì ghi console rồi chạy tiếp, không đứng hình
    if (F.running) {
      try { step(); } catch (err) { console.error("[sim] tick lỗi", err); }
    }
    setTimeout(loop, 1000 / F.speed);
  }

  function reset(size = 12, seed = 42) {
    F.rng = makeRng(seed);
    F.tick = 0;
    F.events = [];
    F.stats = { cycles: 0, failures: 0, maintenances: 0, wasted_life: 0, replacements: 0 };
    F.queue = [];
    F.engines = [];
    for (let i = 0; i < size; i++) {
      const unit = nextUnit();
      // Engine khởi đầu ở các giai đoạn tuổi thọ khác nhau (0–70% đời) để fleet "lệch pha"
      const start = F.rng.randint(0, Math.floor(D.units[unit].cycle.length * 0.7));
      const e = { slot: `E${String(i + 1).padStart(2, "0")}`, unit, pos: start, status: "ok",
                  downtime_left: 0, life_no: 1, max_rank: 0 };
      F.engines.push(e);
      updateStatus(e);
    }
    log(null, "info", `Khởi tạo fleet ${size} engine, model = ${F.model}`);
  }

  function nextUnit() {
    if (!F.queue.length) {   // hết hàng đợi → xáo lại toàn bộ validation units
      F.queue = F.unitIds.slice();
      F.rng.shuffle(F.queue);
    }
    return F.queue.pop();
  }

  function updateStatus(e) {
    if (DOWN(e)) return;
    const r = predRul(e);
    const old = e.status;
    // Hysteresis: đã lên mức cao thì phải vượt ngưỡng + HYST mới được hạ mức (đèn không nhấp nháy)
    const crit = F.policy.critical_rul + (old === "critical" ? HYST : 0);
    const warn = F.policy.warning_rul + (old === "warning" || old === "critical" ? HYST : 0);
    if (r == null) e.status = "ok";
    else if (r <= crit) e.status = "critical";
    else if (r <= warn) e.status = "warning";
    else e.status = "ok";
    // Chỉ ghi log lần ĐẦU engine lên 1 mức trong đời hiện tại
    if (RANK[e.status] > e.max_rank) {
      e.max_rank = RANK[e.status];
      const msg = e.status === "critical"
        ? `RUL dự đoán ${r.toFixed(0)} ≤ ${+F.policy.critical_rul} → NÊN BẢO TRÌ NGAY`
        : `RUL dự đoán ${r.toFixed(0)} ≤ ${+F.policy.warning_rul} → lên kế hoạch bảo trì`;
      log(e, e.status === "critical" ? "critical" : "warning", msg);
    }
  }

  function step() {
    F.tick += 1;
    for (const e of F.engines) {
      if (DOWN(e)) {
        e.downtime_left -= 1;
        if (e.downtime_left <= 0) installNew(e);
        continue;
      }
      if (isDone(e)) {
        // Tới cycle cuối mà chưa bảo trì → hỏng đột ngột (unplanned failure)
        e.status = "failed";
        e.downtime_left = F.policy.downtime;
        F.stats.failures += 1;
        log(e, "failure", `HỎNG tại cycle ${cycleOf(e)} (chưa được bảo trì)`);
        continue;
      }
      e.pos += 1;
      F.stats.cycles += 1;
      updateStatus(e);
      if (F.policy.auto_maintain && e.status === "critical") maintain(e.slot, true);
    }
  }

  function maintain(slot, auto = false) {
    const e = get(slot);
    if (DOWN(e)) return e;
    const wasted = trueRul(e);   // số cycle còn chạy được nhưng bị "bỏ phí" vì bảo trì sớm
    e.status = "maintenance";
    e.downtime_left = F.policy.downtime;
    F.stats.maintenances += 1;
    F.stats.wasted_life += wasted;
    log(e, "maintenance", `${auto ? "Tự động" : "Vận hành viên"} dừng máy bảo trì tại cycle ${cycleOf(e)} (RUL thật còn ${wasted})`);
    return e;
  }

  function installNew(e) {
    // Bảo trì / sửa xong → slot chạy lại với 1 unit "mới" từ cycle đầu
    e.unit = nextUnit();
    e.pos = 0;
    e.status = "ok";
    e.life_no += 1;
    e.max_rank = 0;
    F.stats.replacements += 1;
    updateStatus(e);
    log(e, "info", `Chạy lại với unit #${e.unit}`);
  }

  function setModel(name) {
    if (!D.models.some((m) => m.name === name)) throw httpError(404, `model ${name} not registered`);
    F.model = name;
    for (const e of F.engines) if (!DOWN(e)) updateStatus(e);
    log(null, "info", `Đổi model → ${name}`);
  }

  function get(slot) {
    const e = F.engines.find((x) => x.slot === slot);
    if (!e) throw httpError(404, `engine ${slot} not found`);
    return e;
  }

  function log(e, kind, message) {
    F.events.unshift({ tick: F.tick, slot: e ? e.slot : null, unit: e ? e.unit : null, kind, message });
    if (F.events.length > 200) F.events.pop();   // giống deque(maxlen=200)
  }

  // ------------------------------------------------------------------ dữ liệu trả cho frontend
  function kpis() {
    const counts = {};
    for (const k of ["ok", "warning", "critical", "maintenance", "failed"]) {
      counts[k] = F.engines.filter((e) => e.status === k).length;
    }
    const s = F.stats, p = F.policy;
    return { ...s, ...counts, tick: F.tick, cost: s.maintenances * p.cost_planned + s.failures * p.cost_failure };
  }

  function engineSummary(e, spark = 40) {
    const u = U(e);
    const lo = Math.max(0, e.pos - 10 + 1);
    const sensors = {};
    // Trung bình 10 cycle gần nhất: sensor C-MAPSS rất nhiễu, đọc 1 giá trị đơn lẻ dễ báo động giả
    for (const s of D.meta.sensors) {
      const xs = u.s[s].slice(lo, e.pos + 1);
      sensors[s] = xs.reduce((a, b) => a + b, 0) / xs.length;
    }
    return {
      slot: e.slot, unit: e.unit, cycle: cycleOf(e), status: e.status,
      pred_rul: predRul(e), true_rul: trueRul(e), total_life: u.cycle.length,
      life_no: e.life_no, downtime_left: e.downtime_left,
      spark: u.pred[F.model].slice(Math.max(0, e.pos - spark + 1), e.pos + 1),
      sensors,
    };
  }

  function engineDetail(e) {
    const u = U(e), n = e.pos + 1;
    const sensors = {};
    for (const s of D.meta.sensors) sensors[s] = u.s[s].slice(0, n);
    return {
      ...engineSummary(e),
      history: {
        cycle: u.cycle.slice(0, n),
        true_rul: u.rul.slice(0, n).map((r) => Math.min(r, D.meta.rul_cap)),
        pred_rul: u.pred[F.model].slice(0, n),
        sensors,
      },
      compare: compareModels(e),
    };
  }

  function compareModels(e) {
    if (DOWN(e)) return null;   // engine đang nằm xưởng: không có dữ liệu đời mới để so
    const u = U(e), n = e.pos + 1;
    const truth = u.rul.slice(0, n).map((r) => Math.min(r, D.meta.rul_cap));
    const out = {};
    for (const m of D.models) {
      if (!m.compare) continue;   // Mock "nhìn trộm" đáp án → không đưa vào so sánh
      const pred = u.pred[m.name].slice(0, n);
      out[m.name] = { pred, ...compareStats(pred, truth) };
    }
    return { models: out, active: F.model };
  }

  const r2 = (x) => (x == null || !Number.isFinite(x) ? null : Math.round(x * 100) / 100);
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  const rmse = (xs) => (xs.length ? Math.sqrt(mean(xs.map((d) => d * d))) : null);

  function compareStats(pred, truth) {
    // err = dự đoán − thật (cap 125): > 0 là đoán MUỘN (nguy hiểm)
    const err = pred.map((p, i) => p - truth[i]);
    const near = err.filter((_, i) => truth[i] <= 50);   // vùng gần hỏng: nơi quyết định bảo trì thật sự xảy ra
    const firstAlarm = (th) => {
      const i = pred.findIndex((p) => p <= th);
      return i < 0 ? null : { index: i, true_rul: truth[i] };
    };
    const last = pred.length - 1;
    return {
      now: r2(pred[last]),
      err_now: r2(err[last]),
      rmse: r2(rmse(err)),
      rmse_near: near.length ? r2(rmse(near)) : null,
      bias: r2(mean(err)),
      late_share: r2((err.filter((d) => d > 0).length / err.length) * 100),
      // Độ "rung": trung bình |dự đoán(t) − dự đoán(t−1)|: model rung nhiều → đèn cảnh báo dễ nhấp nháy
      jitter: pred.length > 1 ? r2(mean(pred.slice(1).map((p, i) => Math.abs(p - pred[i])))) : null,
      first_warning: firstAlarm(F.policy.warning_rul),
      first_critical: firstAlarm(F.policy.critical_rul),
    };
  }

  // ------------------------------------------------------------------ "API" giống main.py
  const simState = () => ({ running: F.running, speed: F.speed, model: F.model, policy: { ...F.policy }, kpis: kpis() });
  const modelsInfo = () => ({ active: F.model, models: D.models });

  function httpError(status, detail) {
    const err = new Error(detail);
    err.status = status;
    return err;
  }

  function route(method, path, body, query) {
    let m;
    if (path === "/health") return { ok: true, models: D.models.map((x) => x.name) };
    if (path === "/meta") return D.meta;
    if (path === "/models") return modelsInfo();
    if (path === "/models/active" && method === "POST") { setModel(body.model); return modelsInfo(); }
    if (path === "/sim/state") return simState();
    if (path === "/sim/control" && method === "POST") {
      if (body.speed != null) F.speed = Math.min(50, Math.max(0.25, +body.speed));
      if (body.action === "start") F.running = true;
      else if (body.action === "pause") F.running = false;
      else if (body.action === "step") { F.running = false; step(); }
      else if (body.action === "reset") {
        const size = body.fleet_size ? Math.min(40, Math.max(1, +body.fleet_size)) : F.engines.length;
        reset(size, body.seed != null ? +body.seed : 42);
      } else if (body.action !== "speed") throw httpError(400, `unknown action ${body.action}`);
      return simState();
    }
    if (path === "/sim/policy" && method === "POST") {
      for (const k of ["warning_rul", "critical_rul", "auto_maintain", "cost_planned", "cost_failure", "downtime"]) {
        if (body[k] != null) F.policy[k] = body[k];
      }
      for (const e of F.engines) updateStatus(e);   // áp ngưỡng mới ngay cho mọi engine
      return simState();
    }
    if (path === "/fleet") {
      return { tick: F.tick, model: F.model, kpis: kpis(),
               engines: F.engines.map((e) => engineSummary(e)), events: F.events.slice(0, 40) };
    }
    if ((m = path.match(/^\/engines\/([^/]+)\/maintain$/)) && method === "POST") return engineSummary(maintain(m[1]));
    if ((m = path.match(/^\/engines\/([^/]+)$/))) return engineDetail(get(m[1]));
    if (path === "/events") return F.events.slice(0, +(query.get("limit") || 100));
    if (path === "/predict") throw httpError(501, "Bản deploy tĩnh không có server Python: /api/predict chỉ có khi chạy uvicorn.");
    throw httpError(404, "Not Found");
  }

  const json = (data, status = 200) =>
    new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

  // Thay fetch: request có "/api/" thì trả lời tại chỗ, còn lại (data.json, ...) đi mạng như bình thường
  window.fetch = async (input, init = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    const i = url.pathname.indexOf("/api/");
    if (i < 0) return realFetch(input, init);
    await ready;   // chờ data.json tải xong (lần đầu mở trang)
    const method = (init.method || "GET").toUpperCase();
    const body = init.body ? JSON.parse(init.body) : {};
    try {
      return json(route(method, url.pathname.slice(i + 4), body, url.searchParams));
    } catch (err) {
      if (err.status) return json({ detail: err.message }, err.status);
      console.error(err);
      return json({ detail: String(err) }, 500);
    }
  };
})();
