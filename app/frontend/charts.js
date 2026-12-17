// Vẽ biểu đồ bằng SVG thuần, không cần thư viện ngoài (chạy được cả khi không có mạng).
// Mỗi lần dữ liệu đổi thì vẽ lại toàn bộ bằng innerHTML: đơn giản, đủ nhanh cho vài trăm điểm.

const Charts = (() => {
  // Đổi giá trị dữ liệu sang toạ độ pixel: [d0, d1] → [r0, r1]
  const scale = (d0, d1, r0, r1) => (v) => (d1 === d0 ? (r0 + r1) / 2 : r0 + ((v - d0) / (d1 - d0)) * (r1 - r0));

  // Nối các điểm thành path; null làm đứt nét (vd. model chưa đủ lịch sử để dự đoán)
  function path(xs, ys, sx, sy) {
    let d = "", pen = false;
    for (let i = 0; i < xs.length; i++) {
      if (ys[i] == null || Number.isNaN(ys[i])) { pen = false; continue; }
      d += (pen ? "L" : "M") + sx(xs[i]).toFixed(1) + "," + sy(ys[i]).toFixed(1);
      pen = true;
    }
    return d;
  }

  // Bước chia trục "đẹp" (1, 2, 5 × 10^k) để nhãn trục là số tròn
  function niceTicks(lo, hi, n = 4) {
    const span = hi - lo || 1;
    const step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
    const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= step0);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }

  // Biểu đồ nhỏ trên thẻ engine: đường RUL dự đoán + đường ngưỡng
  function sparkline(el, values, { min = 0, max = 125, color = "#6b7686", lines = [] } = {}) {
    const w = el.clientWidth || 200, h = el.clientHeight || 38;
    const xs = values.map((_, i) => i);
    const sx = scale(0, Math.max(values.length - 1, 1), 0, w);
    const sy = scale(min, max, h - 2, 2);
    const hl = lines.map((l) =>
      `<line x1="0" x2="${w}" y1="${sy(l.y)}" y2="${sy(l.y)}" stroke="${l.color}" stroke-width="1" stroke-dasharray="3 3" opacity=".6"/>`).join("");
    const d = path(xs, values, sx, sy);
    // Vùng tô dưới đường cho dễ nhìn xu hướng
    const area = values.length > 1 ? `${d}L${sx(values.length - 1)},${h}L0,${h}Z` : "";
    el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">${hl}
      <path d="${area}" fill="${color}" opacity=".12"/>
      <path d="${d}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round"/></svg>`;
  }

  // Biểu đồ đầy đủ có trục: dùng trong bảng chi tiết.
  // Tuỳ chọn thêm: hover (crosshair + tooltip theo cycle), endLabels (tên series ở cuối đường), legend.
  function lineChart(el, opts) {
    el._opts = opts;
    if (opts.hover && !el._hoverBound) {
      // Gắn sự kiện 1 lần; mỗi lần dữ liệu đổi (poll 500 ms) vẽ lại nhưng vẫn giữ vị trí chuột
      el._hoverBound = true;
      el.style.position = "relative";
      el.addEventListener("mousemove", (ev) => { el._mx = ev.clientX - el.getBoundingClientRect().left; draw(el); });
      el.addEventListener("mouseleave", () => { el._mx = null; draw(el); });
    }
    draw(el);
  }

  // Đẩy các nhãn cuối đường ra xa nhau tối thiểu `gap` px để không chồng chữ
  function spread(items, gap, lo, hi) {
    items.sort((a, b) => a.y - b.y);
    for (let i = 1; i < items.length; i++) items[i].y = Math.max(items[i].y, items[i - 1].y + gap);
    const over = items.length ? items[items.length - 1].y - hi : 0;
    if (over > 0) for (const it of items) it.y -= over;
    for (const it of items) it.y = Math.max(it.y, lo);
    return items;
  }

  function draw(el) {
    const { x, series, ymin, ymax, bands = [], hlines = [], compact = false,
            hover = false, endLabels = false, legend = true, fmt = (v) => v.toFixed(1) } = el._opts;
    const w = el.clientWidth || 400, h = el.clientHeight || 200;
    const m = compact ? { l: 4, r: 4, t: 4, b: 4 } : { l: 40, r: endLabels ? 118 : 12, t: 10, b: 24 };
    const all = series.flatMap((s) => s.values).filter((v) => v != null);
    const lo = ymin ?? Math.min(...all, ...bands.map((b) => b.y0));
    const hi = ymax ?? Math.max(...all, ...bands.map((b) => b.y1));
    const pad = (hi - lo) * 0.05 || 1;
    const y0 = ymin ?? lo - pad, y1 = ymax ?? hi + pad;
    const sx = scale(x[0], x[x.length - 1], m.l, w - m.r);
    const sy = scale(y0, y1, h - m.b, m.t);
    let s = "";
    for (const b of bands) {   // dải nền, vd vùng khoẻ hoặc vùng nguy hiểm
      const top = sy(Math.min(b.y1, y1)), bot = sy(Math.max(b.y0, y0));
      if (bot > top) s += `<rect x="${m.l}" width="${w - m.l - m.r}" y="${top}" height="${bot - top}" fill="${b.color}"/>`;
    }
    if (!compact) {
      s += `<g class="ax">`;
      for (const t of niceTicks(y0, y1)) s += `<line x1="${m.l}" x2="${w - m.r}" y1="${sy(t)}" y2="${sy(t)}" opacity=".5"/><text x="${m.l - 6}" y="${sy(t) + 3}" text-anchor="end">${t}</text>`;
      for (const t of niceTicks(x[0], x[x.length - 1], 6)) s += `<text x="${sx(t)}" y="${h - 6}" text-anchor="middle">${t}</text>`;
      s += `<text x="${w - m.r}" y="${h - 6}" text-anchor="end" opacity=".7">cycle</text></g>`;
    }
    for (const l of hlines) {
      s += `<line x1="${m.l}" x2="${w - m.r}" y1="${sy(l.y)}" y2="${sy(l.y)}" stroke="${l.color}" stroke-dasharray="4 4" opacity=".8"/>`;
      if (l.label && !compact) s += `<text x="${w - m.r - 2}" y="${sy(l.y) - 4}" text-anchor="end" fill="${l.color}" font-size="10">${l.label}</text>`;
    }
    for (const se of series) {
      s += `<path d="${path(x, se.values, sx, sy)}" fill="none" stroke="${se.color}" stroke-width="${se.width || 1.6}"
        ${se.dash ? `stroke-dasharray="${se.dash}"` : ""} opacity="${se.opacity ?? 1}" stroke-linejoin="round"/>`;
    }
    // Chấm ở điểm mới nhất của series đầu tiên: "bây giờ" đang ở đâu
    const last = series[0].values.length - 1;
    if (last >= 0 && series[0].values[last] != null)
      s += `<circle cx="${sx(x[last])}" cy="${sy(series[0].values[last])}" r="3.5" fill="${series[0].color}" stroke="#fff" stroke-width="2"/>`;
    // Nhãn ở cuối mỗi đường: đoạn màu (nhận diện) + chữ màu text (không tô chữ bằng màu series)
    if (endLabels && !compact) {
      const items = series.filter((q) => q.label && q.values[last] != null)
        .map((q) => ({ q, y: sy(q.values[last]) }));
      for (const it of spread(items, 13, m.t + 4, h - m.b)) {
        const xa = w - m.r + 6;
        s += `<line x1="${xa}" x2="${xa + 10}" y1="${it.y}" y2="${it.y}" stroke="${it.q.color}" stroke-width="2.5" ${it.q.dash ? `stroke-dasharray="3 2"` : ""}/>
              <text x="${xa + 14}" y="${it.y + 4}" class="chart-legend" font-size="11">${it.q.label} ${fmt(it.q.values[last])}</text>`;
      }
    }
    // Chú thích dạng hàng trên cùng (tắt được khi đã có chú thích HTML bên ngoài)
    if (legend && !compact) {
      let lx = m.l + 8;
      for (const se of series.filter((q) => q.label)) {
        s += `<line x1="${lx}" x2="${lx + 16}" y1="${m.t + 8}" y2="${m.t + 8}" stroke="${se.color}" stroke-width="2" ${se.dash ? `stroke-dasharray="${se.dash}"` : ""}/>
              <text x="${lx + 20}" y="${m.t + 11}" class="chart-legend" font-size="11">${se.label}</text>`;
        lx += 30 + se.label.length * 6;
      }
    }
    // Crosshair: đường dọc ở cycle gần chuột nhất + chấm trên mỗi series + tooltip liệt kê giá trị
    let tip = "";
    if (hover && el._mx != null && el._mx >= m.l && el._mx <= w - m.r) {
      const xv = x[0] + ((el._mx - m.l) / (w - m.l - m.r)) * (x[x.length - 1] - x[0]);
      let i = 0;
      for (let k = 1; k < x.length; k++) if (Math.abs(x[k] - xv) < Math.abs(x[i] - xv)) i = k;
      const cx = sx(x[i]);
      s += `<line x1="${cx}" x2="${cx}" y1="${m.t}" y2="${h - m.b}" stroke="#5d6774" stroke-width="1" opacity=".6"/>`;
      const rows = series.filter((q) => q.label && q.values[i] != null);
      for (const q of rows) s += `<circle cx="${cx}" cy="${sy(q.values[i])}" r="4" fill="${q.color}" stroke="#fff" stroke-width="2"/>`;
      const left = cx + 14 + 170 > w ? cx - 14 - 170 : cx + 14;
      tip = `<div class="chart-tip" style="left:${left}px;top:${m.t}px"><b>cycle ${x[i]}</b>` +
        rows.map((q) => `<div><i style="background:${q.color}"></i>${q.label}<span>${fmt(q.values[i])}</span></div>`).join("") + `</div>`;
    }
    el.innerHTML = `<svg viewBox="0 0 ${w} ${h}">${s}</svg>${tip}`;
  }

  return { sparkline, lineChart };
})();
