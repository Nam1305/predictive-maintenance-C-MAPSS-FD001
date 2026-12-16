"""Mô phỏng 1 đội (fleet) engine chạy song song, mỗi tick = 1 cycle.

Dữ liệu sensor KHÔNG phải số bịa: mỗi engine phát lại (replay) đúng lịch sử thật của 1 unit
trong train_FD001, chọn từ validation units (model chưa thấy lúc train) → dự đoán trung thực.
Vì là dữ liệu train nên biết RUL thật ở mọi cycle → dashboard so được dự đoán với thực tế.

Sau này có dữ liệu thật (streaming từ máy): thay ReplaySource bằng 1 nguồn khác có cùng
hàm next_reading(); phần dự đoán, cảnh báo, API giữ nguyên.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pm.data import SENSORS, RUL_CAP, add_rul, load_data, load_split

from .predictors import BasePredictor

# Tên vật lý của 14 sensor đã giữ ở bước 1 (theo tài liệu C-MAPSS)
SENSOR_INFO = {
    "s2": ("T24", "Nhiệt độ cửa ra LPC", "°R"),
    "s3": ("T30", "Nhiệt độ cửa ra HPC", "°R"),
    "s4": ("T50", "Nhiệt độ cửa ra LPT", "°R"),
    "s7": ("P30", "Áp suất tổng cửa ra HPC", "psia"),
    "s8": ("Nf", "Tốc độ quạt (fan)", "rpm"),
    "s9": ("Nc", "Tốc độ lõi (core)", "rpm"),
    "s11": ("Ps30", "Áp suất tĩnh cửa ra HPC", "psia"),
    "s12": ("phi", "Tỉ lệ nhiên liệu / Ps30", "pps/psi"),
    "s13": ("NRf", "Tốc độ quạt hiệu chỉnh", "rpm"),
    "s14": ("NRc", "Tốc độ lõi hiệu chỉnh", "rpm"),
    "s15": ("BPR", "Bypass ratio", "–"),
    "s17": ("htBleed", "Bleed enthalpy", "–"),
    "s20": ("W31", "Lưu lượng làm mát HPT", "lbm/s"),
    "s21": ("W32", "Lưu lượng làm mát LPT", "lbm/s"),
}


@dataclass
class Policy:
    """Chính sách cảnh báo / bảo trì. Bước 7 sẽ tối ưu các ngưỡng này theo chi phí."""
    warning_rul: float = 60      # RUL dự đoán ≤ ngưỡng này → vàng (lên kế hoạch bảo trì)
    critical_rul: float = 25     # RUL dự đoán ≤ ngưỡng này → đỏ (nên dừng máy bảo trì ngay)
    auto_maintain: bool = False  # True: tự đưa engine đỏ vào bảo trì, không chờ người bấm
    cost_planned: float = 1.0    # chi phí 1 lần bảo trì theo kế hoạch (đơn vị tương đối)
    cost_failure: float = 10.0   # chi phí 1 lần hỏng đột ngột (dừng máy ngoài kế hoạch, đắt hơn nhiều)
    downtime: int = 8            # số tick engine nằm xưởng (bảo trì hoặc sửa sau hỏng) trước khi chạy lại


class ReplaySource:
    """Nguồn dữ liệu: trả về lần lượt từng dòng của 1 unit thật trong train_FD001."""

    def __init__(self, df_unit: pd.DataFrame, start: int = 0):
        self.df = df_unit.reset_index(drop=True)
        self.pos = start   # chỉ số dòng hiện tại

    @property
    def done(self):
        return self.pos >= len(self.df) - 1   # đã tới cycle cuối cùng (engine hỏng sau cycle này)

    def history(self) -> pd.DataFrame:
        return self.df.iloc[: self.pos + 1]   # mọi cycle đã chạy, tính cả cycle hiện tại

    def current(self) -> pd.Series:
        return self.df.iloc[self.pos]

    def next_reading(self):
        self.pos += 1
        return self.current()


@dataclass
class Engine:
    slot: str                          # vị trí cố định trên dashboard, vd "E07"
    unit: int                          # unit C-MAPSS đang được replay
    source: ReplaySource
    status: str = "ok"                 # ok | warning | critical | maintenance | failed
    downtime_left: int = 0
    preds: dict = field(default_factory=dict)   # {tên model: {cycle: RUL dự đoán}}
    life_no: int = 1                   # đây là "đời" thứ mấy của slot này (sau mỗi lần thay)
    max_rank: int = 0                  # mức cảnh báo cao nhất đã ghi log trong đời này (0 ok, 1 vàng, 2 đỏ)

    @property
    def cycle(self):
        return int(self.source.current()["cycle"])

    @property
    def true_rul(self):
        return int(self.source.current()["RUL"])

    @property
    def total_life(self):
        return len(self.source.df)


class Fleet:
    def __init__(self, predictors: dict[str, BasePredictor], size: int = 12, seed: int = 42):
        self.predictors = predictors
        self.model = "linear_rolling" if "linear_rolling" in predictors else next(iter(predictors))
        self.policy = Policy()
        df = add_rul(load_data("train_FD001"))
        _, val_units = load_split()
        # Chỉ replay validation units: model chưa từng thấy → dự đoán trên dashboard là trung thực
        self.units = {u: g.reset_index(drop=True) for u, g in df[df["unit"].isin(val_units)].groupby("unit")}
        self.sensor_meta = self._sensor_meta(df)
        self.reset(size, seed)

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _sensor_meta(df):
        """Mức 'khoẻ' của từng sensor: mean/std lúc RUL > 125 (engine còn mới) + chiều xuống cấp."""
        healthy = df[df["RUL"] > RUL_CAP]
        meta = {}
        for s in SENSORS:
            # Dấu tương quan với RUL: âm → sensor TĂNG khi engine xuống cấp, dương → GIẢM
            corr = np.corrcoef(df[s], df["RUL"])[0, 1]
            tag, name, unit = SENSOR_INFO[s]
            meta[s] = {"tag": tag, "name": name, "unit": unit,
                       "healthy_mean": float(healthy[s].mean()), "healthy_std": float(healthy[s].std()),
                       "min": float(df[s].min()), "max": float(df[s].max()),
                       "direction": 1 if corr < 0 else -1, "corr_rul": float(corr)}
        return meta

    def reset(self, size: int = 12, seed: int = 42):
        self.rng = random.Random(seed)
        self.tick = 0
        self.events: deque = deque(maxlen=200)
        self.stats = {"cycles": 0, "failures": 0, "maintenances": 0, "wasted_life": 0, "replacements": 0}
        self._queue: list[int] = []   # hàng đợi unit sẽ được lắp vào khi thay engine
        self.engines = []
        for i in range(size):
            unit = self._next_unit()
            df = self.units[unit]
            # Engine khởi đầu ở các giai đoạn tuổi thọ khác nhau (0–70% đời) để fleet "lệch pha"
            start = self.rng.randint(0, int(len(df) * 0.7))
            e = Engine(slot=f"E{i + 1:02d}", unit=unit, source=ReplaySource(df, start))
            self.engines.append(e)
            self._predict(e, backfill=True)
            self._update_status(e)
        self._log(None, "info", f"Khởi tạo fleet {size} engine, model = {self.model}")

    def _next_unit(self) -> int:
        if not self._queue:   # hết hàng đợi → xáo lại toàn bộ validation units
            self._queue = list(self.units)
            self.rng.shuffle(self._queue)
        return self._queue.pop()

    # ------------------------------------------------------------------ prediction
    def _predict(self, e: Engine, backfill=False, model: str | None = None):
        """Dự đoán RUL cho cycle hiện tại. backfill=True: dự đoán cho cả lịch sử (để vẽ biểu đồ)."""
        name = model or self.model
        p = self.predictors[name]
        cache = e.preds.setdefault(name, {})
        hist = e.source.history()
        rows = range(len(hist)) if backfill else [len(hist) - 1]
        for i in rows:
            c = int(hist["cycle"].iloc[i])
            if c in cache or i + 1 < p.min_history:
                continue
            h = hist.iloc[: i + 1]   # chỉ dữ liệu tới cycle đó: không nhìn trước tương lai
            cache[c] = round(p.predict(h, {"true_rul": int(h["RUL"].iloc[-1]), "unit": e.unit}), 2)

    def pred_rul(self, e: Engine):
        return e.preds.get(self.model, {}).get(e.cycle)

    def _update_status(self, e: Engine):
        if e.status in ("maintenance", "failed"):
            return
        r = self.pred_rul(e)
        old = e.status
        rank = {"ok": 0, "warning": 1, "critical": 2}
        # Hysteresis: đã lên mức cao thì phải vượt ngưỡng + HYST mới được hạ mức.
        # Dự đoán dao động quanh ngưỡng (vd 24 → 27 → 23) sẽ không làm đèn nhấp nháy đỏ/vàng liên tục.
        HYST = 5
        crit = self.policy.critical_rul + (HYST if old == "critical" else 0)
        warn = self.policy.warning_rul + (HYST if old in ("warning", "critical") else 0)
        if r is None:
            e.status = "ok"
        elif r <= crit:
            e.status = "critical"
        elif r <= warn:
            e.status = "warning"
        else:
            e.status = "ok"
        # Chỉ ghi log lần ĐẦU engine lên 1 mức trong đời hiện tại, tránh log lặp lại
        if rank[e.status] > e.max_rank:
            e.max_rank = rank[e.status]
            kind = "critical" if e.status == "critical" else "warning"
            msg = ("RUL dự đoán %.0f ≤ %g → NÊN BẢO TRÌ NGAY" if kind == "critical"
                   else "RUL dự đoán %.0f ≤ %g → lên kế hoạch bảo trì") % (
                r, self.policy.critical_rul if kind == "critical" else self.policy.warning_rul)
            self._log(e, kind, msg)

    # ------------------------------------------------------------------ simulation
    def step(self):
        """Tiến 1 tick cho cả fleet."""
        self.tick += 1
        for e in self.engines:
            if e.status in ("maintenance", "failed"):
                e.downtime_left -= 1
                if e.downtime_left <= 0:
                    self._install_new(e)
                continue
            if e.source.done:
                # Tới cycle cuối mà chưa bảo trì → hỏng đột ngột (unplanned failure)
                e.status, e.downtime_left = "failed", self.policy.downtime
                self.stats["failures"] += 1
                self._log(e, "failure", f"HỎNG tại cycle {e.cycle} (chưa được bảo trì)")
                continue
            e.source.next_reading()
            self.stats["cycles"] += 1
            self._predict(e)
            self._update_status(e)
            if self.policy.auto_maintain and e.status == "critical":
                self.maintain(e.slot, auto=True)

    def maintain(self, slot: str, auto=False) -> Engine:
        e = self.get(slot)
        if e.status in ("maintenance", "failed"):
            return e
        wasted = e.true_rul   # số cycle còn chạy được nhưng bị "bỏ phí" vì bảo trì sớm
        e.status, e.downtime_left = "maintenance", self.policy.downtime
        self.stats["maintenances"] += 1
        self.stats["wasted_life"] += wasted
        who = "Tự động" if auto else "Vận hành viên"
        self._log(e, "maintenance", f"{who} dừng máy bảo trì tại cycle {e.cycle} (RUL thật còn {wasted})")
        return e

    def _install_new(self, e: Engine):
        """Bảo trì / sửa xong → slot chạy lại với 1 unit 'mới' (lịch sử replay khác)."""
        e.unit = self._next_unit()
        e.source = ReplaySource(self.units[e.unit], 0)
        e.preds, e.status, e.life_no, e.max_rank = {}, "ok", e.life_no + 1, 0
        self.stats["replacements"] += 1
        self._predict(e)
        self._update_status(e)
        self._log(e, "info", f"Chạy lại với unit #{e.unit}")

    def set_model(self, name: str):
        if name not in self.predictors:
            raise KeyError(name)
        self.model = name
        for e in self.engines:   # tính lại dự đoán cả lịch sử để biểu đồ đổi theo model mới
            if e.status not in ("maintenance", "failed"):
                self._predict(e, backfill=True)
                self._update_status(e)
        self._log(None, "info", f"Đổi model → {name}")

    # ------------------------------------------------------------------ views
    def get(self, slot: str) -> Engine:
        for e in self.engines:
            if e.slot == slot:
                return e
        raise KeyError(slot)

    def _log(self, e: Engine | None, kind: str, msg: str):
        self.events.appendleft({"tick": self.tick, "slot": e.slot if e else None,
                                "unit": e.unit if e else None, "kind": kind, "message": msg})

    def kpis(self):
        s, p = self.stats, self.policy
        counts = {k: sum(e.status == k for e in self.engines)
                  for k in ("ok", "warning", "critical", "maintenance", "failed")}
        return {**s, **counts, "tick": self.tick,
                "cost": s["maintenances"] * p.cost_planned + s["failures"] * p.cost_failure}

    def engine_summary(self, e: Engine, spark=40):
        cache = e.preds.get(self.model, {})
        cycles = sorted(cache)[-spark:]
        # Trung bình 10 cycle gần nhất: sensor C-MAPSS rất nhiễu, đọc 1 giá trị đơn lẻ dễ báo động giả
        recent = e.source.history().tail(10)[SENSORS].mean()
        return {
            "slot": e.slot, "unit": e.unit, "cycle": e.cycle, "status": e.status,
            "pred_rul": self.pred_rul(e), "true_rul": e.true_rul, "total_life": e.total_life,
            "life_no": e.life_no, "downtime_left": e.downtime_left,
            "spark": [cache[c] for c in cycles],
            "sensors": {s: float(recent[s]) for s in SENSORS},
        }

    def engine_detail(self, e: Engine):
        hist = e.source.history()
        cache = e.preds.get(self.model, {})
        return {
            **self.engine_summary(e),
            "history": {
                "cycle": hist["cycle"].astype(int).tolist(),
                "true_rul": hist["RUL"].clip(upper=RUL_CAP).astype(int).tolist(),
                "pred_rul": [cache.get(int(c)) for c in hist["cycle"]],
                "sensors": {s: hist[s].round(4).tolist() for s in SENSORS},
            },
        }
