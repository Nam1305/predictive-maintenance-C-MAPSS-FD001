"""Predictor plug-ins: mỗi model dự đoán RUL là 1 class có cùng giao diện `predict(history)`.

Muốn cắm model mới (Random Forest bước 4, LSTM bước 5...) thì:
  1. Viết class kế thừa BasePredictor, cài đặt `predict(history, context) -> float`.
  2. Đăng ký vào REGISTRY ở cuối file (hàm build_registry).
Simulator và API không cần sửa gì: chúng chỉ gọi predict() qua tên model.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from pm.data import ROOT, SENSORS, RUL_CAP, add_rul, load_data, load_split
from pm.features import add_rolling_features

MODELS_DIR = ROOT / "models"   # model đã train lưu ở đây (thư mục này không đưa vào git)
WINDOWS = (10, 30)             # giống bước 3: cửa sổ trượt 10 và 30 cycle


class BasePredictor:
    """Giao diện chung. history = DataFrame các cycle đã chạy của 1 engine (cột cycle + sensor),
    sắp theo cycle tăng dần, dòng cuối là cycle hiện tại. Trả về RUL dự đoán (số cycle còn lại)."""

    name = "base"
    label = "Base"
    description = ""
    min_history = 1   # số cycle tối thiểu cần có trước khi model dự đoán được (LSTM sẽ cần nhiều hơn)

    def predict(self, history: pd.DataFrame, context: dict | None = None) -> float:
        raise NotImplementedError

    def info(self) -> dict:
        # Thông tin hiển thị trên dashboard (dropdown chọn model)
        return {"name": self.name, "label": self.label,
                "description": self.description, "min_history": self.min_history}


class MockPredictor(BasePredictor):
    """Model GIẢ để xem mô phỏng: lấy RUL thật (biết được vì đang replay dữ liệu train) + nhiễu.
    Chỉ dùng để demo giao diện, KHÔNG phải model thật: nó "nhìn trộm" đáp án."""

    name = "mock"
    label = "Mock (RUL thật + nhiễu)"
    description = "Oracle giả lập: RUL thật đã cap 125 cộng nhiễu Gaussian. Chỉ để demo UI."

    def predict(self, history, context=None):
        true_rul = (context or {}).get("true_rul", RUL_CAP)
        cycle = int(history["cycle"].iloc[-1])
        unit = int((context or {}).get("unit", 0))
        # Seed cố định theo (unit, cycle): cùng 1 thời điểm thì luôn ra cùng 1 dự đoán (lặp lại được)
        rng = np.random.default_rng(unit * 100_000 + cycle)
        # Nhiễu lớn khi còn xa hỏng, nhỏ dần khi gần hỏng: giống model thật thường hành xử
        sigma = 3 + 0.08 * min(true_rul, RUL_CAP)
        return float(max(0.0, min(true_rul, RUL_CAP) + rng.normal(0, sigma)))


def last_row_features(history: pd.DataFrame, sensors=SENSORS, windows=WINDOWS) -> np.ndarray:
    """Tính feature rolling window CHỈ cho dòng cuối của history, bằng numpy.

    Cho kết quả giống hệt add_rolling_features() (bước 3) tại dòng cuối, nhưng nhanh hơn nhiều:
    mỗi tick mô phỏng chỉ cần feature của cycle hiện tại, không cần tính lại cả lịch sử.
    Thứ tự feature cũng giống: for w in windows: for s in sensors: mean, std, slope.
    """
    t_all = history["cycle"].to_numpy(dtype=float)
    out = []
    for w in windows:
        t = t_all[-w:]                      # tối đa w cycle gần nhất (đầu đời engine thì ít hơn)
        n = len(t)
        for s in sensors:
            x = history[s].to_numpy(dtype=float)[-w:]
            mean = x.mean()
            std = x.std(ddof=1) if n >= 2 else 0.0   # pandas rolling std dùng ddof=1; <2 điểm → 0
            if n >= 2:
                # Công thức slope bình phương tối thiểu, giống rolling_slope()
                denom = n * (t * t).sum() - t.sum() ** 2
                slope = (n * (t * x).sum() - t.sum() * x.sum()) / denom if denom != 0 else 0.0
            else:
                slope = 0.0
            out += [mean, std, slope]
    return np.asarray(out, dtype=float)


class LinearRollingPredictor(BasePredictor):
    """Model thật từ bước 3: Linear Regression trên feature rolling window (val RMSE ≈ 14.8).
    Train trên train_units lúc khởi động (vài giây) rồi lưu ra models/ để lần sau load luôn."""

    name = "linear_rolling"
    label = "Linear Regression (rolling window)"
    description = "Baseline bước 3: 84 feature mean/std/slope (cửa sổ 10, 30), train trên 80% engine."
    path = MODELS_DIR / "dashboard_linear_rolling.joblib"

    def __init__(self):
        if self.path.exists():
            self.model = joblib.load(self.path)
        else:
            self.model = self._train()
            MODELS_DIR.mkdir(exist_ok=True)
            joblib.dump(self.model, self.path)

    @staticmethod
    def _train():
        t0 = time.time()
        train_units, _ = load_split()   # chỉ train trên train_units → engine validation là "chưa thấy"
        df = add_rul(load_data("train_FD001"))
        df = df[df["unit"].isin(train_units)]
        df, feats = add_rolling_features(df, SENSORS, WINDOWS)
        model = LinearRegression().fit(df[feats].to_numpy(), df["RUL_capped"].to_numpy())
        print(f"[predictors] trained linear_rolling in {time.time() - t0:.1f}s")
        return model

    def predict(self, history, context=None):
        x = last_row_features(history).reshape(1, -1)
        # Model tuyến tính có thể ra số âm hoặc > 125 → kẹp về [0, RUL_CAP] cho dễ đọc
        return float(np.clip(self.model.predict(x)[0], 0, RUL_CAP))


class JoblibPredictor(BasePredictor):
    """Khung sẵn cho model sklearn bước 4 (Random Forest / Gradient Boosting).

    Chỉ cần lưu model ở bước 4: joblib.dump(model, "models/tree.joblib"), dùng CÙNG feature
    rolling window như bước 3. File tồn tại thì model tự hiện trên dashboard.
    """

    def __init__(self, name, label, path: Path, description=""):
        self.name, self.label, self.path, self.description = name, label, path, description
        self.model = joblib.load(path)

    def predict(self, history, context=None):
        x = last_row_features(history).reshape(1, -1)
        return float(np.clip(self.model.predict(x)[0], 0, RUL_CAP))


# TODO bước 5: class LSTMPredictor(BasePredictor) với min_history = độ dài sequence,
#   load state_dict từ models/lstm.pt, chuẩn hoá sensor giống lúc train, predict trên `history[-seq_len:]`.


def build_registry() -> dict[str, BasePredictor]:
    """Tạo dict {tên: predictor}. Model nào load lỗi thì bỏ qua, dashboard vẫn chạy."""
    reg: dict[str, BasePredictor] = {}
    candidates = [
        MockPredictor,
        LinearRollingPredictor,
        lambda: JoblibPredictor("tree", "Tree model (bước 4)", MODELS_DIR / "tree.joblib",
                                "Random Forest / Gradient Boosting từ bước 4"),
    ]
    for make in candidates:
        try:
            p = make()
            reg[p.name] = p
        except FileNotFoundError:
            pass   # model chưa train (vd. tree.joblib chưa có) → không hiện trên dashboard
        except Exception as e:   # lỗi khác: in ra nhưng không làm sập server
            print(f"[predictors] skip {getattr(make, '__name__', make)}: {e}")
    return reg
