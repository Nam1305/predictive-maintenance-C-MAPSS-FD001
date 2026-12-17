"""Predictor plug-ins: mỗi model dự đoán RUL là 1 class có cùng giao diện `predict(history)`.

Muốn cắm model mới thì:
  1. Viết class kế thừa BasePredictor, cài đặt `predict(history, context) -> float`
     (và nên có `predict_all(history)` để dự đoán cả lịch sử bằng 1 lần gọi batch).
  2. Đăng ký vào build_registry() ở cuối file.
Simulator và API không cần sửa gì: chúng chỉ gọi predict() qua tên model.

Đang có: Mock (demo UI), Linear (bước 3), Gradient Boosting (bước 4), LSTM ensemble (bước 5).
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from pm.data import ROOT, SENSORS, RUL_CAP, add_rul, load_data, load_split
from pm.features import add_rolling_features  # dùng khi train Linear

from . import dashboard_models as dm

MODELS_DIR = ROOT / "models"   # model đã train lưu ở đây (thư mục này không đưa vào git)
RESULTS_DIR = ROOT / "reports" / "results"


def _load_metrics() -> dict:
    """Điểm của từng model trong notebook: validation (20 engine) và test (100 engine chính thức).
    Hiện trên dashboard làm 'điểm chuẩn' để so với sai số model đang mắc trên từng engine."""
    out: dict = {}
    try:
        val = pd.read_csv(RESULTS_DIR / "05_val_metrics.csv", index_col=0)
        test = pd.read_csv(RESULTS_DIR / "05_test_metrics.csv", index_col=0)
    except FileNotFoundError:
        return out
    for name, r in val.iterrows():
        out[name] = {"val_rmse": float(r["RMSE"]), "val_mae": float(r["MAE"])}
    for name, r in test.iterrows():
        out.setdefault(name, {})["test_rmse"] = float(r["Test RMSE"])
    return out


MODEL_METRICS = _load_metrics()
WINDOWS = (10, 30)             # giống bước 3: cửa sổ trượt 10 và 30 cycle


class BasePredictor:
    """Giao diện chung. history = DataFrame các cycle đã chạy của 1 engine (cột cycle + sensor),
    sắp theo cycle tăng dần, dòng cuối là cycle hiện tại. Trả về RUL dự đoán (số cycle còn lại)."""

    name = "base"
    label = "Base"
    description = ""
    short = "Base"     # tên ngắn cho chú thích biểu đồ / bảng so sánh
    min_history = 1   # số cycle tối thiểu cần có trước khi model dự đoán được
    compare = True    # có đưa vào bảng "so sánh model" trong chi tiết engine không
    metrics_key = None  # tên dòng trong reports/results/05_*_metrics.csv để lấy điểm validation/test

    def predict(self, history: pd.DataFrame, context: dict | None = None) -> float:
        raise NotImplementedError

    def predict_all(self, history: pd.DataFrame, context: dict | None = None) -> np.ndarray:
        """RUL dự đoán cho MỌI dòng của history (dòng i chỉ dùng dữ liệu tới dòng i).
        Mặc định gọi predict() từng dòng; model thật override để chạy 1 lần batch cho nhanh."""
        return np.array([self.predict(history.iloc[: i + 1], context) for i in range(len(history))])

    def info(self) -> dict:
        # Thông tin hiển thị trên dashboard (dropdown chọn model, bảng so sánh)
        return {"name": self.name, "label": self.label, "short": self.short,
                "description": self.description, "min_history": self.min_history,
                "compare": self.compare, "metrics": MODEL_METRICS.get(self.metrics_key, {})}


class MockPredictor(BasePredictor):
    """Model GIẢ để xem mô phỏng: lấy RUL thật (biết được vì đang replay dữ liệu train) + nhiễu.
    Chỉ dùng để demo giao diện, KHÔNG phải model thật: nó "nhìn trộm" đáp án."""

    name = "mock"
    label = "Mock (RUL thật + nhiễu)"
    short = "Mock"
    compare = False   # model "nhìn trộm" đáp án → so với model thật là không công bằng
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


def _features_at(t_all: np.ndarray, cols: dict, end: int, sensors=SENSORS, windows=WINDOWS) -> list:
    """Feature rolling của dòng thứ end-1, chỉ dùng các dòng [0, end). t_all, cols[s]: mảng numpy 1 chiều."""
    out = []
    for w in windows:
        lo = max(0, end - w)
        t = t_all[lo:end]                   # tối đa w cycle gần nhất (đầu đời engine thì ít hơn)
        n = len(t)
        for s in sensors:
            x = cols[s][lo:end]
            mean = x.mean()
            std = x.std(ddof=1) if n >= 2 else 0.0   # pandas rolling std dùng ddof=1; <2 điểm → 0
            if n >= 2:
                # Công thức slope bình phương tối thiểu, giống rolling_slope()
                denom = n * (t * t).sum() - t.sum() ** 2
                slope = (n * (t * x).sum() - t.sum() * x.sum()) / denom if denom != 0 else 0.0
            else:
                slope = 0.0
            out += [mean, std, slope]
    return out


def _columns(history: pd.DataFrame, sensors=SENSORS):
    # Mỗi cột thành 1 mảng numpy liền bộ nhớ: cắt lát nhanh, và cùng phép tính → cùng kết quả đến từng bit
    return history["cycle"].to_numpy(dtype=float), {s: history[s].to_numpy(dtype=float) for s in sensors}


def last_row_features(history: pd.DataFrame, sensors=SENSORS, windows=WINDOWS) -> np.ndarray:
    """Tính feature rolling window CHỈ cho dòng cuối của history, bằng numpy.

    Giống add_rolling_features() (bước 3) tại dòng cuối (lệch < 1e-9, do pandas cộng dồn theo kiểu khác),
    nhưng nhanh hơn nhiều: mỗi tick mô phỏng chỉ cần feature của cycle hiện tại.
    Thứ tự feature cũng giống: for w in windows: for s in sensors: mean, std, slope.
    """
    t_all, cols = _columns(history, sensors)
    return np.asarray(_features_at(t_all, cols, len(t_all), sensors, windows), dtype=float)


def all_rows_features(history: pd.DataFrame) -> np.ndarray:
    """Feature cho MỌI dòng của history (dòng i chỉ nhìn tới cycle i), cùng phép tính với last_row_features.

    Vì sao không gọi add_rolling_features() của bước 3 cho nhanh? Pandas và numpy lệch nhau ~1e-10.
    Với Linear thì không sao, nhưng Gradient Boosting so feature với ngưỡng chia của cây, và nhiều sensor
    C-MAPSS có giá trị rời rạc (2 chữ số thập phân) nên feature hay trùng đúng ngưỡng: 1e-10 cũng đủ đổi nhánh
    (~10% dòng lệch tới 1 cycle). Dùng chung 1 hàm thì biểu đồ lịch sử và số dự đoán live luôn khớp nhau.
    Đã kiểm tra: val RMSE của GB theo đường này 11.463, theo pandas 11.462 → chất lượng như nhau.
    """
    t_all, cols = _columns(history)
    return np.asarray([_features_at(t_all, cols, i + 1) for i in range(len(t_all))], dtype=float)


class LinearRollingPredictor(BasePredictor):
    """Model thật từ bước 3: Linear Regression trên feature rolling window (val RMSE ≈ 14.8).
    Train trên train_units lúc khởi động (vài giây) rồi lưu ra models/ để lần sau load luôn."""

    name = "linear_rolling"
    label = "Linear Regression (rolling window)"
    short = "Linear"
    metrics_key = "Linear Regression: rolling window"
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

    def predict_all(self, history, context=None):
        return np.clip(self.model.predict(all_rows_features(history)), 0, RUL_CAP)


class GradientBoostingPredictor(LinearRollingPredictor):
    """Bước 4: HistGradientBoosting đã tune, cùng 84 feature rolling như Linear (val RMSE ≈ 11.5).
    Kế thừa Linear vì predict/predict_all y hệt, chỉ khác model bên trong."""

    name = "gradient_boosting"
    label = "Gradient Boosting (bước 4)"
    short = "Gradient Boosting"
    metrics_key = "Gradient Boosting: tuned"
    description = "HistGradientBoosting tuned bằng random search + GroupKFold, 84 feature rolling, train trên 80 engine."

    def __init__(self):
        self.model = dm.load_or_train_gb()


class LSTMPredictor(BasePredictor):
    """Bước 5: trung bình 3 LSTM (seed 42, 0, 1), mỗi model đọc 30 cycle sensor gần nhất (val RMSE ≈ 11.9).
    Không cần feature tự thiết kế: model tự học từ chuỗi sensor đã standardize."""

    name = "lstm"
    label = "LSTM ensemble (bước 5)"
    short = "LSTM"
    metrics_key = "LSTM ensemble (3 seed)"
    description = "3 LSTM (32 hidden) đọc sequence 30 cycle × 14 sensor, lấy trung bình. Train trên 70 engine + early stopping 10 engine."

    def __init__(self):
        if dm.torch is None:
            raise FileNotFoundError("torch chưa được cài")   # bỏ qua model này, dashboard vẫn chạy
        ck = dm.load_or_train_lstm()
        self.mean, self.scale = np.asarray(ck["scaler_mean"]), np.asarray(ck["scaler_scale"])
        self.window = ck["config"]["window"]
        self.models = []
        for sd in ck["state_dicts"].values():
            m = dm.LSTMRegressor()
            m.load_state_dict(sd)
            m.eval()
            self.models.append(m)

    def _run(self, X: np.ndarray) -> np.ndarray:
        return np.mean([dm.predict_lstm(m, X) for m in self.models], axis=0)   # ensemble = trung bình

    def predict(self, history, context=None):
        # Chỉ cần window cycle cuối (đủ để pad như lúc train) → nhanh, không phụ thuộc độ dài lịch sử
        a = (history[SENSORS].to_numpy(dtype=float)[-self.window:] - self.mean) / self.scale
        return float(self._run(dm.sequences(a, self.window)[-1:])[0])

    def predict_all(self, history, context=None):
        a = (history[SENSORS].to_numpy(dtype=float) - self.mean) / self.scale
        return self._run(dm.sequences(a, self.window))


class JoblibPredictor(BasePredictor):
    """Khung chung cho model sklearn bất kỳ đã lưu bằng joblib, dùng CÙNG 84 feature rolling như bước 3–4.
    Lưu ý: model phải train KHÔNG có validation unit, nếu không dự đoán trên dashboard bị leakage.
    """

    def __init__(self, name, label, path: Path, description=""):
        self.name, self.label, self.path, self.description = name, label, path, description
        self.model = joblib.load(path)

    def predict(self, history, context=None):
        x = last_row_features(history).reshape(1, -1)
        return float(np.clip(self.model.predict(x)[0], 0, RUL_CAP))

    def predict_all(self, history, context=None):
        return np.clip(self.model.predict(all_rows_features(history)), 0, RUL_CAP)


def build_registry() -> dict[str, BasePredictor]:
    """Tạo dict {tên: predictor}. Model nào load lỗi thì bỏ qua, dashboard vẫn chạy."""
    reg: dict[str, BasePredictor] = {}
    candidates = [
        MockPredictor,
        LinearRollingPredictor,
        GradientBoostingPredictor,
        LSTMPredictor,
        # Thêm model sklearn khác dùng cùng 84 feature, vd. Random Forest:
        # lambda: JoblibPredictor("random_forest", "Random Forest", MODELS_DIR / "rf.joblib"),
    ]
    for make in candidates:
        try:
            p = make()
            reg[p.name] = p
        except FileNotFoundError:
            pass   # thiếu file model (hoặc thiếu torch) → không hiện trên dashboard
        except Exception as e:   # lỗi khác: in ra nhưng không làm sập server
            print(f"[predictors] skip {getattr(make, '__name__', make)}: {e}")
    return reg
