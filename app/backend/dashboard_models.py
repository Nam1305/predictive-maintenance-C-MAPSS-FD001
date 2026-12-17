"""Train các model cho dashboard: Gradient Boosting (bước 4) và LSTM ensemble (bước 5).

Vì sao không dùng thẳng models/04_gb_tuned.joblib và models/05_lstm_ensemble.pt?
  Hai file đó được train lại trên CẢ 100 engine (train + validation) để chấm điểm tập test.
  Dashboard lại replay chính 20 validation unit → model đã "thấy" các engine này lúc train,
  dự đoán sẽ đẹp giả tạo (leakage). Nên ở đây train lại đúng cách làm của notebook phần validation:
    - GB: cùng hyperparameter đã tune ở bước 4, train trên 80 train unit.
    - LSTM: 3 seed (42, 0, 1), train trên 70 fit unit, early stopping trên 10 es unit (giống mục 5.5–5.6).
  Kết quả lưu ở models/dashboard_*.{joblib,pt}; lần sau server load luôn, không train lại.

Chạy trước 1 lần (khoảng 1–3 phút, phần lớn là LSTM):
    python -m app.backend.dashboard_models
Nếu không chạy, server tự train lúc khởi động lần đầu.
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))   # để import được package pm khi chạy file này trực tiếp

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from pm.data import RANDOM_STATE, RUL_CAP, SENSORS, add_rul, load_data, load_split  # noqa: E402
from pm.features import add_rolling_features, evaluate  # noqa: E402

MODELS_DIR = ROOT / "models"
GB_PATH = MODELS_DIR / "dashboard_gb.joblib"
LSTM_PATH = MODELS_DIR / "dashboard_lstm.pt"
WINDOWS = (10, 30)   # cửa sổ rolling của bước 3–4
SEQ_LEN = 30         # sequence length của LSTM bước 5
SEEDS = [RANDOM_STATE, 0, 1]


def _train_df():
    # Sort theo (unit, cycle) và đánh lại index: thứ tự dòng cố định giống notebook 05
    return add_rul(load_data("train_FD001")).sort_values(["unit", "cycle"]).reset_index(drop=True)


# ------------------------------------------------------------------ Gradient Boosting (bước 4)
def train_gb():
    """HistGradientBoosting với hyperparameter đã tune ở bước 4, train trên 80 train unit."""
    t0 = time.time()
    # Chỉ lấy hyperparameter từ model bước 4, KHÔNG lấy weight (weight đã thấy validation unit)
    params = joblib.load(MODELS_DIR / "04_gb_tuned.joblib").get_params()
    train_units, _ = load_split()
    df, feats = add_rolling_features(_train_df(), SENSORS, WINDOWS)
    tr = df[df["unit"].isin(train_units)]
    # .to_numpy(): train trên mảng thuần → lúc dự đoán truyền numpy không bị cảnh báo thiếu tên cột
    model = HistGradientBoostingRegressor(**params).fit(tr[feats].to_numpy(), tr["RUL_capped"].to_numpy())
    print(f"[dashboard_models] GB trained in {time.time() - t0:.1f}s")
    return model


def load_or_train_gb():
    if GB_PATH.exists():
        return joblib.load(GB_PATH)
    model = train_gb()
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, GB_PATH)
    return model


# ------------------------------------------------------------------ LSTM (bước 5)
# Bọc import torch trong try: máy không cài torch thì GB vẫn dùng được, chỉ thiếu model LSTM
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:   # pragma: no cover
    torch = None
    nn = type("nn", (), {"Module": object})   # class giả để định nghĩa LSTMRegressor không lỗi


class LSTMRegressor(nn.Module):
    """Giống hệt class ở notebook 05: 1 layer LSTM 32 hidden → Linear → 1 số RUL (đã chia 125)."""

    def __init__(self, n_features=len(SENSORS), hidden=32, num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)               # (batch, seq_len, hidden): hidden state ở mọi cycle
        return self.head(self.dropout(out[:, -1, :])).squeeze(-1)   # chỉ dùng hidden state cycle cuối


def sequences(a: np.ndarray, window=SEQ_LEN) -> np.ndarray:
    """a: (số cycle, 14) đã standardize của 1 engine → (số cycle, window, 14), mỗi cycle 1 sequence.

    Edge padding giống notebook: thêm (window − 1) bản sao cycle đầu lên trước, nên cycle 1 cũng dự đoán được.
    """
    a = np.vstack([np.repeat(a[:1], window - 1, axis=0), a]).astype(np.float32)
    return np.ascontiguousarray(sliding_window_view(a, window, axis=0).transpose(0, 2, 1))


def _make_xy(df, mean, scale):
    X, y = [], []
    for _, d in df.groupby("unit"):   # từng engine riêng: sequence không trộn 2 engine
        X.append(sequences((d[SENSORS].to_numpy() - mean) / scale))
        y.append(d["RUL_capped"].to_numpy())
    return np.concatenate(X), np.concatenate(y).astype(np.float32)


def predict_lstm(model, X, batch=4096):
    model.eval()                         # tắt dropout
    with torch.no_grad():
        out = [model(torch.from_numpy(X[i:i + batch])) for i in range(0, len(X), batch)]
    return np.clip(torch.cat(out).numpy() * RUL_CAP, 0, RUL_CAP)


def _train_one(X_fit, y_fit, X_es, y_es, seed, max_epochs=100, patience=10, lr=1e-3, batch=256):
    """Vòng train giống train_lstm() ở notebook 05 (có early stopping)."""
    torch.manual_seed(seed)
    model = LSTMRegressor()
    ds = TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit / RUL_CAP))
    loader = DataLoader(ds, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        es = float(np.sqrt(np.mean((predict_lstm(model, X_es) - y_es) ** 2)))
        if es < best:
            best, best_epoch, bad = es, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)   # quay về epoch tốt nhất trên early-stopping set
    print(f"[dashboard_models] LSTM seed {seed}: best epoch {best_epoch}, ES RMSE {best:.2f}")
    return model


def train_lstm():
    t0 = time.time()
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    train = _train_df()
    train_units, _ = load_split()
    # Cùng cách chọn 10 early-stopping unit như notebook 05 (RandomState(42))
    rng = np.random.RandomState(RANDOM_STATE)
    es_units = sorted(rng.choice(train_units, size=10, replace=False).tolist())
    fit_units = [u for u in train_units if u not in es_units]
    fit = train[train["unit"].isin(fit_units)]
    # Scaler chỉ học từ 70 fit unit (giống notebook): mean và độ lệch chuẩn ddof=0 như StandardScaler
    mean, scale = fit[SENSORS].mean().to_numpy(), fit[SENSORS].std(ddof=0).to_numpy()
    X_fit, y_fit = _make_xy(fit, mean, scale)
    X_es, y_es = _make_xy(train[train["unit"].isin(es_units)], mean, scale)
    states = {s: _train_one(X_fit, y_fit, X_es, y_es, s).state_dict() for s in SEEDS}
    print(f"[dashboard_models] LSTM ensemble trained in {time.time() - t0:.0f}s")
    return {"state_dicts": states, "scaler_mean": mean, "scaler_scale": scale,
            "config": {"window": SEQ_LEN, "hidden": 32, "num_layers": 1, "sensors": SENSORS,
                       "fit_units": fit_units, "es_units": es_units}}


def load_or_train_lstm():
    if LSTM_PATH.exists():
        return torch.load(LSTM_PATH, weights_only=False)
    ckpt = train_lstm()
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(ckpt, LSTM_PATH)
    return ckpt


# ------------------------------------------------------------------ kiểm tra
def check_against_notebook():
    """Đo lại val RMSE trên 20 validation unit, so với bảng reports/results/05_val_metrics.csv."""
    import pandas as pd

    train = _train_df()
    _, val_units = load_split()
    va = train[train["unit"].isin(val_units)]
    df, feats = add_rolling_features(train, SENSORS, WINDOWS)
    gb_pred = np.clip(load_or_train_gb().predict(df[df["unit"].isin(val_units)][feats].to_numpy()), 0, RUL_CAP)

    ck = load_or_train_lstm()
    X_va, y_va = _make_xy(va, ck["scaler_mean"], ck["scaler_scale"])
    preds = []
    for sd in ck["state_dicts"].values():
        m = LSTMRegressor()
        m.load_state_dict(sd)
        preds.append(predict_lstm(m, X_va))
    lstm_pred = np.mean(preds, axis=0)

    ref = pd.read_csv(ROOT / "reports" / "results" / "05_val_metrics.csv", index_col=0)
    for name, p, key in [("GB", gb_pred, "Gradient Boosting: tuned (train lại)"),
                         ("LSTM ensemble", lstm_pred, "LSTM ensemble (3 seed)")]:
        r = evaluate(y_va, p)
        print(f"{name:14s} dashboard: RMSE {r['RMSE']:.2f} MAE {r['MAE']:.2f} | "
              f"notebook: RMSE {ref.loc[key, 'RMSE']:.2f} MAE {ref.loc[key, 'MAE']:.2f}")


if __name__ == "__main__":
    load_or_train_gb()
    load_or_train_lstm()
    check_against_notebook()
