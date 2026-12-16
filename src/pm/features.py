"""Rolling-window features and evaluation metrics (step 3)."""
import numpy as np
import pandas as pd


def rolling_slope(x, t, window):
    """Least-squares slope of x over t in a trailing window (same as np.polyfit(t, x, 1)[0]).

    Vectorised with rolling sums: slope = (n*Σtx - Σt*Σx) / (n*Σt² - (Σt)²).
    Windows with fewer than 2 points get slope 0.
    """
    # r(s): tổng trượt của s trên `window` điểm gần nhất (min_periods=1: đầu chuỗi cộng số điểm đang có)
    r = lambda s: s.rolling(window, min_periods=1).sum()
    n = x.rolling(window, min_periods=1).count()   # số điểm thực có trong mỗi cửa sổ (< window ở đầu chuỗi)
    st, sx, stx, stt = r(t), r(x), r(t * x), r(t * t)   # Σt, Σx, Σtx, Σt²
    denom = n * stt - st ** 2   # mẫu số; = 0 khi cửa sổ chỉ có 1 điểm (không xác định được độ dốc)
    # where(denom != 0): chỗ mẫu số = 0 thành NaN để tránh chia cho 0, rồi fillna(0.0) đặt slope = 0
    slope = (n * stx - st * sx) / denom.where(denom != 0)
    return slope.fillna(0.0)


def add_rolling_features(df, sensors, windows=(10, 30)):
    """For each sensor and window N, add mean / std / slope over the last N cycles.

    Computed separately inside each engine, so a window never mixes two engines.
    Only past cycles are used, so the features are available at prediction time.
    Returns (DataFrame with new columns, list of feature names).
    """
    df = df.sort_values(["unit", "cycle"]).copy()   # rolling cần dữ liệu đúng thứ tự thời gian
    new_cols = {}   # gom các cột mới vào dict rồi ghép 1 lần (nhanh hơn thêm từng cột vào df)
    g = df.groupby("unit")   # tính riêng trong từng động cơ: cửa sổ không "tràn" sang động cơ khác
    for w in windows:
        for s in sensors:
            # transform(): áp hàm cho từng động cơ, kết quả trả về đúng vị trí các dòng ban đầu
            new_cols[f"{s}_mean{w}"] = g[s].transform(lambda x: x.rolling(w, min_periods=1).mean())
            # std cần ít nhất 2 điểm; dòng đầu mỗi động cơ là NaN → đặt 0 (chưa thấy dao động)
            new_cols[f"{s}_std{w}"] = g[s].transform(lambda x: x.rolling(w, min_periods=2).std()).fillna(0.0)
            # x là cảm biến của 1 động cơ; df.loc[x.index, "cycle"] lấy đúng các chu kỳ tương ứng làm trục t
            new_cols[f"{s}_slope{w}"] = g[s].transform(
                lambda x: rolling_slope(x, df.loc[x.index, "cycle"].astype(float), w))
    feats = pd.DataFrame(new_cols, index=df.index)
    # axis=1: ghép theo chiều ngang (thêm cột); trả về cả danh sách tên feature để dùng làm X
    return pd.concat([df, feats], axis=1), list(feats.columns)


# ------------------------------------------------------------------ metrics
def rmse(y_true, y_pred):
    # căn của trung bình bình phương sai số: phạt nặng lỗi lớn
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true, y_pred):
    # trung bình trị tuyệt đối sai số: "trung bình lệch bao nhiêu chu kỳ"
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def nasa_score(y_true, y_pred, reduce="sum"):
    """Asymmetric PHM08 score. d = pred - true.

    d < 0 (early, predicted failure too soon): exp(-d/13) - 1
    d > 0 (late, failure comes before we act): exp(d/10) - 1  -> penalised more
    reduce="sum" is the official definition (test set, one row per engine);
    reduce="mean" makes sets of different size comparable (validation, many rows).
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)   # > 0: đoán muộn
    # Chia 13 cho đoán sớm, chia 10 cho đoán muộn → cùng độ lệch, đoán muộn bị phạt nặng hơn
    s = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(s.sum() if reduce == "sum" else s.mean())


def evaluate(y_true, y_pred, reduce="mean"):
    # Gom 3 metric vào 1 dict để dễ đưa vào bảng kết quả
    return {"RMSE": rmse(y_true, y_pred), "MAE": mae(y_true, y_pred),
            "NASA": nasa_score(y_true, y_pred, reduce=reduce)}
