"""Loading C-MAPSS data, RUL labels and the fixed train/validation split (from step 2)."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Đường dẫn tính từ vị trí của chính file này (src/pm/data.py), nên import từ đâu cũng đúng
# parents[0] = src/pm, parents[1] = src, parents[2] = thư mục gốc project
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"              # dữ liệu gốc C-MAPSS
PROCESSED_DIR = ROOT / "data" / "processed"   # dữ liệu đã xử lý (split_units.json)

# 26 tên cột: file gốc không có dòng tiêu đề
COLS = ["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
# 14 sensors kept in step 1 (EDA)
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
RUL_CAP = 125        # trần của nhãn RUL (bước 2)
RANDOM_STATE = 42    # hạt giống ngẫu nhiên cố định để kết quả lặp lại được


def load_data(name):
    """Read one C-MAPSS file (e.g. "train_FD001") into a DataFrame with column names."""
    # sep=r"\s+": cột cách nhau bởi 1 hoặc nhiều dấu cách; header=None: không có dòng tiêu đề
    return pd.read_csv(DATA_DIR / f"{name}.txt", sep=r"\s+", header=None, names=COLS)


def add_rul(df, cap=RUL_CAP):
    """Add RUL = max_cycle - cycle, and RUL_capped = min(RUL, cap)."""
    df = df.copy()   # làm trên bản sao, không sửa DataFrame của người gọi
    # transform("max"): chu kỳ cuối của mỗi động cơ, lặp lại cho mọi dòng của động cơ đó
    df["RUL"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    df["RUL_capped"] = df["RUL"].clip(upper=cap)   # giá trị > cap thì thay bằng cap
    return df


def split_units(df, val_size=0.2, random_state=RANDOM_STATE):
    """Return (train_units, val_units), split by engine with GroupShuffleSplit."""
    # Chia theo NHÓM (động cơ): mọi dòng của 1 động cơ nằm trọn ở train hoặc validation → không rò rỉ
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    tr, va = next(gss.split(df, groups=df["unit"]))   # chỉ số dòng của 2 tập
    # Đổi chỉ số dòng thành danh sách số hiệu động cơ (int thường để ghi được ra JSON)
    return (sorted(int(u) for u in df.iloc[tr]["unit"].unique()),
            sorted(int(u) for u in df.iloc[va]["unit"].unique()))


def load_split():
    """Return (train_units, val_units) saved in step 2."""
    # Đọc lại đúng cách chia đã lưu, để mọi bước dùng cùng 80/20 động cơ
    with open(PROCESSED_DIR / "split_units.json") as f:
        s = json.load(f)
    return s["train_units"], s["val_units"]


def last_cycle(df):
    """Keep only the last recorded cycle of each engine (one row per engine)."""
    # sort theo cycle → lấy dòng cuối mỗi động cơ → sort lại theo unit → đánh lại chỉ mục 0..n-1
    return df.sort_values("cycle").groupby("unit").tail(1).sort_values("unit").reset_index(drop=True)


def load_test():
    """Official test set: full test history + true RUL per engine (at its last cycle)."""
    test = load_data("test_FD001")
    # File RUL chỉ có 1 cột: dòng thứ i là RUL thật của động cơ i tại chu kỳ cuối được ghi
    rul = pd.read_csv(DATA_DIR / "RUL_FD001.txt", header=None, names=["RUL_true"])
    rul["unit"] = np.arange(1, len(rul) + 1)   # thêm cột unit = 1, 2, ..., 100 để ghép với test
    return test, rul
