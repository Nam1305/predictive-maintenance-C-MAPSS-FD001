"""Build the printed interview material (black & white, A4, English).

Usage (from the project root):
    .venv\\Scripts\\python reports\\print\\build_report.py            # reuse cached experiments
    .venv\\Scripts\\python reports\\print\\build_report.py --rerun    # rerun the cached experiments (leakage, search, drop-column, LSTM)

Output: reports/print/interview_report.pdf
    page 1        table of contents: the 4 parts of the project (data → model: ML, DL → SHAP → cost policy), sections, pages
    pages 2..N-1  one notebook section per page, in notebook order; banner = part + notebook section
    last page     summary: all models on validation + test, final model and stop rule, lessons

To add a page: write a `page_...()` function that returns the inner HTML of one page and add it to PAGES (bottom).
"""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import base64
import io
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, RandomizedSearchCV,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pm.data import last_cycle, load_split, load_test  # noqa: E402
from pm.features import add_rolling_features, evaluate, nasa_score, rmse  # noqa: E402

DATA_DIR = ROOT / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent
LEAK_CACHE = OUT_DIR / "leakage_results.csv"
SEARCH_CACHE = OUT_DIR / "step4_search.csv"   # random search chạy ~2–3 phút → lưu lại, chỉ chạy lại khi --rerun
REPORT_HTML, REPORT_PDF = OUT_DIR / "interview_report.html", OUT_DIR / "interview_report.pdf"
DROP_CACHE = OUT_DIR / "step6_dropcol.csv"   # drop-column CV bước 6 (7 lần × 5 fold) → lưu lại, chỉ chạy lại khi --rerun
RES_DIR = ROOT / "reports" / "results"       # bảng kết quả notebook 05 (LSTM: train lại mất ~1 phút, phụ thuộc seed)
MODEL_DIR = ROOT / "models"

COLS = ["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
RUL_CAP = 125
RANDOM_STATE = 42
RIDGE_ALPHA = 100   # chọn trên validation ở notebook 03 (alpha lớn nhất trong 2% so với RMSE tốt nhất)
GB_HAND = dict(learning_rate=0.05, max_iter=200, early_stopping=False, random_state=RANDOM_STATE)  # cấu hình chọn tay (notebook 04, mục 4.4)
RUL_BINS = [-1, 25, 50, 75, 100, 124, RUL_CAP]
RUL_BIN_LABELS = ["0–25", "26–50", "51–75", "76–100", "101–124", "125"]

# ---------------------------------------------------------------- B&W chart style (in đen trắng)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "black", "ytick.color": "black", "axes.prop_cycle": matplotlib.cycler(color=["black"]),
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200, "legend.frameon": False,
})


def img(fig, width="100%"):
    """Matplotlib figure → thẻ <img> base64, để file HTML/PDF tự chứa mọi hình."""
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" style="width:{width}">'


def bullets(*items):
    # tối đa 3 bullet ngắn ở phần chính: người phỏng vấn nhìn hình, người nói giải thích
    return "<ul>" + "".join(f"<li>{t}</li>" for t in items) + "</ul>"


def head(title, setup=None):
    """Tiêu đề trang = KẾT LUẬN của trang (không phải tên bước), để người xem hiểu ngay khi lật tới."""
    return f'<h2 class="head">{title}</h2>' + (f'<p class="setup">{setup}</p>' if setup else "")


def table(header, rows, cls="grid num", bold_row=None):
    th = "".join(f"<th>{h}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{'<b>' + str(c) + '</b>' if i == bold_row else c}</td>" for c in r) + "</tr>"
        for i, r in enumerate(rows))
    return f'<table class="{cls}"><tr>{th}</tr>{body}</table>'


# ================================================================ DATA + EXPERIMENTS (giữ nguyên như notebook)
def load_data(name):
    return pd.read_csv(DATA_DIR / f"{name}.txt", sep=r"\s+", header=None, names=COLS)


train = load_data("train_FD001")
train["RUL"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
train["RUL_capped"] = train["RUL"].clip(upper=RUL_CAP)
life = train.groupby("unit")["cycle"].max()


def clip_rul(p):
    # cắt dự đoán về [0, 125] giống mọi model trong notebook 03–04
    return np.clip(p, 0, RUL_CAP)


def leakage_results(rerun=False):
    """Bước 2: cùng Random Forest, chỉ đổi cách chia (ngẫu nhiên theo dòng vs theo engine), 3 cửa sổ × 5 seed."""
    if LEAK_CACHE.exists() and not rerun:
        return pd.read_csv(LEAK_CACHE)
    print("Running leakage experiment (3 windows x 5 seeds x 2 splits)...")
    rows = []
    for w in [1, 10, 30]:
        X = train.groupby("unit")[SENSORS].transform(lambda x: x.rolling(w, min_periods=1).mean())
        y = train["RUL_capped"]
        for seed in range(5):
            splits = {
                "random_rows": train_test_split(np.arange(len(train)), test_size=0.2, random_state=seed),
                "by_engine": next(GroupShuffleSplit(1, test_size=0.2, random_state=seed)
                                  .split(train, groups=train["unit"])),
            }
            for name, (a, b) in splits.items():
                m = RandomForestRegressor(n_estimators=50, random_state=RANDOM_STATE, n_jobs=-1)
                m.fit(X.iloc[a], y.iloc[a])
                rows.append({"window": w, "split": name, "seed": seed,
                             "rmse": root_mean_squared_error(y.iloc[b], m.predict(X.iloc[b]))})
    df = pd.DataFrame(rows)
    df.to_csv(LEAK_CACHE, index=False)
    return df


leak = leakage_results(rerun="--rerun" in sys.argv)
leak_mean = leak.groupby(["window", "split"])["rmse"].mean().unstack()
leak_std = leak.groupby(["window", "split"])["rmse"].std().unstack()


@lru_cache(maxsize=None)
def step3_data():
    """84 rolling feature + split train/validation cố định của bước 2 (tính 1 lần, mọi trang dùng chung)."""
    df, feats = add_rolling_features(train, SENSORS, windows=(10, 30))
    tu, vu = load_split()
    return df, feats, df[df["unit"].isin(tu)], df[df["unit"].isin(vu)], tu, vu


def err_by_bin(y_true, pred):
    """Lỗi trung bình (dự đoán − thật) theo khoảng RUL thật: > 0 là đoán MUỘN (nguy hiểm)."""
    bins = pd.cut(y_true, RUL_BINS, labels=RUL_BIN_LABELS)
    return pd.Series(pred - y_true.values, index=y_true.index).groupby(bins, observed=True).agg(["mean", "count"])


@lru_cache(maxsize=None)
def step3_results():
    df, feats, tr, va, tu, vu = step3_data()
    y_tr, y_va = tr["RUL_capped"], va["RUL_capped"]
    res = {"Predict mean": evaluate(y_va, np.full(len(va), y_tr.mean()))}
    pipes = {}
    for key, name, model, cols in [("raw", "Linear · 14 raw sensors", LinearRegression(), SENSORS),
                                   ("roll", "Linear · 84 window features", LinearRegression(), feats),
                                   ("ridge", f"Ridge α={RIDGE_ALPHA} · 84 window features", Ridge(RIDGE_ALPHA), feats)]:
        pipe = make_pipeline(StandardScaler(), model).fit(tr[cols], y_tr)
        pipes[key] = pipe
        res[name] = evaluate(y_va, clip_rul(pipe.predict(va[cols])))
    by_bin = err_by_bin(y_va, clip_rul(pipes["ridge"].predict(va[feats])))
    return pd.DataFrame(res).T, by_bin, pipes


@lru_cache(maxsize=None)
def step3_scaling_and_ridge():
    """Notebook 03, mục 3.4 + 3.6: scale đúng/sai, quét alpha, hệ số qua 20 lần bootstrap."""
    df, feats, tr, va, tu, vu = step3_data()
    y_tr, y_va = tr["RUL_capped"], va["RUL_capped"]
    score = lambda p: rmse(y_va, clip_rul(p))  # noqa: E731
    exp = {"lr": (score(make_pipeline(StandardScaler(), LinearRegression()).fit(tr[feats], y_tr).predict(va[feats])),
                  score(LinearRegression().fit(tr[feats], y_tr).predict(va[feats]))),
           "ridge": (score(make_pipeline(StandardScaler(), Ridge(RIDGE_ALPHA)).fit(tr[feats], y_tr).predict(va[feats])),
                     score(Ridge(RIDGE_ALPHA).fit(tr[feats], y_tr).predict(va[feats])))}
    # scale validation bằng mean/std CỦA CHÍNH NÓ (điều Pipeline ngăn được), trên các engine sắp hỏng
    m = make_pipeline(StandardScaler(), LinearRegression()).fit(tr[feats], y_tr)
    late = va[va["RUL_capped"] <= 30]
    p_ok = clip_rul(m.predict(late[feats]))
    p_bad = clip_rul(m[-1].predict(StandardScaler().fit_transform(late[feats])))
    exp["own"] = (rmse(late["RUL_capped"], p_ok), rmse(late["RUL_capped"], p_bad),
                  late["RUL_capped"].mean(), p_ok.mean(), p_bad.mean())
    alphas = [0.1, 1, 10, 100, 1_000, 10_000]
    sweep = [score(make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(tr[feats], y_tr).predict(va[feats]))
             for a in alphas]
    coefs = ["s9_mean30", "s14_mean30", "s9_mean10", "s14_mean10"]
    rng = np.random.default_rng(42)
    runs = {"Linear Regression": [], f"Ridge (α={RIDGE_ALPHA})": []}
    for _ in range(20):
        units = rng.choice(tu, size=len(tu), replace=True)
        d = pd.concat([tr[tr["unit"] == u] for u in units])
        for name, model in [("Linear Regression", LinearRegression()), (f"Ridge (α={RIDGE_ALPHA})", Ridge(RIDGE_ALPHA))]:
            p = make_pipeline(StandardScaler(), model).fit(d[feats], d["RUL_capped"])
            runs[name].append(pd.Series(p[-1].coef_, index=feats)[coefs])
    return exp, alphas, sweep, coefs, {k: pd.DataFrame(v) for k, v in runs.items()}


@lru_cache(maxsize=None)
def step4_trees():
    """Decision Tree: cây 3 tầng, cây không giới hạn độ sâu, quét max_depth 1..20 (notebook 04, mục 4.1–4.2)."""
    df, feats, tr, va, tu, vu = step3_data()
    X_tr, y_tr, X_va, y_va = tr[feats], tr["RUL_capped"], va[feats], va["RUL_capped"]
    small = DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE).fit(X_tr, y_tr)
    deep = DecisionTreeRegressor(random_state=RANDOM_STATE).fit(X_tr, y_tr)   # không đặt max_depth → chia tới khi leaf "thuần"
    curve = {}
    for d in range(1, 21):
        m = DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE).fit(X_tr, y_tr)
        curve[d] = (rmse(y_tr, m.predict(X_tr)), rmse(y_va, m.predict(X_va)))
    curve = pd.DataFrame(curve, index=["train", "val"]).T   # index = max_depth
    best = int(curve["val"].idxmin())
    best_tree = DecisionTreeRegressor(max_depth=best, random_state=RANDOM_STATE).fit(X_tr, y_tr)
    return small, deep, curve, best, best_tree


@lru_cache(maxsize=None)
def step4_ensembles():
    """Random Forest (val RMSE theo số cây) và Gradient Boosting (val RMSE theo số cây, 3 learning rate)."""
    df, feats, tr, va, tu, vu = step3_data()
    X_tr, y_tr, X_va, y_va = tr[feats], tr["RUL_capped"], va[feats], va["RUL_capped"]
    rf = RandomForestRegressor(n_estimators=200, max_features=0.33, n_jobs=-1,
                               random_state=RANDOM_STATE).fit(X_tr, y_tr)
    # dự đoán của từng cây; trung bình cộng dồn k cây đầu → val RMSE khi forest có k cây
    tree_preds = np.array([t.predict(X_va.values) for t in rf.estimators_])
    rf_k = [rmse(y_va, p) for p in np.cumsum(tree_preds, axis=0) / np.arange(1, len(tree_preds) + 1)[:, None]]
    single = float(np.mean([rmse(y_va, p) for p in tree_preds]))   # val RMSE trung bình của MỘT cây
    staged = {}
    for lr in [0.3, 0.05, 0.01]:
        gb = HistGradientBoostingRegressor(learning_rate=lr, max_iter=600, early_stopping=False,
                                           random_state=RANDOM_STATE).fit(X_tr, y_tr)
        # staged_predict: dự đoán sau 1, 2, ..., 600 cây mà không phải train lại
        staged[lr] = [rmse(y_va, clip_rul(p)) for p in gb.staged_predict(X_va)]
    gb_hand = HistGradientBoostingRegressor(**GB_HAND).fit(X_tr, y_tr)
    return rf, rf_k, single, staged, gb_hand


@lru_cache(maxsize=None)
def step4_cv():
    """Cùng một Gradient Boosting, 5-fold CV chia theo dòng (KFold) và theo engine (GroupKFold)."""
    df, feats, tr, va, tu, vu = step3_data()
    out = {}
    for name, cv in [("KFold", KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)),
                     ("GroupKFold", GroupKFold(n_splits=5))]:
        # sklearn trả RMSE dạng số âm ("càng lớn càng tốt") → đổi dấu
        out[name] = -cross_val_score(HistGradientBoostingRegressor(**GB_HAND), tr[feats], tr["RUL_capped"], cv=cv,
                                     groups=tr["unit"] if name == "GroupKFold" else None,
                                     scoring="neg_root_mean_squared_error", n_jobs=-1)
    return out


@lru_cache(maxsize=None)
def step4_search():
    """RandomizedSearchCV + GroupKFold, 30 tổ hợp (giống notebook 04, mục 4.6). Đọc cache nếu có."""
    if SEARCH_CACHE.exists() and "--rerun" not in sys.argv:
        cvr = pd.read_csv(SEARCH_CACHE)
    else:
        print("Running step-4 random search (30 combos x 5 folds, ~2-3 min)...")
        df, feats, tr, va, tu, vu = step3_data()
        space = {"learning_rate": loguniform(0.01, 0.3), "max_iter": randint(100, 800),
                 "max_depth": [3, 4, 5, 6, 8, None], "min_samples_leaf": randint(10, 300)}
        search = RandomizedSearchCV(HistGradientBoostingRegressor(early_stopping=False, random_state=RANDOM_STATE),
                                    space, n_iter=30, cv=GroupKFold(n_splits=5),
                                    scoring="neg_root_mean_squared_error", n_jobs=-1,
                                    random_state=RANDOM_STATE, return_train_score=True)
        search.fit(tr[feats], tr["RUL_capped"], groups=tr["unit"])
        r = search.cv_results_
        cvr = pd.DataFrame({
            "learning_rate": np.asarray(r["param_learning_rate"], dtype=float),
            "max_iter": np.asarray(r["param_max_iter"], dtype=int),
            # max_depth=None (không giới hạn) lưu thành ô trống trong CSV
            "max_depth": [np.nan if v is None else v for v in r["param_max_depth"]],
            "min_samples_leaf": np.asarray(r["param_min_samples_leaf"], dtype=int),
            "cv_rmse": -r["mean_test_score"], "cv_std": r["std_test_score"],
            "train_rmse": -r["mean_train_score"],
        }).sort_values("cv_rmse").reset_index(drop=True)
        cvr.to_csv(SEARCH_CACHE, index=False)
    b = cvr.iloc[0]
    best = {"learning_rate": float(b["learning_rate"]), "max_iter": int(b["max_iter"]),
            "max_depth": None if pd.isna(b["max_depth"]) else int(b["max_depth"]),
            "min_samples_leaf": int(b["min_samples_leaf"])}
    return cvr, best


@lru_cache(maxsize=None)
def step4_final():
    """Model tuned: lỗi theo khoảng RUL trên validation, rồi train lại trên 100 engine và chấm tập test MỘT lần."""
    df, feats, tr, va, tu, vu = step3_data()
    res3, by_bin3, pipes = step3_results()
    _, best = step4_search()
    X_tr, y_tr, X_va, y_va = tr[feats], tr["RUL_capped"], va[feats], va["RUL_capped"]
    tuned = HistGradientBoostingRegressor(early_stopping=False, random_state=RANDOM_STATE, **best).fit(X_tr, y_tr)
    by_bin = pd.DataFrame({"Ridge": by_bin3["mean"],
                           "GB": err_by_bin(y_va, clip_rul(tuned.predict(X_va)))["mean"]})
    # Tập test: train lại trên đủ 100 engine (hyperparameter đã cố định), feature trên toàn bộ lịch sử test,
    # rồi giữ cycle cuối của mỗi engine và so với RUL thật (không cap)
    final = HistGradientBoostingRegressor(early_stopping=False, random_state=RANDOM_STATE, **best).fit(df[feats], df["RUL_capped"])
    ridge_all = make_pipeline(StandardScaler(), Ridge(RIDGE_ALPHA)).fit(df[feats], df["RUL_capped"])
    tst, rul = load_test()
    tst, _ = add_rolling_features(tst, SENSORS, windows=(10, 30))
    te = last_cycle(tst).merge(rul, on="unit")
    preds = {"Predict mean": np.full(len(te), df["RUL_capped"].mean()),
             f"Linear model (Ridge α={RIDGE_ALPHA})": clip_rul(ridge_all.predict(te[feats])),
             "Gradient Boosting (tuned)": clip_rul(final.predict(te[feats]))}
    test_tbl = pd.DataFrame({n: {"RMSE": rmse(te["RUL_true"], p),
                                 "MAE": float(np.mean(np.abs(p - te["RUL_true"]))),
                                 "NASA": nasa_score(te["RUL_true"], p, reduce="sum")}
                             for n, p in preds.items()}).T
    return tuned, by_bin, test_tbl, te, preds["Gradient Boosting (tuned)"], final


@lru_cache(maxsize=None)
def step4_val_table():
    """Bảng validation của bước 3 + bước 4 (RMSE, MAE, NASA / dòng) trên 20 engine validation."""
    df, feats, tr, va, tu, vu = step3_data()
    res3, *_ = step3_results()
    small, deep, curve, best_d, best_tree = step4_trees()
    rf, rf_k, single, staged, gb_hand = step4_ensembles()
    tuned, *_ = step4_final()
    rows = {"Decision Tree · no depth limit": deep, f"Decision Tree · max_depth={best_d}": best_tree,
            "Random Forest · 200 trees": rf, "Gradient Boosting · hand (lr 0.05, 200 trees)": gb_hand,
            "Gradient Boosting · tuned by CV (final)": tuned}
    res4 = pd.DataFrame({n: evaluate(va["RUL_capped"], clip_rul(m.predict(va[feats]))) for n, m in rows.items()}).T
    return pd.concat([res3, res4])


@lru_cache(maxsize=None)
def facts():
    """Mọi con số dùng trong report VÀ speaker notes, tính ở MỘT chỗ → hai file không bao giờ lệch nhau."""
    df, feats, tr, va, tu, vu = step3_data()
    res3, by_bin3, pipes = step3_results()
    small, deep, curve, best_d, best_tree = step4_trees()
    rf, rf_k, single, staged, gb_hand = step4_ensembles()
    cv = step4_cv()
    cvr, best = step4_search()
    tuned, by_bin4, test_tbl, te, p_test, _ = step4_final()
    val = step4_val_table()
    y_tr, y_va = tr["RUL_capped"], va["RUL_capped"]

    # nhiễu của 1 lần đo s11 so với mức mòn mỗi chu kỳ (notebook 03, mục 3.3)
    u1 = train.loc[train["unit"] == 1, "s11"].to_numpy()
    noise = np.std(np.diff(u1)) / np.sqrt(2)
    drift = (train[train["RUL"] <= 5].groupby("unit")["s11"].mean().mean()
             - train[train["RUL"] >= 150].groupby("unit")["s11"].mean().mean())

    d = p_test - te["RUL_true"].values   # > 0: đoán muộn
    worst = int(np.argmax(d))
    t_mean, t_ridge, t_gb = test_tbl.iloc[0], test_tbl.iloc[1], test_tbl.iloc[2]
    gk = cv["GroupKFold"]
    return SimpleNamespace(
        n_rows=len(train), life_lo=int(life.min()), life_hi=int(life.max()), life_mean=life.mean(),
        capped_share=(train["RUL"] > RUL_CAP).mean(),
        leak1=leak_mean.loc[1, "by_engine"] / leak_mean.loc[1, "random_rows"],
        leak30=leak_mean.loc[30, "by_engine"] / leak_mean.loc[30, "random_rows"],
        r30=leak_mean.loc[30, "random_rows"], g30=leak_mean.loc[30, "by_engine"],
        noise=noise, wear_cycles=noise / (drift / 145),
        early20=nasa_score([0], [-20]), late20=nasa_score([0], [20]),
        v_mean=res3.loc["Predict mean", "RMSE"], v_raw=res3.loc["Linear · 14 raw sensors", "RMSE"],
        v_roll=res3.loc["Linear · 84 window features", "RMSE"],
        v_ridge=res3.loc[f"Ridge α={RIDGE_ALPHA} · 84 window features", "RMSE"],
        lin_tr=rmse(y_tr, clip_rul(pipes["roll"].predict(tr[feats]))),
        lin_late=by_bin3.loc[["26–50", "51–75"], "mean"].mean(),
        healthy_share=by_bin3.loc["125", "count"] / by_bin3["count"].sum(),
        small_va=rmse(y_va, small.predict(va[feats])), n_leaves_small=small.get_n_leaves(),
        deep_tr=rmse(y_tr, deep.predict(tr[feats])), deep_va=rmse(y_va, deep.predict(va[feats])),
        deep_leaves=deep.get_n_leaves(), rows_per_leaf=len(tr) / deep.get_n_leaves(),
        best_d=best_d, best_d_va=curve.loc[best_d, "val"],
        rf_single=single, rf200=rf_k[-1], gb05=min(staged[0.05]), gb03=min(staged[0.3]),
        gb03_at=int(np.argmin(staged[0.3])) + 1, gb03_end=staged[0.3][-1],
        kf=cv["KFold"].mean(), gk=gk.mean(), gk_std=gk.std(), gk_lo=gk.min(), gk_hi=gk.max(),
        cv_best=cvr.iloc[0]["cv_rmse"], cv_worst=cvr["cv_rmse"].max(), gain=gk.mean() - cvr.iloc[0]["cv_rmse"],
        best=best, val_hand=val.loc["Gradient Boosting · hand (lr 0.05, 200 trees)", "RMSE"],
        val_gb=val.loc["Gradient Boosting · tuned by CV (final)", "RMSE"],
        val_rf=val.loc["Random Forest · 200 trees", "RMSE"],
        late_ridge=by_bin4.loc["26–50", "Ridge"], late_gb=by_bin4.loc["26–50", "GB"],
        mid_gb=by_bin4.loc[["51–75", "76–100"], "GB"].mean(),
        t_mean=t_mean, t_ridge=t_ridge, t_gb=t_gb,
        within10=int((np.abs(d) <= 10).sum()), late20_n=int((d > 20).sum()),
        worst_unit=int(te["unit"].iloc[worst]), worst_true=int(te["RUL_true"].iloc[worst]), worst_pred=p_test[worst],
        over_cap=int((te["RUL_true"] > RUL_CAP).sum()),
    )


# ================================================================ BƯỚC 5–7 (giống notebook 05–07)
@lru_cache(maxsize=None)
def step5():
    """Bước 5 (LSTM). Số liệu validation/test lấy từ bảng của notebook 05 (train lại 3 seed mất ~1 phút).
    Dự đoán test tính lại từ 3 model đã lưu (05_lstm_ensemble.pt) để vẽ hình và kiểm tra khớp với notebook."""
    import torch
    from torch import nn

    class LSTMRegressor(nn.Module):   # cùng kiến trúc notebook 05: LSTM → hidden state ở cycle cuối → Dropout → Linear
        def __init__(self, n_features, hidden, num_layers, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, num_layers=num_layers, batch_first=True)
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.dropout(out[:, -1, :])).squeeze(-1)

    val = pd.read_csv(RES_DIR / "05_val_metrics.csv", index_col=0)
    tst = pd.read_csv(RES_DIR / "05_test_metrics.csv", index_col=0)
    ck = torch.load(MODEL_DIR / "05_lstm_ensemble.pt", weights_only=False)   # file của chính project (có mảng numpy)
    cfg = ck["config"]
    test, rul = load_test()
    test = test.sort_values(["unit", "cycle"])
    # standardize bằng mean/std đã lưu (fit trên 100 engine train), lấy 30 cycle cuối của mỗi engine test
    z = (test[cfg["sensors"]].to_numpy() - ck["scaler_mean"]) / ck["scaler_scale"]
    units = test["unit"].to_numpy()
    X = np.stack([z[units == u][-cfg["window"]:] for u in np.unique(units)]).astype(np.float32)
    preds = []
    for sd in ck["state_dicts"].values():
        m = LSTMRegressor(len(cfg["sensors"]), cfg["hidden"], cfg["num_layers"])
        m.load_state_dict(sd)
        m.eval()                      # tắt dropout
        with torch.no_grad():
            preds.append(clip_rul(m(torch.from_numpy(X)).numpy() * cfg["rul_cap"]))
    n_params = sum(p.numel() for p in m.parameters())
    p_lstm = np.mean(preds, axis=0)   # ensemble = trung bình 3 seed

    _, _, _, te, p_gb, _ = step4_final()
    assert (te["unit"].to_numpy() == np.unique(units)).all()   # cùng thứ tự engine 1..100
    y = te["RUL_true"].to_numpy()
    d_gb, d_lstm = p_gb - y, p_lstm - y   # > 0: đoán muộn
    seeds = list(ck["state_dicts"])
    v_seed = val.loc[[f"LSTM seed {s}" for s in seeds], "RMSE"]
    t_seed = tst.loc[[f"LSTM seed {s}" for s in seeds], "Test RMSE"]
    return SimpleNamespace(
        seeds=seeds, v_seed=v_seed.to_numpy(), t_seed=t_seed.to_numpy(),
        t_nasa_seed=tst.loc[[f"LSTM seed {s}" for s in seeds], "Test NASA (tổng)"].to_numpy(),
        v_ens=val.loc["LSTM ensemble (3 seed)", "RMSE"], t_ens=tst.loc["LSTM ensemble (3 seed)", "Test RMSE"],
        t_ens_nasa=tst.loc["LSTM ensemble (3 seed)", "Test NASA (tổng)"],
        t_ens_check=rmse(y, p_lstm), corr=np.corrcoef(d_gb, d_lstm)[0, 1], units=te["unit"].to_numpy(),
        d_gb=d_gb, d_lstm=d_lstm, late20_gb=int((d_gb > 20).sum()), late20_lstm=int((d_lstm > 20).sum()),
        window=cfg["window"], hidden=cfg["hidden"], epochs=cfg["epochs"], n_params=n_params, scaler=(ck["scaler_mean"], ck["scaler_scale"]),
        sensors=cfg["sensors"])


def group_permutation_importance(model, X, y, groups, n_repeats=5, seed=RANDOM_STATE):
    """Xáo CẢ NHÓM cột bằng cùng một hoán vị dòng → RMSE tăng thêm (giống notebook 06, mục 6.2)."""
    rng = np.random.default_rng(seed)
    base = rmse(y, model.predict(X))
    out = {}
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            idx = rng.permutation(len(X))
            Xp = X.copy()
            Xp[cols] = X[cols].values[idx]
            drops.append(rmse(y, model.predict(Xp)) - base)
        out[name] = np.mean(drops)
    return pd.Series(out)


def drop_column_cv():
    """Bỏ hẳn feature của sensor, train lại, GroupKFold CV trên 80 engine train (notebook 06, mục 6.2). Có cache."""
    if DROP_CACHE.exists() and "--rerun" not in sys.argv:
        return pd.read_csv(DROP_CACHE, index_col=0)["cv_rmse"]
    print("Running step-6 drop-column CV (7 cases x 5 folds)...")
    df, feats, tr, va, tu, vu = step3_data()
    _, best = step4_search()
    out = {}
    for drop in [(), ("s9",), ("s14",), ("s9", "s14"), ("s4",), ("s11",), ("s4", "s11", "s12")]:
        F = [c for c in feats if c.split("_")[0] not in drop]
        s = -cross_val_score(HistGradientBoostingRegressor(early_stopping=False, random_state=RANDOM_STATE, **best),
                             tr[F], tr["RUL_capped"], groups=tr["unit"], cv=GroupKFold(n_splits=5),
                             scoring="neg_root_mean_squared_error", n_jobs=-1)
        out[" + ".join(drop) or "none"] = s.mean()
    res = pd.Series(out, name="cv_rmse")
    res.to_csv(DROP_CACHE)
    return res


@lru_cache(maxsize=None)
def step6():
    """Bước 6: SHAP + permutation theo sensor trên validation (model train trên 80 engine), engine test late nặng nhất."""
    import shap
    df, feats, tr, va, tu, vu = step3_data()
    tuned, _, _, te, p_test, final = step4_final()
    X_va, y_va = va[feats], va["RUL_capped"]
    ex = shap.TreeExplainer(tuned)
    sv = ex(X_va).values                         # (4070 dòng, 84 feature), đơn vị: cycle RUL
    base = float(np.ravel(ex.expected_value)[0])  # dự đoán trung bình
    groups = {s: [c for c in feats if c.split("_")[0] == s] for s in SENSORS}
    col = {s: [feats.index(c) for c in cs] for s, cs in groups.items()}
    by_sensor = lambda v: pd.DataFrame({s: v[:, i].sum(axis=1) for s, i in col.items()})  # noqa: E731 — SHAP cộng được
    sv_s = by_sensor(sv)
    gpi = group_permutation_importance(tuned, X_va, y_va, dict(groups, **{"s9+s14": groups["s9"] + groups["s14"]}))
    imp = pd.DataFrame({"shap": sv_s.abs().mean(), "perm": gpi.drop("s9+s14")}).sort_values("shap", ascending=False)
    eda = train[SENSORS].corrwith(train["RUL"]).abs()
    mean_abs = np.abs(sv).mean(axis=0)

    # local: engine validation thứ 2 tại cycle có RUL thật = 20 (giống notebook 06, mục 6.6)
    u = vu[1]
    pos = int(np.flatnonzero((va["unit"].to_numpy() == u) & (va["RUL"].to_numpy() == 20))[0])
    # engine test bị đoán muộn nặng nhất (model cuối, 100 engine) so với engine "điển hình" cùng RUL thật
    k = int(np.argmax(p_test - te["RUL_true"].to_numpy()))
    case = te.iloc[[k]]
    true_k = int(case["RUL_true"].iloc[0])
    exf = shap.TreeExplainer(final)
    near = df[(df["RUL"] - true_k).abs() <= 5]
    case_sv = by_sensor(exf(case[feats]).values).iloc[0]
    typical = by_sensor(exf(near[feats]).values).mean()
    pct = {s: (near[f"{s}_mean10"] < case[f"{s}_mean10"].iloc[0]).mean() * 100 for s in ["s9", "s11", "s15", "s2"]}
    return SimpleNamespace(
        sv=sv, base=base, add_err=np.abs(base + sv.sum(axis=1) - tuned.predict(X_va)).max(), sv_s=sv_s, imp=imp,
        gpi=gpi, spear=imp.corr(method="spearman").iloc[0, 1],
        spear_eda=eda.rank().corr(imp["shap"].rank(), method="spearman"),
        top10=np.sort(mean_abs)[::-1][:10].sum() / mean_abs.sum(), n_unused=int((mean_abs == 0).sum()),
        unit=u, cycle=int(va["cycle"].iloc[pos]), local=sv_s.iloc[pos],
        local_pred=float(clip_rul(base + sv[pos].sum())), dep_x=X_va["s4_mean10"].to_numpy(),
        dep_y=sv[:, feats.index("s4_mean10")], drop=drop_column_cv(),
        case_unit=int(case["unit"].iloc[0]), case_true=true_k, case_pred=float(p_test[k]), case_sum=case_sv.sum(),
        typical_sum=typical.sum(), case_sv=case_sv, typical=typical, pct=pct, n_near=len(near))


C_PM, C_FAIL = 1.0, 10.0        # giả định chi phí: bảo trì có kế hoạch = 1, hỏng đột ngột = 10 (chỉ tỷ lệ là quan trọng)
T_GRID = np.arange(100, 301)    # chu kỳ bảo trì cố định T cần quét
THETAS = np.arange(1, 61)       # threshold θ: dừng khi RUL dự đoán ≤ θ
H = 30                          # horizon cho góc nhìn classification: "hỏng trong 30 cycle tới?"


def policy_cost(stop_rul, life, c_fail=C_FAIL, c_pm=C_PM):
    """stop_rul = RUL thật lúc dừng (NaN hoặc < 1 = hỏng). Trả về chi phí / 1.000 cycle vận hành và các số đi kèm."""
    stop_rul = np.asarray(stop_rul, dtype=float)
    life = np.asarray(life, dtype=float).reshape(-1, *[1] * (stop_rul.ndim - 1))
    r = np.nan_to_num(stop_rul, nan=0.0)
    failed = r < 1
    cost = np.where(failed, c_fail, c_pm)
    cycles = np.where(failed, life, life - r)    # hỏng thì đã chạy hết tuổi thọ
    wasted = np.where(failed, 0.0, r)            # tuổi thọ bỏ phí = RUL thật còn lại lúc dừng
    return {"cost_rate": 1000 * cost.sum(0) / cycles.sum(0), "n_fail": failed.sum(0), "wasted": wasted.mean(0),
            "cost": cost, "cycles": cycles}


def predictive_stop_rul(d, thetas):
    """Mỗi engine × mỗi θ: RUL thật tại alarm ĐẦU TIÊN (pred ≤ θ); cả đời không alarm → NaN (hỏng)."""
    thetas = np.atleast_1d(thetas)
    out = []
    for _, g in d.sort_values(["unit", "cycle"]).groupby("unit"):
        alarm = g["pred"].to_numpy()[:, None] <= thetas[None, :]
        r = g["RUL"].to_numpy()[alarm.argmax(axis=0)]
        out.append(np.where(alarm.any(axis=0), r, np.nan))
    return np.array(out)


def scheduled_stop_rul(life, Ts):
    return np.asarray(life, dtype=float)[:, None] - np.atleast_1d(Ts)[None, :]


@lru_cache(maxsize=None)
def step7():
    """Bước 7: chọn T (lịch cố định) và θ (predictive) trên dự đoán OUT-OF-FOLD của 80 engine train,
    báo cáo trên 20 engine validation (giống notebook 07)."""
    df, feats, tr, va, tu, vu = step3_data()
    _, best = step4_search()
    tuned, *_ = step4_final()
    _, _, pipes = step3_results()
    tr, va = tr.copy(), va.copy()
    X_tr, y_tr, grp = tr[feats], tr["RUL_capped"], tr["unit"]
    gb = HistGradientBoostingRegressor(early_stopping=False, random_state=RANDOM_STATE, **best)
    # OOF: mỗi engine train được dự đoán bởi model chưa thấy nó → sai số giống khi gặp engine mới
    tr["pred"] = clip_rul(cross_val_predict(gb, X_tr, y_tr, groups=grp, cv=GroupKFold(n_splits=5), n_jobs=-1))
    va["pred"] = clip_rul(tuned.predict(va[feats]))
    life_tr, life_va = tr.groupby("unit")["cycle"].max().to_numpy(), va.groupby("unit")["cycle"].max().to_numpy()

    sched_tr = policy_cost(scheduled_stop_rul(life_tr, T_GRID), life_tr)
    T = int(T_GRID[np.argmin(sched_tr["cost_rate"])])
    stop_tr, stop_va = predictive_stop_rul(tr, THETAS), predictive_stop_rul(va, THETAS)
    pred_tr, pred_va = policy_cost(stop_tr, life_tr), policy_cost(stop_va, life_va)
    th = int(THETAS[np.argmin(pred_tr["cost_rate"])])
    ix = lambda t: int(t - THETAS[0])  # noqa: E731 — cột của θ trong THETAS

    pol = {"Run to failure": np.full(len(life_va), np.nan),
           f"Fixed schedule, every {T} cycles": scheduled_stop_rul(life_va, [T])[:, 0],
           f"Predictive: stop when predicted RUL ≤ {th}": stop_va[:, ix(th)],
           f"Predictive + safety margin (≤ {th + 5})": stop_va[:, ix(th + 5)],
           "Perfect model (stops at RUL 1), reference": np.ones(len(life_va))}
    res = {n: policy_cost(s, life_va) for n, s in pol.items()}
    names = list(pol)
    rs, rp = res[names[1]], res[names[2]]

    rng = np.random.default_rng(RANDOM_STATE)   # bootstrap θ*: rút lại 80 engine train, tìm lại θ*
    boot = []
    for _ in range(1000):
        i = rng.integers(0, len(life_tr), len(life_tr))
        boot.append(THETAS[np.argmin(pred_tr["cost"][i].sum(0) / pred_tr["cycles"][i].sum(0))])
    rng = np.random.default_rng(RANDOM_STATE)   # bootstrap có cặp: % tiết kiệm trên cùng bộ engine validation
    sv = []
    for _ in range(2000):
        i = rng.integers(0, len(life_va), len(life_va))
        sv.append(100 * (1 - (rp["cost"][i].sum() / rp["cycles"][i].sum()) / (rs["cost"][i].sum() / rs["cycles"][i].sum())))

    def choose(ratio):   # sensitivity: chọn lại T*, θ* trên train với C_fail = ratio, báo cáo trên validation
        c = ratio * C_PM
        t = int(T_GRID[np.argmin(policy_cost(scheduled_stop_rul(life_tr, T_GRID), life_tr, c)["cost_rate"])])
        h = int(THETAS[np.argmin(policy_cost(stop_tr, life_tr, c)["cost_rate"])])
        s = policy_cost(scheduled_stop_rul(life_va, [t]), life_va, c)["cost_rate"][0]
        p = policy_cost(stop_va[:, ix(h)], life_va, c)["cost_rate"]
        return ratio, t, h, 100 * (1 - p / s)
    sens = pd.DataFrame([choose(r) for r in np.arange(1.5, 50.5, 0.5)], columns=["ratio", "T", "theta", "saving"]).set_index("ratio")

    def prf(d):   # precision, recall, F1 theo DÒNG cho mọi θ: "hỏng trong H cycle?" vs "alarm?"
        yt = d["RUL"].to_numpy()[:, None] <= H
        ya = d["pred"].to_numpy()[:, None] <= THETAS[None, :]
        tp, fp, fn = (yt & ya).sum(0), (~yt & ya).sum(0), (yt & ~ya).sum(0)
        p, r = tp / np.maximum(tp + fp, 1), tp / (tp + fn)
        return p, r, 2 * p * r / np.maximum(p + r, 1e-12)
    p_tr, r_tr, f_tr = prf(tr)
    p_va, r_va, f_va = prf(va)
    th_f1 = int(THETAS[np.argmax(f_tr)])

    # Model tốt hơn đáng bao nhiêu tiền? Cùng policy, ba nguồn dự đoán, mỗi nguồn θ* riêng chọn trên OOF
    ridge = make_pipeline(StandardScaler(), Ridge(RIDGE_ALPHA))
    srcs = {"Ridge (Part 2.1)": (tr.assign(pred=clip_rul(cross_val_predict(ridge, X_tr, y_tr, groups=grp, cv=GroupKFold(n_splits=5)))),
                               va.assign(pred=clip_rul(pipes["ridge"].predict(va[feats])))),
            "Gradient Boosting (Part 2.1)": (tr, va),
            "Perfect model": (tr.assign(pred=tr["RUL_capped"]), va.assign(pred=va["RUL_capped"]))}
    value, curves = [], {}
    for n, (a, b) in srcs.items():
        c_tr = policy_cost(predictive_stop_rul(a, THETAS), life_tr)["cost_rate"]
        h = int(THETAS[np.argmin(c_tr)])
        c_va = policy_cost(predictive_stop_rul(b, [h])[:, 0], life_va)
        curves[n] = c_tr
        value.append([n, rmse(b["RUL_capped"], b["pred"]), h, c_va["cost_rate"], c_va["wasted"]])
    value = pd.DataFrame(value, columns=["model", "rmse", "theta", "cost", "wasted"]).set_index("model")
    value["share"] = 100 * (rs["cost_rate"] - value["cost"]) / (rs["cost_rate"] - value["cost"].iloc[-1])

    r_alarm = stop_va[:, ix(th)]
    return SimpleNamespace(
        tr=tr, va=va, life_tr=life_tr, life_va=life_va, T=T, th=th, ix=ix, sched_tr=sched_tr, pred_tr=pred_tr, pred_va=pred_va,
        names=names, res=res, rtf_tr=policy_cost(np.full(len(life_tr), np.nan), life_tr)["cost_rate"],
        rmse_in=rmse(y_tr, clip_rul(gb.fit(X_tr, y_tr).predict(X_tr))), rmse_oof=rmse(y_tr, tr["pred"]),
        saving=100 * (1 - rp["cost_rate"] / rs["cost_rate"]), ci=np.percentile(sv, [5, 95]),
        boot=np.array(boot), boot_ci=np.percentile(boot, [5, 95]), left5=pred_tr["cost_rate"][ix(th - 5)] / pred_tr["cost_rate"][ix(th)] - 1,
        right5=pred_tr["cost_rate"][ix(th + 5)] / pred_tr["cost_rate"][ix(th)] - 1, fail_left5=int(pred_tr["n_fail"][ix(th - 5)]),
        near_miss=np.nanmin(stop_tr[:, ix(th)]), near_miss5=np.nanmin(stop_tr[:, ix(th + 5)]),
        used=lambda n: 100 * res[n]["cycles"].sum() / life_va.sum(), sens=sens,
        p_va=p_va, r_va=r_va, f_va=f_va, f_tr=f_tr, th_f1=th_f1,
        cost_f1=policy_cost(stop_va[:, ix(th_f1)], life_va)["cost_rate"], alarm_lo=np.nanmin(r_alarm),
        alarm_med=np.nanmedian(r_alarm), alarm_hi=np.nanmax(r_alarm), value=value, curves=curves)


# ================================================================ FIGURES (mỗi hàm = một biểu đồ, dùng lại được)
def fig_lifetime():
    fig, ax = plt.subplots(figsize=(8, 2.1))
    ax.hist(life, bins=20, color="0.6", edgecolor="black", linewidth=0.6)
    ax.axvline(life.mean(), color="black", linestyle="--", linewidth=1.2)
    ax.text(life.mean() + 4, ax.get_ylim()[1] * 0.85, f"mean {life.mean():.0f}", fontsize=9)
    ax.set_xlabel("cycles until failure")
    ax.set_ylabel("# engines")
    ax.set_title("Engine lifetime (100 training engines, same engine model)")
    return img(fig)


def fig_trend_pair():
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.3))
    for ax, s, word in zip(axes, ["s11", "s12"], ["rises", "falls"]):
        for _, d in train.groupby("unit"):
            ax.plot(d["RUL"], d[s], color="0.75", linewidth=0.4, alpha=0.35)
        mc = train.groupby("RUL")[s].mean()
        mc = mc[mc.index <= 250]
        ax.plot(mc.index, mc.values, color="black", linewidth=2)
        ax.axvline(RUL_CAP, color="black", linestyle="--", linewidth=1)
        ax.text(RUL_CAP - 3, ax.get_ylim()[1], " 125", va="top", fontsize=8)
        ax.set_xlim(250, 0)
        ax.set_title(f"sensor {s} {word} near failure", fontsize=10)
        ax.set_xlabel("cycles before failure → 0")
    fig.suptitle("100 engines aligned at failure (grey) · fleet mean (black)", fontsize=10)
    return img(fig)


def fig_cap():
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.1), sharey=True)
    for u, ls in zip([1, 2, 3], ["-", "--", ":"]):
        d = train[train["unit"] == u]
        axes[0].plot(d["cycle"], d["RUL"], color="black", linestyle=ls, label=f"engine {u}")
        axes[1].plot(d["cycle"], d["RUL_capped"], color="black", linestyle=ls)
    axes[0].set_title("Label before: RUL falls from day 1", fontsize=10)
    axes[1].set_title(f"Label after: capped at {RUL_CAP} (flat, then down)", fontsize=10)
    for ax in axes:
        ax.set_xlabel("cycle")
    axes[0].set_ylabel("RUL")
    axes[0].legend(fontsize=7.5)
    return img(fig)


def fig_split_schematic():
    rng = np.random.default_rng(0)
    n_eng, n_seg = 6, 40
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.4))
    for ax, title, by_engine in [(axes[0], "Random rows  ✗", False), (axes[1], "By engine  ✓", True)]:
        for e in range(n_eng):
            for t in range(n_seg):
                is_val = (e in {1, 4}) if by_engine else rng.random() < 0.2
                ax.add_patch(plt.Rectangle((t, e), 1, 0.8, fc="black" if is_val else "white", ec="0.6", lw=0.3))
        ax.set_xlim(0, n_seg)
        ax.set_ylim(n_eng, -0.2)
        ax.set_yticks([e + 0.4 for e in range(n_eng)], [f"engine {e + 1}" for e in range(n_eng)], fontsize=8)
        ax.set_xticks([])
        ax.set_xlabel("time (cycles) →", fontsize=8)
        ax.spines[:].set_visible(False)
        ax.set_title(title)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec="0.4"), plt.Rectangle((0, 0), 1, 1, fc="black")],
               labels=["train", "validation"], ncol=2, loc="lower center", fontsize=8, bbox_to_anchor=(0.5, -0.08))
    return img(fig)


def fig_leak_bar():
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(leak_mean))
    w = 0.36
    ax.bar(x - w / 2, leak_mean["random_rows"], w, yerr=leak_std["random_rows"], capsize=3,
           color="white", edgecolor="black", hatch="///", label="random rows (leaky)")
    ax.bar(x + w / 2, leak_mean["by_engine"], w, yerr=leak_std["by_engine"], capsize=3,
           color="0.25", edgecolor="black", label="by engine (honest)")
    for i, win in enumerate(leak_mean.index):
        for off, col in [(-w / 2, "random_rows"), (w / 2, "by_engine")]:
            v = leak_mean.loc[win, col]
            ax.text(i + off, v + leak_std.loc[win, col] + 0.4, f"{v:.1f}", ha="center", fontsize=9)
    ratios = leak_mean["by_engine"] / leak_mean["random_rows"]
    ax.set_xticks(x, [f"{n}\n(gap {r:.1f}×)" for n, r in zip(["raw sensors", "rolling mean 10", "rolling mean 30"], ratios)])
    ax.set_ylabel("validation RMSE (cycles)")
    ax.set_title("Same model, same data, only the split differs")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0, leak_mean.values.max() * 1.3)
    return img(fig)


def fig_features():
    df, *_ = step3_data()
    d1 = df[df["unit"] == 1]
    fig, axes = plt.subplots(3, 1, figsize=(8, 4.4), sharex=True)
    axes[0].plot(d1["cycle"], d1["s11"], color="0.7", linewidth=0.8, label="raw s11 (one reading per cycle)")
    axes[0].plot(d1["cycle"], d1["s11_mean30"], color="black", linewidth=2, label="mean of last 30")
    axes[0].legend(fontsize=8, loc="upper left", ncol=2)
    axes[0].set_ylabel("level")
    axes[1].plot(d1["cycle"], d1["s11_std30"], color="black")
    axes[1].set_ylabel("std30")
    axes[2].plot(d1["cycle"], d1["s11_slope30"], color="black")
    axes[2].axhline(0, color="0.5", linewidth=0.8)
    axes[2].set_ylabel("slope30")
    axes[2].set_xlabel(f"cycle  (engine 1 fails at cycle {d1['cycle'].max()})")
    full = d1["cycle"] >= 30
    for ax, col in [(axes[1], "s11_std30"), (axes[2], "s11_slope30")]:
        lo, hi = d1.loc[full, col].min(), d1.loc[full, col].max()
        ax.set_ylim(lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo))
    for ax in axes:
        ax.axvspan(0, 29, color="0.88")
    axes[0].set_title("Sensor s11, engine 1: level (mean) · volatility (std) · speed of wear (slope)")
    return img(fig)


def fig_nasa():
    d = np.linspace(-40, 40, 200)
    fig, ax = plt.subplots(figsize=(8, 2.3))
    ax.plot(d, np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1), color="black", linewidth=2, label="NASA score")
    ax.plot(d, np.abs(d) / 10, color="0.55", linestyle="--", linewidth=1.2, label="symmetric |d| / 10")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.text(-15, 18, "EARLY\n(safe, wastes life)", fontsize=8)
    ax.text(4, 26, "LATE\n(fails before repair)", fontsize=8)
    ax.set_xlabel("d = predicted − true RUL (cycles)")
    ax.set_ylabel("penalty")
    ax.set_title("NASA score: a late error costs more than an early one")
    ax.legend(fontsize=7, loc="upper left")
    return img(fig, "88%")


def fig_err_bin_linear():
    _, by_bin, _ = step3_results()
    fig, ax = plt.subplots(figsize=(8, 2.4))
    ax.bar(by_bin.index.astype(str), by_bin["mean"], color=["black" if v > 0 else "white" for v in by_bin["mean"]],
           edgecolor="black")
    for i, v in enumerate(by_bin["mean"]):
        ax.text(i, v + (0.8 if v > 0 else -0.8), f"{v:+.0f}", ha="center", va="bottom" if v > 0 else "top", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(by_bin["mean"].min() * 1.5, by_bin["mean"].max() * 1.35)
    ax.set_xlabel("true RUL (cycles)")
    ax.set_ylabel("mean error\n(pred − true)")
    ax.set_title("Linear model: where does it err?  black = LATE (dangerous) · white = early")
    return img(fig, "92%")


def fig_line_vs_bend():
    df, feats, tr, va, tu, vu = step3_data()
    y_tr = tr["RUL_capped"]
    corr = tr[feats].corrwith(y_tr).abs().sort_values(ascending=False)
    f = corr.index[0]
    one = LinearRegression().fit(tr[[f]], y_tr)
    trend = tr.groupby(pd.cut(tr[f], 30), observed=True).agg(x=(f, "mean"), y=("RUL_capped", "mean"))
    fig, ax = plt.subplots(figsize=(8, 2.9))
    ax.scatter(tr[f], y_tr, s=3, color="0.78", alpha=0.4, linewidths=0, label="train rows (1 dot = 1 cycle)")
    ax.plot(trend["x"], trend["y"], color="black", linewidth=2.5, label="true pattern: flat, then bends")
    xs = np.linspace(tr[f].min(), tr[f].max(), 100)
    ax.plot(xs, one.intercept_ + one.coef_[0] * xs, color="black", linewidth=1.8, linestyle="--",
            label="Linear Regression: one fixed slope")
    ax.set_ylim(-35, 160)
    ax.set_xlabel(f"{f}  (the feature most correlated with RUL)")
    ax.set_ylabel("RUL")
    ax.set_title("Why: a straight line cannot follow \"flat, then bend down\"")
    ax.legend(fontsize=8, loc="lower left")
    return img(fig), f, one.coef_[0]


def fig_depth_curve():
    _, _, curve, best_d, _ = step4_trees()
    fig, ax = plt.subplots(figsize=(8, 3.1))
    ax.plot(curve.index, curve["train"], "o--", color="0.5", markersize=4, label="train RMSE")
    ax.plot(curve.index, curve["val"], "o-", color="black", markersize=4, label="validation RMSE")
    ax.axvline(best_d, color="black", linestyle=":", linewidth=1)
    ax.axvspan(0.5, best_d, color="0.93")
    ax.text(1.2, 3, "UNDERFIT\n(too simple)", fontsize=8, va="bottom")
    ax.text(15, 8, "OVERFIT\n(memorises)", fontsize=8, va="bottom")
    ax.text(best_d + 0.3, curve.loc[best_d, "val"] + 4, f"best single tree: depth {best_d}, val {curve.loc[best_d, 'val']:.1f}",
            fontsize=8, va="bottom")
    ax.set_xlim(0.5, 20.5)
    ax.set_xticks(range(1, 21, 2))
    ax.set_xlabel("max_depth of one decision tree")
    ax.set_ylabel("RMSE (cycles)")
    ax.set_title("One tree: deeper = train error keeps falling, validation error is U-shaped")
    ax.legend(fontsize=8, loc="center right")
    return img(fig)


def fig_ensembles():
    rf, rf_k, single, staged, _ = step4_ensembles()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
    k = np.arange(1, len(rf_k) + 1)
    axes[0].plot(k, rf_k, color="black", linewidth=2, label="average of first k trees")
    axes[0].axhline(single, color="0.5", linestyle="--", linewidth=1.2, label=f"one tree, on average ({single:.1f})")
    axes[0].set_xlabel("number of trees")
    axes[0].set_ylabel("validation RMSE")
    axes[0].set_title("Random Forest (bagging)", fontsize=10)
    axes[0].legend(fontsize=7.5, loc="upper right")
    for lr, ls in zip(staged, ["-", "--", ":"]):
        s = staged[lr]
        axes[1].plot(range(1, len(s) + 1), s, ls, color="black", linewidth=1.5,
                     label=f"learning rate {lr}: best {min(s):.1f}")
    axes[1].axhline(rf_k[-1], color="0.6", linewidth=1, label=f"Random Forest ({rf_k[-1]:.1f})")
    axes[1].set_xlabel("number of trees")
    axes[1].set_title("Gradient Boosting (boosting)", fontsize=10)
    axes[1].legend(fontsize=7.5, loc="upper right")
    axes[0].set_ylim(10, 25)
    return img(fig)


def fig_cv_bar():
    f = facts()
    cv = step4_cv()
    kf, gk = cv["KFold"], cv["GroupKFold"]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    names = ["5-fold KFold\n(split by row)", "5-fold GroupKFold\n(split by engine)", "20 validation\nengines"]
    means = [kf.mean(), gk.mean(), f.val_hand]
    bars = ax.barh(names, means, color=["white", "0.75", "white"], edgecolor="black", height=0.55)
    bars[0].set_hatch("///")
    for i, folds in enumerate([kf, gk]):
        ax.scatter(folds, [i] * len(folds), color="black", s=160, zorder=3, marker="|", linewidths=1.5)   # điểm từng fold
    for i, (v, right) in enumerate(zip(means, [kf.max(), gk.max(), f.val_hand])):
        ax.text(max(v, right) + 0.5, i, f"{v:.1f}", va="center", fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max(means) * 1.2)
    ax.set_xlabel("RMSE of the same Gradient Boosting model (| = one fold)")
    ax.set_title("Cross-validation must also split by engine")
    return img(fig, "94%")


def fig_search():
    f = facts()
    cvr, _ = step4_search()
    fig, ax = plt.subplots(figsize=(8, 2.8))
    x = np.arange(1, len(cvr) + 1)
    ax.axhspan(f.gk - f.gk_std, f.gk + f.gk_std, color="0.88", label=f"hand config {f.gk:.2f} ± fold noise {f.gk_std:.2f}")
    ax.axhline(f.gk, color="0.4", linewidth=1)
    ax.plot(x, cvr["cv_rmse"], "o", color="black", markersize=4, label="30 random combos (sorted)")
    ax.set_xlabel("combo rank")
    ax.set_ylabel("CV RMSE\n(by engine)")
    ax.set_title("Random search: almost every combo is inside the noise band")
    ax.legend(fontsize=8, loc="upper left")
    return img(fig, "94%")


def fig_err_compare():
    _, by_bin, *_ = step4_final()
    fig, ax = plt.subplots(figsize=(8, 2.0))
    x = np.arange(len(by_bin))
    ax.bar(x - 0.2, by_bin["Ridge"], 0.4, color="white", edgecolor="black", hatch="///", label="Linear model (Ridge)")
    ax.bar(x + 0.2, by_bin["GB"], 0.4, color="black", label="Gradient Boosting")
    for i, (a, g) in enumerate(zip(by_bin["Ridge"], by_bin["GB"])):
        for off, v in [(-0.2, a), (0.2, g)]:
            ax.text(i + off, v + (0.6 if v > 0 else -0.6), f"{v:+.0f}", ha="center", va="bottom" if v > 0 else "top", fontsize=7.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, by_bin.index.astype(str))
    ax.set_ylim(by_bin.values.min() * 1.5, by_bin.values.max() * 1.35)
    ax.set_xlabel("true RUL (cycles)")
    ax.set_ylabel("mean error")
    ax.set_title("Validation: above 0 = LATE (dangerous) · below 0 = early")
    ax.legend(fontsize=8, loc="lower left")
    return img(fig, "90%")


def fig_test():
    _, _, _, te, p_test, _ = step4_final()
    d = p_test - te["RUL_true"].values
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.4))
    axes[0].scatter(te["RUL_true"], p_test, s=12, color="black")
    axes[0].plot([0, 150], [0, 150], color="0.5", linestyle="--", linewidth=1, label="perfect")
    axes[0].axhline(RUL_CAP, color="0.5", linestyle=":", linewidth=1, label=f"cap {RUL_CAP}")
    axes[0].set_xlabel("true RUL")
    axes[0].set_ylabel("predicted RUL")
    axes[0].set_title("100 test engines (1 dot = 1 engine)", fontsize=10)
    axes[0].legend(fontsize=7.5, loc="upper left")
    edges = np.arange(-60, 45, 5)
    axes[1].hist(d[d <= 0], bins=edges, color="white", edgecolor="black", label="early")
    axes[1].hist(d[d > 0], bins=edges, color="black", edgecolor="black", label="late")
    axes[1].set_xlabel("error = predicted − true (cycles)")
    axes[1].set_ylabel("# engines")
    axes[1].set_title("Error distribution", fontsize=10)
    axes[1].legend(fontsize=7.5, loc="upper left")
    return img(fig)


def fig_lstm_seeds():
    """Bước 5: RMSE validation và test của GB, từng seed LSTM và ensemble."""
    f, s5 = facts(), step5()
    names = ["Gradient Boosting\n(Part 2.1)"] + [f"LSTM\nseed {s}" for s in s5.seeds] + ["LSTM ensemble\n(3 seeds, official)"]
    val = [f.val_gb, *s5.v_seed, s5.v_ens]
    tst = [f.t_gb.RMSE, *s5.t_seed, s5.t_ens]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.bar(x - 0.2, val, 0.4, color="white", edgecolor="black", hatch="///", label="validation (20 engines)")
    ax.bar(x + 0.2, tst, 0.4, color="black", label="test (100 engines, scored once)")
    for i, (a, b) in enumerate(zip(val, tst)):
        ax.text(i - 0.2, a + 0.3, f"{a:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.2, b + 0.3, f"{b:.1f}", ha="center", fontsize=8, fontweight="bold")
    ax.axvline(0.5, color="0.5", linestyle=":", linewidth=1)
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylim(0, max(tst) * 1.32)
    ax.set_ylabel("RMSE (cycles)")
    ax.set_title("Same LSTM, only the random seed changes → test RMSE moves by 2.6 cycles")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    return img(fig, "92%")


def fig_lstm_vs_gb():
    """Bước 5: lỗi trên từng engine test của GB và LSTM: hai model sai ở cùng các engine."""
    s5, s6 = step5(), step6()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.scatter(s5.d_gb, s5.d_lstm, s=12, color="black")
    lim = [min(s5.d_gb.min(), s5.d_lstm.min()) - 3, max(s5.d_gb.max(), s5.d_lstm.max()) + 3]
    ax.plot(lim, lim, color="0.5", linestyle="--", linewidth=1, label="same error")
    ax.axhline(0, color="0.75", linewidth=0.8)
    ax.axvline(0, color="0.75", linewidth=0.8)
    k = int(np.flatnonzero(s5.units == s6.case_unit)[0])
    ax.annotate(f"engine {s6.case_unit}: both late\n(explained in Part 3)", (s5.d_gb[k], s5.d_lstm[k]),
                xytext=(-150, 4), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.text(lim[1] - 1, lim[0] + 2, "right / top = predicted too LATE", ha="right", fontsize=8, color="0.3")
    ax.set_xlabel("Gradient Boosting error (cycles)")
    ax.set_ylabel("LSTM error (cycles)")
    ax.set_title(f"100 test engines: error correlation {s5.corr:.2f}", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    return img(fig, "76%")


def fig_sensor_importance():
    """Bước 6: hai cách đo, theo sensor: SHAP (dự đoán dịch bao nhiêu) và permutation (sai số tăng bao nhiêu)."""
    s6 = step6()
    imp = s6.imp[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    axes[0].barh(imp.index, imp["shap"], color="black", height=0.6)
    axes[0].set_xlabel("mean |SHAP| (cycles of RUL)")
    axes[0].set_title("SHAP: how far it moves the prediction", fontsize=10)
    axes[1].barh(imp.index, imp["perm"], color="white", edgecolor="black", height=0.6)
    axes[1].set_xlabel("extra RMSE when shuffled (cycles)")
    axes[1].set_title("Permutation: how much worse without it", fontsize=10)
    for ax in axes:
        ax.tick_params(axis="y", labelsize=8.5)
    fig.suptitle(f"Which sensors does the model use? (validation; 6 features per sensor combined) · rank agreement {s6.spear:.2f}",
                 fontsize=10)
    return img(fig, "96%")


def fig_shap_local():
    """Bước 6: giải thích MỘT dự đoán: base value + đóng góp của từng sensor = RUL dự đoán (waterfall, đen trắng)."""
    s6 = step6()
    top = s6.local.reindex(s6.local.abs().sort_values(ascending=False).index)[:5]
    items = list(top.items()) + [(f"other {len(s6.local) - len(top)} sensors", s6.local.drop(top.index).sum())]
    fig, ax = plt.subplots(figsize=(8, 3.1))
    start = s6.base
    for i, (name, v) in enumerate(items):
        ax.barh(i, v, left=start, color="black" if v < 0 else "white", edgecolor="black", height=0.6)
        ax.text(min(start, start + v) - 1.5, i, f"{v:+.1f}", va="center", ha="right", fontsize=8.5)
        start += v
    ax.axvline(s6.base, color="0.5", linestyle="--", linewidth=1)
    ax.axvline(start, color="black", linewidth=1.2)
    ax.text(s6.base + 1, -0.95, f"start: average engine {s6.base:.0f}", fontsize=8.5, va="center")
    ax.text(start + 1, -0.95, f"prediction {start:.0f}", fontsize=8.5, va="center", fontweight="bold")
    ax.set_yticks(range(len(items)), [n for n, _ in items], fontsize=8.5)
    ax.set_ylim(len(items) - 0.4, -1.4)
    ax.set_xlim(0, s6.base + 15)
    ax.set_xlabel("predicted RUL (cycles)")
    ax.set_title(f"Validation engine {s6.unit}, cycle {s6.cycle}: true RUL 20, predicted {start:.0f}. Why?", fontsize=10)
    return img(fig, "92%")


def fig_shap_dependence():
    """Bước 6 (appendix): SHAP của s4_mean10 theo giá trị: phẳng rồi gãy, không phải đường thẳng."""
    s6 = step6()
    small, *_ = step4_trees()
    _, feats, *_ = step3_data()
    fig, ax = plt.subplots(figsize=(8, 2.4))
    ax.scatter(s6.dep_x, s6.dep_y, s=3, color="black", alpha=0.25)
    ax.axhline(0, color="0.6", linewidth=0.8)
    if feats[small.tree_.feature[0]] == "s4_mean10":   # câu hỏi đầu tiên của cây 3 tầng (A3)
        thr = small.tree_.threshold[0]
        ax.axvline(thr, color="black", linestyle=":", linewidth=1)
        ax.text(thr + 0.4, 2.5, f"← first split of the depth-3 tree (A3): {thr:.1f}", fontsize=8, va="center")
    ax.set_xlabel("s4_mean10 (mean of sensor s4 over the last 10 cycles)")
    ax.set_ylabel("SHAP (cycles)")
    ax.set_title("SHAP dependence: flat while healthy, then a sharp drop (a line cannot do this)", fontsize=10)
    return img(fig, "92%")


def fig_policy_example():
    """Bước 7: một engine validation: khi nào mỗi policy dừng máy, và bỏ phí bao nhiêu tuổi thọ."""
    s7 = step7()
    u = step3_data()[5][1]
    eng = s7.va[s7.va["unit"] == u]
    L = int(eng["cycle"].max())
    r = predictive_stop_rul(eng, [s7.th])[0, 0]
    t_stop = L - r
    fig, ax = plt.subplots(figsize=(8, 3.1))
    ax.axvspan(t_stop, L, color="0.85", zorder=0)
    ax.plot(eng["cycle"], eng["RUL"].clip(upper=170), color="black", linewidth=2, label="true RUL")
    ax.plot(eng["cycle"], eng["pred"], color="0.5", linewidth=1.2, label="predicted RUL (Gradient Boosting)")
    ax.axhline(s7.th, color="black", linestyle="--", linewidth=1, label=f"threshold θ = {s7.th}")
    ax.axvline(s7.T, color="black", linestyle=":", linewidth=1.3)
    box = dict(boxstyle="round", facecolor="white", edgecolor="0.6")
    ax.annotate(f"fixed schedule: stop at cycle {s7.T}\n→ {L - s7.T} cycles of life wasted", (s7.T, 120), xytext=(8, 150),
                fontsize=8, bbox=box, arrowprops=dict(arrowstyle="->"))
    ax.annotate(f"predictive: first cycle with prediction ≤ {s7.th}\n→ stop at {t_stop:.0f}, {r:.0f} cycles wasted (grey)",
                (t_stop, s7.th), xytext=(165, 130), fontsize=8, bbox=box, arrowprops=dict(arrowstyle="->"))
    ax.annotate(f"failure\n(cycle {L})", (L, 0), xytext=(L - 4, 38), ha="center", fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(0, L + 12)
    ax.set_ylim(0, 178)
    ax.set_xlabel("cycle")
    ax.set_ylabel("RUL")
    ax.set_title(f"Validation engine {u}: the same machine under two stop rules", fontsize=10)
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(0, 0.33))
    return img(fig, "94%")


def fig_cost_theta():
    """Bước 7: chi phí theo θ trên OOF train (để chọn) và validation (chỉ để so), số engine hỏng (cột xám)."""
    s7 = step7()
    i, sc = s7.ix(s7.th), s7.sched_tr["cost_rate"][s7.T - T_GRID[0]]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax2 = ax.twinx()
    ax2.bar(THETAS, s7.pred_tr["n_fail"], color="0.82", width=0.8)
    ax2.set_ylim(0, 2.5 * len(s7.life_tr))
    ax2.set_ylabel("train engines that\nfailed (grey bars)", fontsize=8.5)
    ax2.spines["right"].set_visible(True)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot(THETAS, s7.pred_tr["cost_rate"], color="black", linewidth=2, label="80 train engines, out-of-fold: used to choose θ")
    ax.plot(THETAS, s7.pred_va["cost_rate"], color="0.45", linestyle="--", linewidth=1.2, label="20 validation engines: only to compare")
    ax.axhline(sc, color="black", linestyle=":", linewidth=1, label=f"best fixed schedule (every {s7.T} cycles): {sc:.2f}")
    ax.plot(s7.th, s7.pred_tr["cost_rate"][i], "o", color="black")
    ax.annotate(f"θ* = {s7.th}: {s7.pred_tr['cost_rate'][i]:.2f}, 0 failures", (s7.th, s7.pred_tr["cost_rate"][i]),
                xytext=(s7.th + 9, 4.4), fontsize=8.5, arrowprops=dict(arrowstyle="->"))
    ax.text(7, 11.4, "← θ too small: machines fail", fontsize=8, va="top")
    ax.text(59, 7.05, "θ too large → healthy life wasted", fontsize=8, ha="right")
    ax.set_ylim(4, 12)
    ax.set_xlim(0, 61)
    ax.set_xlabel("threshold θ: stop when predicted RUL ≤ θ")
    ax.set_ylabel("cost per 1,000\noperating cycles")
    ax.legend(fontsize=7.5, loc="upper right")
    return img(fig, "94%")


def fig_sensitivity():
    """Bước 7: % tiết kiệm so với lịch cố định khi tỷ lệ C_fail / C_pm thay đổi (T*, θ* chọn lại mỗi lần)."""
    s7 = step7()
    se = s7.sens
    fig, ax = plt.subplots(figsize=(8, 2.9))
    ax.plot(se.index, se["saving"], color="black", linewidth=1.6)
    ax.axvline(C_FAIL / C_PM, color="0.5", linestyle=":", linewidth=1)
    # chú thích T*, θ* chọn lại ở vài tỷ lệ: hỏng càng đắt → lịch cố định càng phải dừng sớm
    for r, off in [(2, (10, -34)), (5, (6, 10)), (20, (6, -24))]:
        ax.annotate(f"schedule every {se.loc[r, 'T']}, θ* = {se.loc[r, 'theta']}", (r, se.loc[r, "saving"]), xytext=off,
                    textcoords="offset points", fontsize=7.5, ha="left", arrowprops=dict(arrowstyle="-", color="0.5"))
    ax.set_ylim(0, 55)
    ax.set_xlabel("assumed cost of a failure / cost of a planned stop (used: 10)")
    ax.set_ylabel("saving vs fixed\nschedule (%)")
    ax.set_title(f"Change the cost assumption: still {se['saving'].min():.0f}–{se['saving'].max():.0f}% cheaper than the schedule", fontsize=10)
    return img(fig, "90%")


def fig_classification():
    """Bước 7 (appendix): nhìn như classification: precision/recall/F1 theo θ, và F1 cao nhất ≠ chi phí thấp nhất."""
    s7 = step7()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.6))
    axes[0].plot(THETAS, s7.p_va, color="black", label="precision")
    axes[0].plot(THETAS, s7.r_va, color="black", linestyle="--", label="recall")
    axes[0].plot(THETAS, s7.f_va, color="0.55", linewidth=1.8, label="F1")
    axes[1].plot(THETAS, s7.pred_tr["cost_rate"], color="black")
    for th, lab in [(s7.th, "θ* (cost)"), (s7.th_f1, "θ (best F1)")]:
        axes[0].axvline(th, color="0.6", linestyle=":")
        axes[0].text(th + 0.7, 0.05, lab, rotation=90, fontsize=7.5)
        c = s7.pred_tr["cost_rate"][s7.ix(th)]
        axes[1].plot(th, c, "o", color="black")
        axes[1].annotate(f"{lab} = {th}: {c:.2f}", (th, c), xytext=(th + 3, c + 1.6), fontsize=8, arrowprops=dict(arrowstyle="->"))
    axes[0].set_xlabel("θ")
    axes[0].set_title(f"Per row: \"fails within {H} cycles?\" (validation)", fontsize=9.5)
    axes[0].legend(fontsize=7.5, loc="center right")
    axes[1].set_ylim(4, 12)
    axes[1].set_xlabel("θ")
    axes[1].set_ylabel("cost / 1,000 cycles (train OOF)", fontsize=8.5)
    axes[1].set_title("Best F1 ≠ lowest cost", fontsize=9.5)
    return img(fig)


def fig_model_value():
    """Bước 7 (appendix): cùng policy, ba nguồn dự đoán RUL: model sai nhiều hơn → θ* lớn hơn → bỏ phí nhiều hơn."""
    s7 = step7()
    sc = s7.sched_tr["cost_rate"][s7.T - T_GRID[0]]
    fig, ax = plt.subplots(figsize=(8, 2.3))
    for (n, c), style in zip(s7.curves.items(), ["--", "-", ":"]):
        ax.plot(THETAS, c, style, color="black", linewidth=1.6, label=f"{n}: θ* = {s7.value.loc[n, 'theta']}")
        ax.plot(THETAS[np.argmin(c)], c.min(), "o", color="black")
    ax.axhline(sc, color="0.6", linewidth=1, label=f"fixed schedule ({s7.T})")
    ax.set_ylim(4, 10)
    ax.set_xlabel("θ")
    ax.set_ylabel("cost / 1,000 cycles\n(train OOF)", fontsize=8.5)
    ax.set_title("Less accurate model → needs a larger margin θ → wastes more life", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")
    return img(fig, "90%")


def fig_sequence():
    """Bước 5 (appendix): input của LSTM = ma trận 30 cycle × 14 sensor (đã standardize), lúc khỏe và lúc sắp hỏng."""
    s5 = step5()
    vu = step3_data()[5]
    d = train[train["unit"] == vu[0]]
    z = (d[s5.sensors].to_numpy() - s5.scaler[0]) / s5.scaler[1]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.6), sharey=True)
    for ax, (name, end) in zip(axes, [("healthy", 90), ("near failure", len(d))]):
        ax.imshow(z[end - s5.window:end].T, cmap="gray_r", aspect="auto", vmin=-3, vmax=3)
        ax.set_title(f"engine {vu[0]}, {name}: RUL {int(d['RUL_capped'].iloc[end - 1])}", fontsize=9.5)
        ax.set_xlabel(f"last {s5.window} cycles (right = now)", fontsize=8.5)
    axes[0].set_yticks(range(len(s5.sensors)), s5.sensors, fontsize=7)
    fig.suptitle("LSTM input: 30 cycles × 14 sensors, standardized (darker = higher than the train average)", fontsize=10)
    return img(fig, "88%")



# ================================================================ DỮ LIỆU THÊM: các mục notebook mà phần trên chưa tính
STEP5_VAL_CACHE = OUT_DIR / "step5_lstm_val.csv"    # dự đoán validation của 3 seed LSTM (notebook 05, mục 5.7)
STEP5_HIST_CACHE = OUT_DIR / "step5_history.csv"   # learning curve của seed 42 (mục 5.6)


def lstm_units():
    """Notebook 05: tách 10 trong 80 engine train làm early-stopping set (vẫn chia theo engine)."""
    tu, _ = load_split()
    rng = np.random.RandomState(RANDOM_STATE)
    es = sorted(rng.choice(tu, size=10, replace=False).tolist())
    return [u for u in tu if u not in es], es


@lru_cache(maxsize=None)
def gd_toy():
    """Notebook 05, mục 5.2: gradient descent viết tay cho RUL ≈ w·s11 + b, 4 learning rate × 40 bước."""
    import torch
    fit_units, _ = lstm_units()
    rows = train[train["unit"].isin(fit_units)]
    # standardize s11 và chia label cho 125: input và label cùng thang nhỏ → learning rate dễ chọn
    x = torch.tensor(StandardScaler().fit_transform(rows[["s11"]]).ravel(), dtype=torch.float32)
    y = torch.tensor(rows["RUL_capped"].values / RUL_CAP, dtype=torch.float32)
    runs = {}
    for lr in [1.05, 0.5, 0.05, 0.005]:
        w = torch.zeros(1, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        hist = []
        for _ in range(40):
            loss = ((w * x + b - y) ** 2).mean()   # 1. forward + 2. loss (MSE)
            loss.backward()                        # 3. backward: autograd điền w.grad, b.grad
            with torch.no_grad():                  # 4. update ngược hướng gradient
                w -= lr * w.grad
                b -= lr * b.grad
                w.grad.zero_()                     # PyTorch cộng dồn gradient → xóa sau mỗi bước
                b.grad.zero_()
            hist.append(loss.item())
        runs[lr] = (np.sqrt(hist) * RUL_CAP, w.item(), b.item())   # MSE trên label/125 → RMSE theo cycle
    w_exact, b_exact = np.polyfit(x.numpy(), y.numpy(), 1)           # lời giải chính xác để đối chiếu
    return runs, w_exact, b_exact


@lru_cache(maxsize=None)
def step5_val():
    """Notebook 05, mục 5.6–5.8: LSTM train trên 70 engine, early stopping trên 10 engine, 3 seed.
    Notebook không lưu learning curve và dự đoán validation → chạy lại đúng code đó một lần rồi lưu cache."""
    if STEP5_VAL_CACHE.exists() and STEP5_HIST_CACHE.exists() and "--rerun" not in sys.argv:
        return pd.read_csv(STEP5_VAL_CACHE), pd.read_csv(STEP5_HIST_CACHE, index_col=0)
    print("Running step-5 LSTM training (3 seeds, ~1 min)...")
    import copy
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from numpy.lib.stride_tricks import sliding_window_view

    class LSTMRegressor(nn.Module):   # giống notebook 05: LSTM(14 → 32) → hidden state cycle cuối → Dropout → Linear
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(len(SENSORS), 32, num_layers=1, batch_first=True)
            self.dropout = nn.Dropout(0.2)
            self.head = nn.Linear(32, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.dropout(out[:, -1, :])).squeeze(-1)

    fit_units, es_units = lstm_units()
    _, vu = load_split()
    scaler = StandardScaler().fit(train.loc[train["unit"].isin(fit_units), SENSORS])   # chỉ fit trên 70 engine

    def seqs(units, window=30):
        # mỗi dòng → ma trận 30 cycle × 14 sensor; cycle đầu được lặp lại (edge padding) để dòng nào cũng có sequence
        X, y = [], []
        for _, d in train[train["unit"].isin(units)].sort_values(["unit", "cycle"]).groupby("unit"):
            a = scaler.transform(d[SENSORS]).astype(np.float32)
            a = np.vstack([np.repeat(a[:1], window - 1, axis=0), a])
            X.append(sliding_window_view(a, window, axis=0).transpose(0, 2, 1))
            y.append(d["RUL_capped"].values)
        return np.ascontiguousarray(np.concatenate(X)), np.concatenate(y).astype(np.float32)

    X_fit, y_fit = seqs(fit_units)
    X_es, y_es = seqs(es_units)
    X_va, y_va = seqs(vu)

    def predict(m, X):
        m.eval()                      # tắt dropout
        with torch.no_grad():
            out = [m(torch.from_numpy(X[i:i + 4096])) for i in range(0, len(X), 4096)]
        return clip_rul(torch.cat(out).numpy() * RUL_CAP)

    preds, hist = {}, None
    for seed in [RANDOM_STATE, 0, 1]:
        torch.manual_seed(seed)       # cùng seed → cùng weight khởi tạo, cùng dropout
        m = LSTMRegressor()
        loader = DataLoader(TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit / RUL_CAP)),
                            batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(seed))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        h, best, best_state, bad = [], np.inf, None, 0
        for epoch in range(1, 101):
            m.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(m(xb), yb)
                loss.backward()
                opt.step()
            tr_r, es_r = rmse(y_fit, predict(m, X_fit)), rmse(y_es, predict(m, X_es))
            h.append((epoch, tr_r, es_r))
            if es_r < best:           # tốt hơn mọi epoch trước → lưu weight
                best, bad, best_state = es_r, 0, copy.deepcopy(m.state_dict())
            else:
                bad += 1
                if bad >= 10:         # patience 10 epoch
                    break
        m.load_state_dict(best_state)  # quay về epoch tốt nhất
        preds[f"seed {seed}"] = predict(m, X_va)
        if seed == RANDOM_STATE:
            hist = pd.DataFrame(h, columns=["epoch", "train", "es"]).set_index("epoch")
    rows = train[train["unit"].isin(vu)].sort_values(["unit", "cycle"])
    out = pd.DataFrame({"unit": rows["unit"].to_numpy(), "cycle": rows["cycle"].to_numpy(), "RUL_capped": y_va, **preds})
    out.to_csv(STEP5_VAL_CACHE, index=False)
    hist.to_csv(STEP5_HIST_CACHE)
    return out, hist


@lru_cache(maxsize=None)
def step5_compare():
    """Validation: LSTM ensemble vs Gradient Boosting trên cùng 4.070 dòng (lỗi theo khoảng RUL, độ răng cưa)."""
    df, feats, tr, va, tu, vu = step3_data()
    tuned, *_ = step4_final()
    lv, hist = step5_val()
    seeds = [c for c in lv.columns if c.startswith("seed")]
    lv = lv.assign(lstm=lv[seeds].mean(axis=1))              # ensemble = trung bình 3 seed
    va = va[["unit", "cycle", "RUL_capped"]].assign(gb=clip_rul(tuned.predict(va[feats])))
    va = va.merge(lv[["unit", "cycle", "lstm", *seeds]], on=["unit", "cycle"])   # khớp theo (engine, cycle)
    y = va["RUL_capped"]
    bins = pd.DataFrame({"GB": err_by_bin(y, va["gb"].to_numpy())["mean"],
                         "LSTM": err_by_bin(y, va["lstm"].to_numpy())["mean"]})
    jump = lambda c: va.groupby("unit")[c].diff().abs().mean()   # noqa: E731 — |dự đoán(t) − dự đoán(t−1)|
    seed_rmse = {s: rmse(y, va[s]) for s in seeds}
    return SimpleNamespace(va=va, bins=bins, jump_gb=jump("gb"), jump_lstm=jump("lstm"), hist=hist,
                           best_epoch=int(hist["es"].idxmin()), stop_epoch=int(hist.index.max()),
                           seed_rmse=seed_rmse, ens_rmse=rmse(y, va["lstm"]), gb_rmse=rmse(y, va["gb"]))


@lru_cache(maxsize=None)
def perm_features():
    """Notebook 06, mục 6.1: permutation importance của từng feature trên validation (5 lần xáo)."""
    from sklearn.inspection import permutation_importance
    df, feats, tr, va, tu, vu = step3_data()
    tuned, *_ = step4_final()
    p = permutation_importance(tuned, va[feats], va["RUL_capped"], scoring="neg_root_mean_squared_error",
                               n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    return pd.DataFrame({"mean": p.importances_mean, "std": p.importances_std}, index=feats).sort_values("mean", ascending=False)


@lru_cache(maxsize=None)
def shap_explanation():
    """Explanation đầy đủ của SHAP (giá trị + dữ liệu) cho beeswarm, mục 6.4."""
    import shap
    df, feats, tr, va, tu, vu = step3_data()
    tuned, *_ = step4_final()
    return shap.TreeExplainer(tuned)(va[feats])


# ================================================================ HÌNH THÊM (vẽ lại hình của notebook bằng tiếng Anh, đen trắng)
GRAY = matplotlib.colors.LinearSegmentedColormap.from_list("gray_print", ["#d0d0d0", "#000000"])  # cho SHAP beeswarm


def fig_sensors_by_cycle():
    """Mục 1.3: 14 sensor theo cycle, 6 engine đầu. Đánh dấu × ở cycle hỏng: mỗi engine kết thúc một chỗ khác."""
    fig, axes = plt.subplots(4, 4, figsize=(8.4, 6.6))
    for ax, s in zip(axes.flat, SENSORS):
        for u in range(1, 7):
            d = train[train["unit"] == u]
            ax.plot(d["cycle"], d[s], color="0.35", linewidth=0.45)
            ax.plot(d["cycle"].iloc[-1], d[s].iloc[-1], "x", color="black", markersize=3.5)
        ax.set_title(s, fontsize=9)
        ax.tick_params(labelsize=6.5)
    for ax in axes.flat[len(SENSORS):]:
        ax.axis("off")
    axes.flat[14].text(0.05, 0.5, "1 line = 1 engine (engines 1–6)\n× = the cycle it failed\nx-axis: cycle", fontsize=8.5, va="center")
    fig.suptitle("14 sensors over time, raw readings", fontsize=10)
    return img(fig)


def fig_aligned():
    """Mục 1.4: 100 engine căn theo lúc hỏng (xám), trung bình cả fleet (đen), mốc 125 cycle (nét đứt)."""
    fig, axes = plt.subplots(4, 4, figsize=(8.4, 6.2))
    for ax, s in zip(axes.flat, SENSORS):
        for _, d in train.groupby("unit"):
            ax.plot(d["RUL"], d[s], color="0.8", linewidth=0.3, alpha=0.35)
        mc = train.groupby("RUL")[s].mean()
        mc = mc[mc.index <= 250]                 # trên 250 chỉ còn vài engine → trung bình không đáng tin
        ax.plot(mc.index, mc.values, color="black", linewidth=1.5)
        ax.axvline(RUL_CAP, color="black", linestyle="--", linewidth=0.8)
        ax.set_xlim(250, 0)
        ax.set_title(s + ("  (wide band)" if s in ("s9", "s14") else ""), fontsize=9)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.tick_params(labelsize=6.5)
    for ax in axes.flat[len(SENSORS):]:
        ax.axis("off")
    axes.flat[14].text(0.05, 0.5, "grey: 100 engines\nblack: fleet mean\ndashed: 125 cycles before failure\nx-axis: cycles before failure → 0",
                       fontsize=8.5, va="center")
    fig.suptitle("Same data, aligned at the failure point", fontsize=10)
    return img(fig)


def fig_smoothing():
    d = train[train["unit"] == 1]
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.plot(d["cycle"], d["s11"], color="0.75", linewidth=0.9, label="raw s11")
    ax.plot(d["cycle"], d["s11"].rolling(5).mean(), color="black", linewidth=1, linestyle="--", label="rolling mean 5")
    ax.plot(d["cycle"], d["s11"].rolling(20).mean(), color="black", linewidth=2, label="rolling mean 20")
    ax.set_xlabel("cycle")
    ax.set_ylabel("s11")
    ax.set_title("Smoothing (engine 1, s11): a larger window is smoother but reacts later", fontsize=10)
    ax.legend(fontsize=8, loc="upper left", ncol=3)
    return img(fig, "92%")


def fig_corr_heatmap():
    corr = train[SENSORS].corr()
    n = len(SENSORS)
    a = np.ma.array(corr.abs().values, mask=np.triu(np.ones((n, n), dtype=bool), k=1))   # chỉ nửa dưới
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(a, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(n), SENSORS, fontsize=8)
    ax.set_yticks(range(n), SENSORS, fontsize=8)
    for i in range(n):
        for j in range(i + 1):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.2, color="white" if abs(v) > 0.6 else "black")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, label="|r|", shrink=0.8)
    ax.set_title("Pearson correlation between the 14 sensors (darker = stronger)", fontsize=10)
    return img(fig, "66%")


def fig_corr_rul():
    cr = train[SENSORS].corrwith(train["RUL"]).sort_values(key=abs)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(cr.index, cr.values, color=["black" if v < 0 else "white" for v in cr], edgecolor="black", linewidth=0.8)
    for i, v in enumerate(cr.values):
        ax.text(v + (0.02 if v > 0 else -0.02), i, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", fontsize=7.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(-0.9, 0.9)
    ax.set_xlabel("correlation with RUL (cycles left before failure)")
    ax.set_title("Which sensors move with wear?  black = rises near failure · white = falls", fontsize=10)
    return img(fig, "86%")


def fig_test_rul():
    _, _, _, te, _, _ = step4_final()
    fig, ax = plt.subplots(figsize=(8, 1.9))
    ax.hist(te["RUL_true"], bins=np.arange(0, 160, 10), color="0.75", edgecolor="black")
    ax.axvline(RUL_CAP, color="black", linestyle="--", linewidth=1)
    ax.text(RUL_CAP + 1.5, ax.get_ylim()[1] * 0.8, f"{(te['RUL_true'] > RUL_CAP).sum()} engines above the cap", fontsize=8)
    ax.set_xlabel("true RUL at the last recorded cycle")
    ax.set_ylabel("# test engines")
    ax.set_title("Test set: 100 engines, one answer each (true RUL 7–145)", fontsize=10)
    return img(fig, "90%")


def fig_engines(series, title, units=None, height=2.5):
    """3 engine validation: RUL thật + vài đường dự đoán. series = [(nhãn, mảng theo dòng va, màu, độ dày, kiểu nét)]."""
    df, feats, tr, va, tu, vu = step3_data()
    units = units or vu[:3]
    fig, axes = plt.subplots(1, len(units), figsize=(8.4, height), sharey=True)
    for ax, u in zip(axes, units):
        m = (va["unit"] == u).to_numpy()
        y = va["RUL_capped"].to_numpy()[m]
        ax.plot(va["cycle"].to_numpy()[m], y, color="black", linewidth=2.2, linestyle="--", label="true RUL")
        for lab, p, c, lw, ls in series:
            ax.plot(va["cycle"].to_numpy()[m], p[m], color=c, linewidth=lw, linestyle=ls, label=f"{lab} ({rmse(y, p[m]):.1f})")
        ax.set_title(f"validation engine {u}", fontsize=9.5)
        ax.set_xlabel("cycle", fontsize=8.5)
        ax.legend(fontsize=6.8, loc="lower left")
    axes[0].set_ylabel("RUL")
    fig.suptitle(title + "  (legend: RMSE on that engine)", fontsize=10)
    return img(fig)


def fig_underfit():
    """Mục 3.8: A = đường thẳng 1 feature vs quy luật thật; B = dự đoán trung bình theo RUL thật; C = một engine."""
    df, feats, tr, va, tu, vu = step3_data()
    _, _, pipes = step3_results()
    y_tr = tr["RUL_capped"]
    corr = tr[feats].corrwith(y_tr).abs().sort_values(ascending=False)
    f = corr.index[0]
    one = LinearRegression().fit(tr[[f]], y_tr)
    pred = pd.Series(clip_rul(pipes["roll"].predict(va[feats])), index=va.index)
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.6))
    ax = axes[0]
    ax.scatter(tr[f], y_tr, s=3, color="0.78", alpha=0.4, linewidths=0, label="train rows (1 dot = 1 cycle)")
    trend = tr.groupby(pd.cut(tr[f], 30), observed=True).agg(x=(f, "mean"), y=("RUL_capped", "mean"))
    ax.plot(trend["x"], trend["y"], color="black", linewidth=2.5, label="true pattern (mean RUL)")
    xs = np.linspace(tr[f].min(), tr[f].max(), 100)
    ax.plot(xs, one.intercept_ + one.coef_[0] * xs, color="black", linewidth=1.8, linestyle="--",
            label=f"Linear Regression on {f} alone: one fixed slope")
    ax.set_ylim(-35, 160)
    ax.set_xlabel(f"{f}  (|corr with RUL| = {corr.iloc[0]:.2f}, the strongest feature)")
    ax.set_ylabel("RUL")
    ax.set_title("A. Cause: a straight line cannot follow \"flat, then bend down\"", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    ax = axes[1]
    by_true = pred.groupby(va["RUL_capped"]).mean()
    xi = by_true.index.values
    ax.plot([0, RUL_CAP], [0, RUL_CAP], color="0.6", linestyle=":", linewidth=1.5, label="perfect (y = x)")
    ax.plot(xi, by_true.values, color="black", linewidth=2, label="Linear Regression, 84 features (mean prediction)")
    ax.fill_between(xi, xi, by_true.values, where=by_true.values > xi, color="0.3", alpha=0.35, interpolate=True, label="LATE")
    ax.fill_between(xi, xi, by_true.values, where=by_true.values <= xi, facecolor="white", edgecolor="0.4", hatch="///",
                    linewidth=0, interpolate=True, label="EARLY")
    ax.set_xlabel("true RUL")
    ax.set_ylabel("predicted RUL")
    ax.set_title("B. Effect on all 20 validation engines: a systematic tilt, not noise", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axes[2]
    m = va["unit"] == vu[0]
    cyc, t, p = va.loc[m, "cycle"], va.loc[m, "RUL_capped"], pred[m]
    ax.plot(cyc, t, color="black", linewidth=2.4, label="true RUL")
    ax.plot(cyc, p, color="0.45", linewidth=1.4, label="Linear Regression, 84 features")
    ax.fill_between(cyc, t, p, where=p > t, color="0.3", alpha=0.35, interpolate=True, label="LATE")
    ax.fill_between(cyc, t, p, where=p <= t, facecolor="white", edgecolor="0.4", hatch="///", linewidth=0, interpolate=True, label="EARLY")
    ax.set_xlabel("cycle")
    ax.set_ylabel("RUL")
    ax.set_title(f"C. One engine ({vu[0]}): early while healthy, late while wearing", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    return img(fig)


def fig_lr_toy():
    runs, _, _ = gd_toy()
    fig, ax = plt.subplots(figsize=(8, 2.9))
    for (lr, (h, w, b)), ls in zip(runs.items(), ["-", "--", "-.", ":"]):
        ax.plot(np.arange(1, 41), h, ls, color="black", linewidth=1.5, label=f"learning rate {lr}: after 40 steps {h[-1]:,.1f}")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("train RMSE (log scale)")
    ax.set_title("Gradient descent on RUL ≈ w·s11 + b: the learning rate decides everything", fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    return img(fig, "92%")


def fig_learning_curve():
    c = step5_compare()
    h = c.hist
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.plot(h.index, h["train"], "--", color="0.5", linewidth=1.4, label="train (70 fit engines)")
    ax.plot(h.index, h["es"], "-", color="black", linewidth=1.8, label="early-stopping set (10 engines)")
    ax.axvline(c.best_epoch, color="black", linestyle=":", linewidth=1)
    ax.text(c.best_epoch - 0.3, 30, f"best epoch {c.best_epoch}: {h['es'].min():.2f}\n(these weights are kept)", fontsize=8, va="top", ha="right")
    ax.annotate(f"stop at epoch {c.stop_epoch}\n(10 epochs without improvement)", (c.stop_epoch, h["es"].iloc[-1]), xytext=(c.stop_epoch - 1, 29),
                fontsize=8, va="top", ha="right", arrowprops=dict(arrowstyle="->"))
    ax.set_ylim(0, 32)
    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE (cycles)")
    ax.set_title("LSTM learning curve (seed 42)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    return img(fig, "92%")


def fig_bin_pair(bins, labels, title, height=2.1):
    """Lỗi trung bình theo khoảng RUL thật cho 2 model (trên 0 = LATE)."""
    fig, ax = plt.subplots(figsize=(8, height))
    x = np.arange(len(bins))
    a, b = bins.columns
    ax.bar(x - 0.2, bins[a], 0.4, color="white", edgecolor="black", hatch="///", label=labels[0])
    ax.bar(x + 0.2, bins[b], 0.4, color="black", label=labels[1])
    for i, (u, v) in enumerate(zip(bins[a], bins[b])):
        for off, val in [(-0.2, u), (0.2, v)]:
            ax.text(i + off, val + (0.6 if val > 0 else -0.6), f"{val:+.0f}", ha="center", va="bottom" if val > 0 else "top", fontsize=7.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, bins.index.astype(str))
    ax.set_ylim(bins.values.min() * 1.6, bins.values.max() * 1.4)
    ax.set_xlabel("true RUL (cycles)")
    ax.set_ylabel("mean error")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    return img(fig, "90%")


def fig_perm_features():
    pi = perm_features()
    top = pi.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(top.index, top["mean"], xerr=top["std"], color="white", edgecolor="black", capsize=3)
    for i, (v, s) in enumerate(zip(top["mean"], top["std"])):
        ax.text(v + s + 0.06, i, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_xlabel("extra validation RMSE when this one feature is shuffled (cycles)")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_title("Permutation importance, one feature at a time: top 15 of 84", fontsize=10)
    return img(fig, "88%")


def fig_group_perm():
    s6, pi = step6(), perm_features()
    groups = {s: [c for c in pi.index if c.split("_")[0] == s] for s in SENSORS}
    g = pd.DataFrame({"group": s6.gpi.drop("s9+s14"), "sum": {s: pi.loc[c, "mean"].sum() for s, c in groups.items()}})
    g = g.sort_values("group")
    y = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(8, 3.7))
    ax.barh(y + 0.2, g["group"], 0.4, color="black", label="shuffle all 6 features of the sensor together")
    ax.barh(y - 0.2, g["sum"], 0.4, color="white", edgecolor="black", hatch="//", label="sum of the 6 single-feature values (previous page)")
    ax.set_yticks(y, g.index, fontsize=8.5)
    ax.set_xlabel("extra validation RMSE (cycles)")
    ax.set_title(f"Per sensor: shuffling the group shows more · s9 + s14 together: {s6.gpi['s9+s14']:.2f}", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    return img(fig, "88%")


def fig_beeswarm():
    import shap
    shap.plots.beeswarm(shap_explanation(), max_display=15, color=GRAY, show=False, plot_size=(8, 5.6))
    fig = plt.gcf()
    plt.title("SHAP on 4,070 validation rows · darker dot = higher feature value", fontsize=10)
    return img(fig, "86%")


def fig_dependence_pair():
    s6 = step6()
    small, *_ = step4_trees()
    df, feats, tr, va, tu, vu = step3_data()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8))
    for ax, f in zip(axes, ["s4_mean10", "s2_mean10"]):
        j = feats.index(f)
        ax.scatter(va[f], s6.sv[:, j], s=3, color="black", alpha=0.25)
        ax.axhline(0, color="0.6", linewidth=0.8)
        ax.set_xlabel(f"{f} (value)", fontsize=9)
        ax.set_title(f"{f}: SHAP {s6.sv[:, j].max():+.0f} to {s6.sv[:, j].min():+.0f} cycles", fontsize=9.5)
        if feats[small.tree_.feature[0]] == f:        # câu hỏi đầu tiên của cây 3 tầng (mục 4.1)
            thr = small.tree_.threshold[0]
            ax.axvline(thr, color="black", linestyle=":", linewidth=1)
            ax.text(thr + 0.6, 3.5, f"← first split of the depth-3 tree: {thr:.1f}", fontsize=7.5, va="center")
    axes[0].set_ylabel("SHAP (cycles)")
    fig.suptitle("Flat while healthy, then a sharp drop past a threshold: not a straight line", fontsize=10)
    return img(fig)


def fig_shap_over_time():
    """Mục 6.6: engine 5, SHAP theo sensor qua mọi cycle (4 sensor mạnh nhất + phần còn lại)."""
    s6 = step6()
    df, feats, tr, va, tu, vu = step3_data()
    tuned, *_ = step4_final()
    m = (va["unit"] == s6.unit).to_numpy()
    eng = va[m]
    contrib = s6.sv_s[m]
    top = list(contrib.abs().mean().nlargest(4).index)
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.4), sharex=True)
    axes[0].plot(eng["cycle"], eng["RUL_capped"], color="black", linewidth=2.2, label="true RUL")
    axes[0].plot(eng["cycle"], clip_rul(tuned.predict(eng[feats])), color="0.5", linewidth=1.3, label=f"prediction = {s6.base:.0f} + sum of SHAP")
    axes[0].axhline(s6.base, color="black", linestyle=":", linewidth=0.8)
    axes[0].set_ylabel("RUL")
    axes[0].legend(fontsize=7.5, loc="lower left")
    for s, ls in zip(top, ["-", "--", "-.", ":"]):
        axes[1].plot(eng["cycle"], contrib[s], ls, color="black", linewidth=1.3, label=s)
    axes[1].plot(eng["cycle"], contrib.drop(columns=top).sum(axis=1), color="0.6", linewidth=1.1, label="other 10 sensors")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("cycle")
    axes[1].set_ylabel("SHAP per sensor")
    axes[1].legend(fontsize=7.5, loc="lower left", ncol=5)
    fig.suptitle(f"Engine {s6.unit} over its whole life: which sensor pulls the prediction down, and since when", fontsize=10)
    return img(fig, "92%")


def fig_case67():
    s6 = step6()
    cmp = pd.DataFrame({"case": s6.case_sv, "typical": s6.typical})
    cmp = cmp.loc[(cmp["case"] - cmp["typical"]).sort_values().index]
    y = np.arange(len(cmp))
    fig, ax = plt.subplots(figsize=(8, 3.7))
    ax.barh(y + 0.2, cmp["case"], 0.4, color="black", label=f"test engine {s6.case_unit}")
    ax.barh(y - 0.2, cmp["typical"], 0.4, color="white", edgecolor="black",
            label=f"typical engine with RUL {s6.case_true} ± 5 ({s6.n_near:,} train rows)")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y, cmp.index, fontsize=8.5)
    ax.set_xlabel("SHAP per sensor (cycles): > 0 = looks healthier than average")
    ax.set_title(f"Engine {s6.case_unit}: true RUL {s6.case_true}, predicted {s6.case_pred:.0f} · its sensors look too healthy", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    return img(fig, "88%")


def fig_rank_compare(rank):
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.plot([1, 14], [1, 14], color="0.6", linestyle=":", linewidth=1)
    ax.scatter(rank["eda"], rank["shap"], color="black", s=18)
    for s, r in rank.iterrows():
        ax.annotate(s, (r["eda"], r["shap"]), xytext=(4, 2), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(15, 0)
    ax.set_xticks([1, 5, 10, 14])
    ax.set_yticks([1, 5, 10, 14])
    ax.set_xlabel("rank by |correlation| (Part 1)")
    ax.set_ylabel("rank by SHAP")
    ax.set_title("1 = most important", fontsize=9.5)
    return img(fig, "100%")


def fig_schedule():
    s7 = step7()
    i = s7.T - T_GRID[0]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9))
    axes[0].hist(s7.life_tr, bins=np.arange(120, 370, 10), color="white", edgecolor="black")
    axes[0].axvline(s7.T, color="black", linestyle="--", label=f"T* = {s7.T}")
    axes[0].set_xlabel("lifetime (cycles)")
    axes[0].set_ylabel("# engines")
    axes[0].set_title("Lifetime of the 80 train engines", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[1].plot(T_GRID, s7.sched_tr["cost_rate"], color="black")
    axes[1].axhline(s7.rtf_tr, color="0.5", linestyle=":", label=f"run to failure ({s7.rtf_tr:.1f})")
    axes[1].plot(s7.T, s7.sched_tr["cost_rate"][i], "o", color="black")
    axes[1].annotate(f"T* = {s7.T}: {s7.sched_tr['cost_rate'][i]:.2f}", (s7.T, s7.sched_tr["cost_rate"][i]), xytext=(150, 8),
                     fontsize=8.5, arrowprops=dict(arrowstyle="->"))
    axes[1].set_ylim(0, 52)
    axes[1].set_xlabel("maintain every T cycles")
    axes[1].set_ylabel("cost / 1,000 cycles")
    axes[1].set_title("Fixed schedule: cost vs T", fontsize=10)
    axes[1].legend(fontsize=8, loc="center right")
    return img(fig)


def fig_boot_theta():
    s7 = step7()
    vals, counts = np.unique(s7.boot, return_counts=True)
    fig, ax = plt.subplots(figsize=(8, 1.8))
    ax.bar(vals, counts, color="0.6", edgecolor="black", width=0.8)
    ax.set_xticks(vals)
    ax.set_xlabel("θ* found on a bootstrap sample of the 80 train engines (1,000 samples)")
    ax.set_ylabel("# samples")
    ax.set_title(f"θ* is stable: 90% of samples in [{s7.boot_ci[0]:.0f}, {s7.boot_ci[1]:.0f}], never above {s7.th}", fontsize=10)
    return img(fig, "86%")


def fig_policy_bar():
    s7 = step7()
    names = s7.names[::-1]
    vals = [s7.res[n]["cost_rate"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    bars = ax.barh(names, vals, color=["white", "0.75", "0.45", "black", "white"], edgecolor="black", height=0.6)
    bars[0].set_hatch("//")
    for b, v, n in zip(bars, vals, names):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.2f}  ({s7.res[n]['n_fail']} failed)", va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.3)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_xlabel("cost per 1,000 operating cycles (planned stop 1, failure 10)")
    ax.set_title("20 validation engines; T and θ fixed on the train engines", fontsize=10)
    return img(fig)


# ================================================================ PAGES: mỗi trang = một mục notebook, theo 4 phần của project
# Thứ tự trang = thứ tự notebook. Mục lục (trang 1) và số trang tự tính từ danh sách PAGES ở cuối.
PARTS = {
    "1": "DATA EXPLORATION",
    "2": "PREDICTION MODEL · PROBLEM SETUP",
    "2.1": "PREDICTION MODEL · MACHINE LEARNING",
    "2.2": "PREDICTION MODEL · DEEP LEARNING",
    "3": "EXPLAINABILITY · SHAP",
    "4": "MAINTENANCE POLICY · COST",
}


PART_TITLES = {"1": "Data exploration", "2": "Prediction model: problem setup", "2.1": "Prediction model: machine learning",
               "2.2": "Prediction model: deep learning", "3": "Explainability (SHAP)", "4": "Maintenance policy (cost)"}


def pg(fn):
    """Số trang của một hàm trang (dùng để dẫn chiếu "see p. N" trong nội dung)."""
    return next(i for i, (_, _, f) in enumerate(PAGES, start=1) if f is fn)


# ---------------------------------------------------------------- 1. DATA EXPLORATION
def page_data():
    f = facts()
    tst, _ = load_test()
    rows = [["Train", "100", f"{f.n_rows:,}", "every engine runs until it fails → the true RUL is known at every cycle"],
            ["Test", "100", f"{len(tst):,}", "each engine is cut off before failure; true RUL given only for the last cycle"]]
    return f"""
  {head(f"Same engine model, lifetime {f.life_lo}–{f.life_hi} cycles → one fixed schedule cannot fit every engine")}
  <p class="formula">NASA C-MAPSS FD001 · one row = one engine at one cycle · 26 columns = engine id, cycle, 3 operating settings, 21 sensors</p>
  {table(["Set", "Engines", "Rows", "What it contains"], rows, cls="grid")}
  {fig_lifetime()}
  {bullets(f"Lifetime: mean {f.life_mean:.0f}, min {f.life_lo}, max {f.life_hi} cycles.",
           f"A fixed schedule must stop before the weakest engine ({f.life_lo}) → most engines are stopped while still healthy. "
           f"Part 4 puts a price on this.")}"""


def page_constant():
    cand = [f"setting_{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
    summ = pd.DataFrame({"std": train[cand].std(), "nunique": train[cand].nunique(),
                         "r": train[cand].corrwith(train["RUL"])}).sort_values(["nunique", "std"])
    reason = lambda c, r: ("drop · operating setting" if c.startswith("setting") else "drop · constant" if r["nunique"] == 1  # noqa: E731
                           else "drop · 2 values (rounding)" if c == "s6" else "keep")
    rows = [[c, f"{r['std']:.4f}", f"{int(r['nunique']):,}", "—" if pd.isna(r["r"]) or r["nunique"] == 1 else f"{r['r']:+.2f}", reason(c, r)]
            for c, r in summ.iterrows()]
    half = (len(rows) + 1) // 2
    hdr = ["Column", "std", "nunique", "r with RUL", "Decision"]
    s6 = train["s6"].value_counts()
    return f"""
  {head("No missing values; 10 of 24 candidate columns carry no information → keep 14 sensors")}
  <div class="two">{table(hdr, rows[:half], cls="grid num small")}{table(hdr, rows[half:], cls="grid num small")}</div>
  {bullets(f"<b>0 missing values</b> in {len(train):,} × 26 (simulated data; real plant data is rarely this clean).",
           "Do not judge by std alone: it depends on the unit. s8 has std 0.07 but 53 values and r = −0.56. Look at nunique and correlation too.",
           f"s6 is 21.61 in {s6.iloc[0]:,} rows and 21.60 in {s6.iloc[1]:,} → rounding, not a signal. "
           "FD001 has one operating condition → the 3 settings are noise.")}"""


def page_by_cycle():
    return f"""
  {head("Sensors drift up or down late in life, but every reading is noisy and every engine ends elsewhere")}
  {fig_sensors_by_cycle()}
  {bullets("Most sensors are flat for a while, then rise (s2, s3, s4, s11, s15, s17) or fall (s7, s12, s20, s21) until failure.",
           "Hard to compare engines on a cycle axis: each fails at a different cycle (×) → next page aligns them at the failure point.")}"""


def page_aligned():
    return f"""
  {head(f"Aligned at failure: flat while healthy, bending in the last ~{RUL_CAP} cycles")}
  {fig_aligned()}
  {fig_smoothing()}
  {bullets(f"While healthy, the sensors cannot tell RUL 250 from RUL 150 → basis for capping the label at {RUL_CAP} (Part 2).",
           "s9 and s14 (core speed): wide grey band, each engine moves its own way → weaker common trend.",
           "Noise hides the trend; a rolling mean removes it but reacts later (window 20 vs 5) → the idea behind the features in Part 2.1.")}"""


def page_corr():
    corr = train[SENSORS].corr()
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(SENSORS) for b in SENSORS[i + 1:] if abs(corr.loc[a, b]) > 0.8]
    pairs = sorted(pairs, key=lambda p: -abs(p[2]))
    rows = [[a, b, f"{r:+.3f}"] for a, b, r in pairs]
    return f"""
  {head("Many sensors carry the same information: s9 and s14 correlate at 0.96")}
  {fig_corr_heatmap()}
  <div class="two"><div>{table(["Sensor A", "Sensor B", "r"], rows, cls="grid num small")}</div>
  <div>{bullets("|r| &gt; 0.8 in 7 pairs: the sensors react to the same wear → <b>multicollinearity</b>.",
                "Linear models: unstable, opposite-sign coefficients (checked in Part 2.1). Trees: one of the pair is enough, importance gets split (Part 3).",
                "<b>Decision: keep all 14</b>. Only 14 sensors; Ridge and trees both handle it.")}</div></div>"""


def page_corr_rul():
    drops = [["Drop", "setting_1, setting_2, setting_3", "Operating condition; FD001 has only one → noise"],
             ["Drop", "s1, s5, s10, s16, s18, s19", "Never change"],
             ["Drop", "s6", "Two values, rounding"],
             ["<b>Keep</b>", "s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21", "Trend with wear"]]
    return f"""
  {head("Strongest single sensors: s11, s4, s12 (|r| ≈ 0.7); weakest: s9, s14")}
  {fig_corr_rul()}
  {bullets("Physics: a worn high-pressure compressor runs hotter and must compress harder → temperatures and pressure rise, s12 / s20 / s21 fall.",
           "Pearson measures straight lines only; the real shape is \"flat, then bend\" → a rough ranking. Part 3 compares it with what the model uses.")}
  <h3>Final sensor list (used by every later step)</h3>
  {table(["", "Columns", "Reason"], drops, cls="grid")}"""


# ---------------------------------------------------------------- 2. PREDICTION MODEL · SETUP
def page_label():
    f = facts()
    d1 = train[train["unit"] == 1][["cycle", "RUL", "RUL_capped"]].iloc[[0, 1, 2, -3, -2, -1]]
    rows = [[int(r.cycle), int(r.RUL), int(r.RUL_capped)] for r in d1.itertuples()]
    return f"""
  {head(f"Label: RUL = last cycle − current cycle, capped at {RUL_CAP}")}
  <div class="two"><div>{table(["Engine 1 · cycle", "RUL", f"RUL capped at {RUL_CAP}"], rows, cls="grid num small")}</div>
  <div>{bullets("Engine 1 fails at cycle 192: cycle 1 → RUL 191, last cycle → 0. Label checked.",
                f"Cap: RUL above {RUL_CAP} becomes {RUL_CAP}. {f.capped_share:.1%} of rows are capped.")}</div></div>
  {fig_cap()}
  {bullets(f"Why: Part 1 showed the sensors are flat while healthy. Without the cap the model is asked to tell RUL 300 from 200 with no signal for it.",
           f"Price: a model trained on capped labels never predicts above {RUL_CAP}. On the test set that is an early (safe) error.")}"""


def page_split():
    f = facts()
    tu, vu = load_split()
    return f"""
  {head(f"Split by engine: a random split looks {f.leak30:.1f}× better than reality")}
  {fig_split_schematic()}
  {fig_leak_bar()}
  {bullets(f"80 train / 20 validation engines (GroupShuffleSplit, random_state 42): {len(train[train['unit'].isin(tu)]):,} / {len(train[train['unit'].isin(vu)]):,} rows.",
           "Random rows: cycle t in validation, the nearly identical t ± 1 in train → the model recognises the engine instead of reading wear.",
           f"Raw sensors show no gap ({f.leak1:.1f}×), so a quick check says \"random is fine\". Smoothed features carry each engine's fingerprint → {f.leak30:.1f}×.")}
  {fig_test_rul()}"""


def page_metric():
    f = facts()
    defs = [["<b>MAE</b>", "How many cycles off, on average. Easiest to explain."],
            ["<b>RMSE</b>", "Squares each error before averaging → big misses weigh more."],
            ["<b>NASA score</b>", "Exponential and asymmetric: predicting too late (machine fails first) costs more than too early."]]
    return f"""
  {head(f"Metrics punish late predictions; the baseline \"always predict the mean\" scores RMSE {f.v_mean:.1f}")}
  {table(["Metric", "Question it answers"], defs, cls="grid")}
  {fig_nasa()}
  {bullets(f"Same 20-cycle error: early costs {f.early20:.1f}, late costs <b>{f.late20:.1f}</b>. Late = the machine fails before maintenance.",
           f"Baseline: predict the train mean ({train[train['unit'].isin(load_split()[0])]['RUL_capped'].mean():.0f}) for every row, no sensors → "
           f"validation RMSE {f.v_mean:.1f}, MAE {step3_results()[0].loc['Predict mean', 'MAE']:.1f}. Every model must beat this.",
           "Test set: one prediction per engine at its last cycle, true RUL not capped, scored once at the very end.")}"""


# ---------------------------------------------------------------- 2.1 MACHINE LEARNING
def page_features():
    f = facts()
    return f"""
  {head("Rolling-window features: level, volatility and speed of wear over the last 10 and 30 cycles")}
  <p class="formula">14 sensors × window {{10, 30}} × <b>mean</b> (level) · <b>std</b> (volatility) · <b>slope</b> (speed of wear) = 84 features</p>
  {fig_features()}
  {bullets(f"One reading's noise (σ ≈ {f.noise:.2f}) is as large as ~{f.wear_cycles:.0f} cycles of wear → averaging N cycles cuts it by √N.",
           "slope ≈ 0 while healthy, rises near failure: the engine is not only worn but wearing faster. std shows no clear trend.",
           "Past cycles of the same engine only (groupby engine) → no leakage. Fast slope via rolling sums, checked against np.polyfit.")}"""


def page_linear():
    df, feats, tr, va, tu, vu = step3_data()
    res3, _, pipes = step3_results()
    exp, *_ = step3_scaling_and_ridge()
    y_tr, y_va = tr["RUL_capped"], va["RUL_capped"]
    p = pipes["roll"].predict(va[feats])
    out = int(((p < 0) | (p > RUL_CAP)).sum())
    rows = [["Linear Regression · 14 raw sensors", f"{rmse(y_tr, clip_rul(pipes['raw'].predict(tr[SENSORS]))):.1f}", f"{res3.iloc[1].RMSE:.1f}"],
            ["Linear Regression · 84 window features", f"{rmse(y_tr, clip_rul(pipes['roll'].predict(tr[feats]))):.1f}", f"<b>{res3.iloc[2].RMSE:.1f}</b>"]]
    own_ok, own_bad, true_m, ok_m, bad_m = exp["own"]
    scale = [["Linear Regression: with vs without scaling", f"{exp['lr'][0]:.1f}", f"{exp['lr'][1]:.1f}"],
             [f"Ridge α={RIDGE_ALPHA}: with vs without scaling", f"{exp['ridge'][0]:.1f}", f"{exp['ridge'][1]:.1f}"],
             ["Engines near failure: scaled with <i>train</i> stats vs their <i>own</i> stats", f"{own_ok:.1f}", f"<b>{own_bad:.1f}</b>"]]
    raw = clip_rul(pipes["raw"].predict(va[SENSORS]))
    roll = clip_rul(p)
    return f"""
  {head(f"Same Linear Regression: window features cut the error {res3.iloc[1].RMSE:.1f} → {res3.iloc[2].RMSE:.1f}")}
  <div class="two"><div><h3>3.4 Scaling inside a Pipeline (validation RMSE)</h3>{table(["Experiment", "Right", "Wrong"], scale, cls="grid num small")}</div>
  <div><h3>3.5 Linear Regression</h3>{table(["Features", "Train RMSE", "Val RMSE"], rows, cls="grid num small")}</div></div>
  {fig_engines([("14 raw sensors", raw, "0.7", 1.0, "-"), ("84 window features", roll, "black", 1.3, "-")],
               "Same model, two feature sets")}
  {bullets(f"Scaler mean/std learned on train only. Done wrong: engines with true RUL ≈ {true_m:.0f} predicted ≈ <b>{bad_m:.0f}</b>, no error raised. The Pipeline prevents it.",
           f"Train ≈ validation → not overfitting but <b>underfitting</b>. {out} / {len(p):,} predictions fell outside [0, {RUL_CAP}]; clipping: {rmse(y_va, p):.1f} → {rmse(y_va, roll):.1f}.",
           "Window features follow the trend better, but not on every engine (engine 5) → judge on all 20 engines, not one.")}"""


def page_ridge():
    exp, alphas, sweep, coefs, runs = step3_scaling_and_ridge()
    fig, ax = plt.subplots(figsize=(8, 2.4))
    ax.semilogx(alphas, sweep, "o-", color="black")
    for a, s in zip(alphas, sweep):
        ax.text(a, s + 0.25, f"{s:.2f}", ha="center", fontsize=8)
    ax.axhspan(min(sweep), min(sweep) * 1.02, color="0.85", label="within 2% of the best")
    ax.axvline(RIDGE_ALPHA, color="black", linestyle=":", linewidth=1)
    ax.text(RIDGE_ALPHA * 1.15, max(sweep) * 0.97, f"chosen α = {RIDGE_ALPHA}\n(largest α within 2%)", fontsize=8, va="top")
    ax.set_ylim(min(sweep) - 0.5, max(sweep) + 1)
    ax.set_xlabel("α (log scale)")
    ax.set_ylabel("val RMSE")
    ax.set_title("Choosing Ridge α on validation", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    img_alpha = img(fig, "90%")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.6), sharey=True)
    for ax, (name, C) in zip(axes, runs.items()):
        ax.boxplot([C[c] for c in coefs], tick_labels=[c.replace("_", "\n") for c in coefs], widths=0.55,
                   medianprops={"color": "black", "linewidth": 1.5})
        ax.axhline(0, color="0.5", linewidth=0.8)
        ax.set_title(f"{name} · std of s9_mean30: {C['s9_mean30'].std():.1f}", fontsize=9.5)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("coefficient\n(standardized)")
    fig.suptitle("Coefficients over 20 bootstrap re-trainings: taller box = less stable", fontsize=10)
    return f"""
  {head("Ridge does not improve the score, but makes the coefficients stable")}
  <p class="formula">Ridge loss = Σ (y − ŷ)² + α · Σ w²   (α = 0 → Linear Regression; larger α → smaller, more even weights)</p>
  {img_alpha}
  {img(fig)}
  {bullets(f"No gain in RMSE: Ridge fights overfitting, and this model underfits. α = {RIDGE_ALPHA} chosen as the simplest model within 2% of the best.",
           "Linear Regression: s9 / s14 coefficients jump and change sign between re-trainings (the multicollinearity from Part 1). Ridge: small, stable → readable.",
           "Same score does not mean same model: a stable model is safer to explain and deploy.")}"""


def page_linear_where():
    df, feats, tr, va, tu, vu = step3_data()
    _, _, pipes = step3_results()
    f = facts()
    return f"""
  {head(f"Where does the linear model fail? ~{f.lin_late:.0f} cycles LATE exactly where stop decisions are made")}
  {fig_err_bin_linear()}
  {fig_engines([(f"Ridge α={RIDGE_ALPHA}", clip_rul(pipes["ridge"].predict(va[feats])), "0.45", 1.2, "-")], "Ridge prediction over time")}
  {bullets("One RMSE number hides where the error is. Healthy engines (RUL ≥ 100): predicted ~10 cycles too low → early, safe.",
           "True RUL 26–75: predicted ~15 cycles too high → late, the dangerous side.",
           "The prediction follows the shape but cannot make the bend at 125 → next page shows why.")}"""


def page_underfit():
    return f"""
  {head("Underfitting, seen: one fixed slope cannot fit a curve, so more data will not help")}
  {fig_underfit()}
  {bullets("A: the line sits below the true pattern at first (early), above it later (late). B: the same tilt on all 20 validation engines. C: on one engine.",
           "The limit is the model's form, not the amount of data → I need a model that can bend: trees.")}"""


def leaf_rules(tree, feats):
    """Đi hết cây sklearn: trả về [(điều kiện trên đường đi, value của leaf, số dòng)] cho mọi leaf."""
    t = tree.tree_
    out = []

    def walk(node, conds):
        if t.children_left[node] == -1:   # -1: không có con → node là leaf
            out.append((conds, float(t.value[node][0][0]), int(t.n_node_samples[node])))
            return
        f, thr = feats[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], {**conds, (f, "≤"): thr})    # nhánh trái: feature ≤ threshold
        walk(t.children_right[node], {**conds, (f, ">"): thr})   # nhánh phải: feature > threshold
    walk(0, {})
    return out


def page_tree():
    df, feats, tr, va, tu, vu = step3_data()
    small, *_ = step4_trees()
    f = facts()
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    plot_tree(small, feature_names=feats, filled=False, impurity=False, precision=1, fontsize=7, ax=ax)
    ax.set_title("Decision tree, max_depth = 3 (each box: question · rows · value = mean RUL)", fontsize=10)
    img_tree = img(fig)
    t = small.tree_
    root_f, root_thr = feats[t.feature[0]], t.threshold[0]
    v_left, v_right = t.value[t.children_left[0]][0][0], t.value[t.children_right[0]][0][0]
    conds, v_min, _ = min(leaf_rules(small, feats), key=lambda r: r[1])
    rule = " and ".join(f"{c} {s} {thr:.1f}" for (c, s), thr in conds.items())
    fig, ax = plt.subplots(figsize=(8, 2.5))
    d = va[va["unit"] == vu[0]]
    p = small.predict(d[feats])
    ax.plot(d["cycle"], d["RUL_capped"], color="0.72", linewidth=4.5, label="true RUL")
    ax.step(d["cycle"], p, where="mid", color="black", linewidth=1.2, label=f"tree, depth 3 (RMSE on this engine {rmse(d['RUL_capped'], p):.1f})")
    ax.set_xlabel("cycle")
    ax.set_ylabel("RUL")
    ax.set_title(f"Validation engine {vu[0]}: only {small.get_n_leaves()} possible answers → a staircase", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    return f"""
  {head(f"A decision tree learns \"if–then\" rules by itself, but depth 3 is too simple (val {f.small_va:.1f})")}
  {img_tree}
  {bullets("At each node: try every feature × threshold, keep the question whose two groups have the most uniform RUL (lowest MSE). A leaf predicts the mean RUL of its rows.",
           f"First question <span class='mono'>{root_f} ≤ {root_thr:.1f}</span>: mean RUL {v_left:.0f} (healthy) vs {v_right:.0f} (wearing).",
           f"Lowest leaf (RUL ≈ {v_min:.0f}): <span class='mono'>{rule}</span>: \"high <i>and</i> rising\", an interaction a line cannot learn. No scaling needed.")}
  {img(fig, "92%")}"""


def page_overfit():
    df, feats, tr, va, tu, vu = step3_data()
    res3, _, pipes = step3_results()
    small, deep, curve, best_d, best_tree = step4_trees()
    f = facts()
    y_tr = tr["RUL_capped"]
    rows = [["Depth · leaves", f"<b>{deep.get_depth()}</b> · <b>{deep.get_n_leaves():,}</b>", f"{best_d} · {best_tree.get_n_leaves()}"],
            ["Train rows per leaf", f"≈ <b>{f.rows_per_leaf:.1f}</b>", f"≈ {len(tr) / best_tree.get_n_leaves():.0f}"],
            ["Train RMSE", f"<b>{f.deep_tr:.1f}</b>", f"{curve.loc[best_d, 'train']:.1f}"],
            ["Validation RMSE", f"<b>{f.deep_va:.1f}</b>", f"{f.best_d_va:.1f}"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.5), sharey=True)
    for ax, d, title in [(axes[0], tr[tr["unit"] == tu[0]], f"engine {tu[0]}: TRAIN (seen)"),
                         (axes[1], va[va["unit"] == vu[0]], f"engine {vu[0]}: VALIDATION (never seen)")]:
        p = deep.predict(d[feats])
        ax.plot(d["cycle"], d["RUL_capped"], color="0.72", linewidth=4.5, label="true RUL")
        ax.plot(d["cycle"], p, color="black", linewidth=0.9, label=f"unlimited tree (RMSE {rmse(d['RUL_capped'], p):.1f})")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("cycle", fontsize=9)
        ax.legend(fontsize=7.5, loc="lower left")
    axes[0].set_ylabel("RUL")
    return f"""
  {head(f"No depth limit: train {f.deep_tr:.1f}, validation {f.deep_va:.1f} → it memorised the data (overfitting)")}
  <div class="two"><div>{table(["", "No depth limit", f"max_depth = {best_d}"], rows, cls="grid num small")}</div>
  <div>{bullets(f"{len(tr):,} rows in {deep.get_n_leaves():,} leaves → a prediction comes from 1–2 training rows, noise included.",
                f"Best single tree: depth {best_d}, val {f.best_d_va:.1f}, still worse than Ridge ({f.v_ridge:.1f}).")}</div></div>
  {img(fig)}
  {fig_depth_curve()}
  {bullets("U-shape = bias–variance trade-off. One tree has too much variance → combine many trees.")}"""


def page_ensembles():
    f = facts()
    rows = [["How trees combine", "Average of <b>independent</b> deep trees (bootstrap rows + random features)",
             "Trees in <b>sequence</b>: each small tree learns the remaining error"],
            ["Mainly reduces", "Variance", "Bias"],
            ["More trees", "Never overfits more, only slower", "<b>Can overfit</b> → tune trees and learning rate together"]]
    return f"""
  {head(f"Many trees win: Random Forest {f.rf200:.1f}, Gradient Boosting {f.gb05:.1f}")}
  {fig_ensembles()}
  {table(["", "Random Forest · bagging", "Gradient Boosting · boosting"], rows, cls="grid small")}
  {bullets(f"Random Forest: one tree ≈ {f.rf_single:.1f} → 200 trees <b>{f.rf200:.1f}</b>; their random errors cancel. Train RMSE stays low (memorises) but validation is what counts.",
           f"Gradient Boosting: learning rate 0.3 is best after {f.gb03_at} trees ({f.gb03:.1f}) and gets worse after ({f.gb03_end:.1f} at 600). "
           f"0.05 → <b>{f.gb05:.1f}</b>; 0.01 learns too slowly in 600 trees.")}"""


def page_cv():
    f = facts()
    cvr, best = step4_search()
    top = cvr.head(8)
    rows = [[i + 1, f"{r.learning_rate:.3f}", int(r.max_iter), "none" if pd.isna(r.max_depth) else int(r.max_depth),
             int(r.min_samples_leaf), f"{r.train_rmse:.1f}", f"<b>{r.cv_rmse:.2f}</b>" if i == 0 else f"{r.cv_rmse:.2f}"]
            for i, r in enumerate(top.itertuples())]
    return f"""
  {head(f"Cross-validation must also split by engine; tuning then adds only {f.gain:.2f}")}
  {fig_cv_bar()}
  {fig_search()}
  {table(["Rank", "learning_rate", "trees", "max_depth", "min_samples_leaf", "Train RMSE", "CV RMSE"], rows, cls="grid num small")}
  {bullets(f"Same model: KFold by row {f.kf:.1f}, GroupKFold by engine <b>{f.gk:.1f}</b> (folds {f.gk_lo:.1f}–{f.gk_hi:.1f}) → the leak from the split page hides in ordinary CV too.",
           f"RandomizedSearchCV, 30 combos × 5 engine folds: best {f.cv_best:.2f}, worst {f.cv_worst:.2f}; hand config {f.gk:.2f} → gain below the fold noise ({f.gk_std:.2f}).",
           "Parameters (split thresholds, leaf values) are learned in fit; hyperparameters (learning rate, trees, depth) are chosen before fit, here by CV.")}"""


def page_val():
    f = facts()
    val = step4_val_table()
    rows = [[n, f"{r.RMSE:.1f}", f"{r.MAE:.1f}", f"{r.NASA:.2f}"] for n, r in val.iterrows()]
    df, feats, tr, va, tu, vu = step3_data()
    _, _, pipes = step3_results()
    tuned, by_bin, *_ = step4_final()
    return f"""
  {head(f"Validation: Gradient Boosting {f.val_gb:.1f} < Random Forest {f.val_rf:.1f} < Ridge {f.v_ridge:.1f}, and far less late near failure")}
  {table(["Model (validation, 20 engines)", "RMSE", "MAE", "NASA / row"], rows, cls="grid num small", bold_row=len(rows) - 1)}
  {fig_bin_pair(by_bin, ["Linear model (Ridge)", "Gradient Boosting"], "Mean error by true RUL: above 0 = LATE (dangerous)")}
  {fig_engines([("Ridge", clip_rul(pipes["ridge"].predict(va[feats])), "0.65", 1.1, "-"),
                ("Gradient Boosting", clip_rul(tuned.predict(va[feats])), "black", 1.1, "-")], "Ridge vs Gradient Boosting", height=2.3)}
  {bullets(f"Decision zone (true RUL 26–50): late error {f.late_ridge:+.0f} → <b>{f.late_gb:+.0f}</b> cycles. True RUL 51–100 is still ~{f.mid_gb:.0f} late: wear has just started.",
           "Hand vs tuned GB differ by noise; the tuned one is final because CV chose it, so validation stays an independent check.")}"""


def page_test():
    f = facts()
    _, _, test_tbl, te, p_test, _ = step4_final()
    rows = [[n, f"{r.RMSE:.1f}", f"{r.MAE:.1f}", f"{r.NASA:,.0f}"] for n, r in test_tbl.iterrows()]
    d = p_test - te["RUL_true"].values
    late = te.assign(pred=p_test, err=d).nlargest(5, "err")
    lrows = [[int(r.unit), int(r.RUL_true), f"{r.pred:.0f}", f"<b>{r.err:+.0f}</b>"] for r in late.itertuples()]
    return f"""
  {head(f"Test set, scored once: RMSE {f.t_ridge.RMSE:.1f} → {f.t_gb.RMSE:.1f}, NASA score {f.t_ridge.NASA:.0f} → {f.t_gb.NASA:.0f}",
        "Final model retrained on all 100 training engines. One prediction per test engine (its last cycle); true RUL not capped; NASA = sum over 100 engines.")}
  {table(["Model (test, 100 engines)", "RMSE", "MAE", "NASA score"], rows, cls="grid num", bold_row=2)}
  {fig_test()}
  <div class="two"><div>{table(["Most late engine", "True RUL", "Predicted", "Error"], lrows, cls="grid num small")}</div>
  <div>{bullets(f"Test {f.t_gb.RMSE:.1f} ≈ CV {f.gk:.1f} → the engine-split CV was an honest estimate. {f.within10} / 100 engines within ±10 cycles.",
                f"Risk: {int((d > 0).sum())} engines late, {f.late20_n} by more than 20 cycles. {f.over_cap} engines have true RUL &gt; {RUL_CAP} (cap → early, safe).",
                "Part 2.2: can a deep model do better? Part 3: why is engine 67 so late?")}</div></div>"""


# ---------------------------------------------------------------- 2.2 DEEP LEARNING
def page_gd():
    runs, w_exact, b_exact = gd_toy()
    rows = [[lr, f"{h[0]:.1f}", f"{h[-1]:,.1f}", f"{w:+.3f}", note] for (lr, (h, w, b)), note in
            zip(runs.items(), ["diverges", "solved in 1 step (special case)", "converges in ~25 steps", "too slow"])]
    return f"""
  {head("How a neural network learns: forward → loss → backward → update, repeated")}
  <p class="formula">1 forward: ŷ = model(x) · 2 loss: MSE · 3 backward: loss.backward() gives ∂loss/∂w (autograd) · 4 update: w ← w − lr × gradient</p>
  {bullets("Autograd check by hand: loss = (2w − 4)², w = 3 → gradient 8 (positive → decrease w toward 2). PyTorch returns 8.")}
  {fig_lr_toy()}
  {table(["learning rate", "RMSE at start", "after 40 steps", "w", ""], rows, cls="grid num small")}
  {bullets(f"Smallest possible model RUL ≈ w·s11 + b, written by hand. When it converges it finds w = {w_exact:+.3f}, exactly np.polyfit: the same linear regression, solved step by step.",
           "A network has no closed-form solution, so this loop is the only way to train it. Too large a learning rate diverges, too small never arrives.")}"""


def page_lstm_input():
    s5 = step5()
    fit_units, es_units = lstm_units()
    setup = [["Data", f"{len(fit_units)} fit engines (weights + scaler) · {len(es_units)} early-stopping engines · 20 validation engines (same as Part 2.1)"],
             ["Input", f"Last {s5.window} cycles × 14 raw sensors, standardized. Cycles 1–{s5.window - 1}: first cycle repeated (padding) → every row gets a prediction."],
             ["Batches", "256 sequences per batch, shuffled → 57 updates per epoch"],
             ["Model", f"1 LSTM layer, {s5.hidden} hidden units → hidden state of the last cycle → dropout 0.2 → linear → RUL. "
                       f"{s5.n_params:,} weights = 4 × 32 × (14 + 32 + 2) + 33."],
             ["Training", "Adam, learning rate 0.001, MSE loss, label ÷ 125. About 15 s on a CPU."]]
    return f"""
  {head("LSTM reads the raw sequence and must learn the features itself")}
  {table(["", "Setting"], setup, cls="grid small")}
  {fig_sequence()}
  {bullets("Healthy: grey noise around 0. Near failure: clear horizontal bands (temperatures high, s7 / s12 / s20 / s21 low), some darkening left → right (a trend inside the window).",
           "The trees got this from hand-made mean and slope. The LSTM keeps a cell state updated by addition and 3 gates (forget, input, output) → the gradient survives 30 steps.")}"""


def page_lstm_train():
    c = step5_compare()
    s5 = step5()
    rows = [[f"seed {s}", f"{v:.2f}"] for s, v in zip(s5.seeds, s5.v_seed)] + [["<b>ensemble of 3 seeds</b>", f"<b>{s5.v_ens:.2f}</b>"]]
    return f"""
  {head(f"Early stopping at epoch {c.best_epoch}; three seeds give {s5.v_seed.min():.2f}–{s5.v_seed.max():.2f}, the ensemble {s5.v_ens:.2f}")}
  {fig_learning_curve()}
  <div class="two"><div>{table(["LSTM, validation", "RMSE"], rows, cls="grid num small")}</div>
  <div>{bullets("Both curves fall until epoch 15; after that the early-stopping RMSE stops improving → keep epoch 15 (stopping like max_depth for trees).",
                "Train ≈ early-stopping RMSE: small model + dropout cannot memorise (unlike Random Forest: train 2.4).",
                "Same settings, only the seed changes → a different model. The ensemble (average) was chosen <i>before</i> looking at the scores.")}</div></div>"""


def page_lstm_val():
    c = step5_compare()
    df, feats, tr, va, tu, vu = step3_data()
    v = c.va
    assert (v["unit"].to_numpy() == va["unit"].to_numpy()).all() and (v["cycle"].to_numpy() == va["cycle"].to_numpy()).all()
    return f"""
  {head(f"On the same 20 engines: LSTM {c.ens_rmse:.2f} vs Gradient Boosting {c.gb_rmse:.2f}, similar error pattern")}
  {fig_bin_pair(c.bins, ["Gradient Boosting", "LSTM ensemble"], "Mean error by true RUL: above 0 = LATE")}
  {fig_engines([("Gradient Boosting", v["gb"].to_numpy(), "0.65", 1.1, "-"), ("LSTM ensemble", v["lstm"].to_numpy(), "black", 1.2, "-")],
               "Gradient Boosting vs LSTM", height=2.4)}
  {bullets("Same weak spot for both: late by ~8 cycles at true RUL 51–100, where wear has just started.",
           f"LSTM is smoother: mean jump between consecutive cycles {c.jump_lstm:.2f} vs {c.jump_gb:.2f} cycles.",
           "Small handicap: LSTM trained on 70 engines (10 for early stopping), GB on 80. On the test both use all 100.")}"""


def page_lstm_test():
    f, s5 = facts(), step5()
    rows = [["Input", "Hand-made features (84)", "Raw sequence (30 × 14)"],
            ["Test RMSE", f"<b>{f.t_gb.RMSE:.1f}</b>", f"{s5.t_ens:.1f} (seeds {s5.t_seed.min():.1f}–{s5.t_seed.max():.1f})"],
            ["Same result every run", "Yes", "No → report several seeds"],
            ["Explain", "Exact SHAP in seconds", "Approximate, slow"],
            ["Pays off with", "Small, tabular data like this", "Much more data, raw high-frequency signals, images"]]
    return f"""
  {head(f"Test: LSTM {s5.t_ens:.1f} vs Gradient Boosting {f.t_gb.RMSE:.1f}; both miss the same engines")}
  {fig_lstm_seeds()}
  {fig_lstm_vs_gb()}
  {table(["", "Gradient Boosting", "LSTM"], rows, cls="grid small")}
  {bullets(f"Error correlation {s5.corr:.2f}; late by &gt; 20 cycles: {s5.late20_gb} vs {s5.late20_lstm} engines → the limit is the sensor data, not the model. "
           "<b>Decision: keep Gradient Boosting.</b>")}"""


# ---------------------------------------------------------------- 3. EXPLAINABILITY
def page_perm():
    pi = perm_features()
    return f"""
  {head(f"Permutation importance: shuffle one feature, see how much worse the model gets; {pi.index[0]} leads")}
  <p class="formula">importance = RMSE after shuffling the feature − original RMSE (validation, model trained on 80 engines, 5 shuffles)</p>
  {fig_perm_features()}
  {bullets(f"Few features matter: {(pi['mean'] < 0.1).sum()} of 84 add less than 0.1 cycle. Top 10: mostly <b>mean10</b> (level) plus a few <b>slope30</b> (trend); no std.",
           f"Surprise: {pi.index[0].split('_')[0]} was one of the two weakest sensors by correlation in Part 1 → explained on the next pages.",
           "Measured on validation, not train: on train a feature can look useful only for memorising noise.")}"""


def page_group_perm():
    s6 = step6()
    d = s6.drop
    full = d["none"]
    perm = {"s9": s6.gpi["s9"], "s14": s6.gpi["s14"], "s9 + s14": s6.gpi["s9+s14"], "s4": s6.gpi["s4"], "s11": s6.gpi["s11"]}
    rows = [["none (all 14)" if k == "none" else k, f"{v:.2f}", "—" if k == "none" else f"{v - full:+.2f}", f"{perm[k]:.2f}" if k in perm else "—"]
            for k, v in d.items()]
    return f"""
  {head("Correlated sensors split the importance; removing one sensor costs little, removing s9 + s14 costs 1.4")}
  {fig_group_perm()}
  <h3>Drop-column: remove the sensor, retrain, cross-validate by engine (80 engines)</h3>
  {table(["Sensors removed", "CV RMSE", "Change", "Permutation (shuffle group)"], rows, cls="grid num small")}
  {bullets("Single-feature shuffling underestimates a sensor: its other 5 features stand in. Shuffle the whole group.",
           "Permutation asks \"how much does <i>this</i> model need it?\"; drop-column asks \"what information does nobody else have?\". "
           "One sensor: ≤ 0.24 (below fold noise ~0.7). The core-speed pair s9 + s14: <b>+1.44</b>.",
           "In practice: losing any one temperature / pressure sensor is fine after retraining; losing both speed sensors is not.")}"""


def page_shap_summary():
    s6 = step6()
    return f"""
  {head("SHAP splits each prediction into exact per-feature parts; temperatures high → RUL down")}
  <p class="formula">prediction = base value ({s6.base:.2f}, the mean RUL) + Σ SHAP of 84 features   (checked: max error {s6.add_err:.0e})</p>
  {fig_beeswarm()}
  {bullets("Read: dark dots (high value) on the left (negative SHAP) for s4, s2, s15, s3 → hot means less life left. s21 the other way. Same directions as Part 1.",
           "Asymmetric: a failing sensor pulls down up to −25 cycles; a healthy one pushes up only ~+5.",
           f"Top 10 features carry {s6.top10:.0%} of all |SHAP|; {s6.n_unused} features (slope10 of s4, s8, s20) are never used: 10 cycles is too noisy for a slope.")}"""


def page_shap_sensor():
    s6 = step6()
    top = list(s6.imp.index[:5])
    return f"""
  {head(f"Two different methods, the same top sensors: {', '.join(top)} (rank agreement {s6.spear:.2f})")}
  <p class="formula">SHAP per sensor = sum of its 6 features' SHAP (valid because SHAP adds up) · permutation per sensor = shuffle its 6 features together</p>
  {fig_sensor_importance()}
  {bullets("SHAP: how far the prediction moves (no labels needed). Permutation: how much the error grows (needs labels).",
           "Biggest difference: s9, rank 1 by permutation, 4 by SHAP. Shuffling s9 alone creates rows where s9 and s14 contradict, which never happen → inflated.",
           "Physics: FD001 simulates high-pressure compressor wear; the model relies on exactly its temperatures (s2, s3, s4), pressure (s11) and bypass ratio (s15).")}"""


def page_dependence():
    return f"""
  {head("Dependence plot: the relation is a threshold, not a line")}
  {fig_dependence_pair()}
  {bullets("s4_mean10: flat (+3 to +5) while healthy, a jump down at ~1412.5, then down to −15. The jump is exactly the first question of the depth-3 tree (Part 2.1).",
           "s2_mean10: same shape: flat, then a steep drop between 642.75 and 642.9.",
           "This is \"flat, then bend\" from Part 1 and the reason the linear model underfit. Vertical spread at one x = interactions with other sensors.")}"""


def page_local():
    s6 = step6()
    return f"""
  {head(f"One alarm explained: engine {s6.unit}, true RUL 20, predicted {s6.local_pred:.0f}, because several sensors agree")}
  {fig_shap_local()}
  {fig_shap_over_time()}
  {bullets(f"Start at the average engine ({s6.base:.0f}); s9, s2, s4, s15 each pull down ~8–13 cycles. No single sensor decides → one faulty sensor cannot trigger an alarm alone.",
           "Over time: healthy → all contributions positive. Core speed (s9) drops first (from ~cycle 130), temperatures confirm later → the prediction falls a bit before the true RUL (early, safe).",
           "This chart can sit next to an alarm on the dashboard: not only \"14 cycles left\" but why, and since when.")}"""


def page_case67():
    s6 = step6()
    rows = [[f"{s}_mean10", f"{s6.case_sv[s]:+.1f}", f"{s6.typical[s]:+.1f}", f"{s6.pct[s]:.0f}"] for s in ["s9", "s11", "s15", "s2"]]
    return f"""
  {head(f"Worst late test engine {s6.case_unit}: the model's logic is fine, the sensors do not show the wear yet")}
  {fig_case67()}
  {table(["Feature", f"SHAP, engine {s6.case_unit}", "SHAP, typical", "Raw value percentile among same-RUL rows"], rows, cls="grid num small")}
  {bullets(f"Sum of SHAP {s6.case_sum:+.1f} vs {s6.typical_sum:+.1f} for a typical engine with the same RUL: most of the {s6.case_pred - s6.case_true:.0f}-cycle error.",
           "Raw data, no model: its temperatures and pressure are lower than &gt;90% of engines with the same RUL → it really looks healthier.",
           "Confirms Part 2.2 (GB and LSTM late on the same engines): a better model cannot fix this → the stop rule needs a safety margin, priced in Part 4.")}"""


def page_eda_vs_shap():
    s6 = step6()
    eda = train[SENSORS].corrwith(train["RUL"])
    perm = s6.imp["perm"]
    rank = pd.DataFrame({"r": eda, "eda": eda.abs().rank(ascending=False).astype(int),
                         "shap": s6.imp["shap"].rank(ascending=False).astype(int),
                         "perm": perm.rank(ascending=False).astype(int)}).sort_values("shap")
    rows = [[s, f"{r.r:+.2f}", int(r.eda), int(r.shap), int(r.perm)] for s, r in rank.iterrows()]
    return f"""
  {head(f"Correlation (Part 1) and the model rank sensors differently: Spearman only {s6.spear_eda:.2f}")}
  <div class="two"><div>{table(["Sensor", "r with RUL", "Rank EDA", "Rank SHAP", "Rank permutation"], rows, cls="grid num small")}</div>
  <div>{fig_rank_compare(rank)}</div></div>
  {bullets("Agree: s4, s15, s11, s21 are top 6 in both, and every direction matches the physics.",
           "s9 (13th → 4th), s14 (14th → 8th): weak alone, but they add information the temperatures do not have (drop-column +1.44).",
           "s7 (4th → 14th), s12 (3rd → 9th): strong alone but redundant with s11 / s4; which one a tree uses is partly chance. "
           "Lesson: always say <i>how</i> importance was measured.")}"""


# ---------------------------------------------------------------- 4. MAINTENANCE POLICY
def page_cost():
    s7 = step7()
    return f"""
  {head(f"Turn the prediction into a decision: stop when predicted RUL ≤ θ, priced by cost")}
  <p class="formula">planned stop = 1 · failure = 10 (assumption) · score = cost per 1,000 operating cycles
     (stopping early means fewer cycles produced → wasted life is priced in)</p>
  {fig_policy_example()}
  {bullets("Three policies: run to failure · fixed schedule every T cycles · predictive: stop at the first cycle with predicted RUL ≤ θ. Simulated cycle by cycle on engines that ran to failure.",
           f"T and θ are chosen on <b>out-of-fold</b> predictions of the 80 train engines: on engines it has seen, the model looks 2× better "
           f"(RMSE {s7.rmse_in:.1f} vs {s7.rmse_oof:.1f}) and θ would be set too tight. The 20 validation engines stay untouched for the result.",
           "The test set cannot be used: its engines are cut off before failure, so a stop rule cannot be simulated.")}"""


def page_schedule():
    s7 = step7()
    i = s7.T - T_GRID[0]
    near = [(T, policy_cost(scheduled_stop_rul(s7.life_tr, [T]), s7.life_tr)) for T in [s7.T, s7.T + 10, s7.T + 30]]
    rows = [[T, f"{c['cost_rate'][0]:.2f}", int(c["n_fail"][0]), f"{c['wasted'][0]:.0f}"] for T, c in near]
    rows.append(["run to failure", f"{s7.rtf_tr:.2f}", len(s7.life_tr), "0"])
    return f"""
  {head(f"Best fixed schedule: every {s7.T} cycles, just below the shortest life, wasting {s7.sched_tr['wasted'][i] / s7.life_tr.mean():.0%} of engine life")}
  {fig_schedule()}
  {table(["Maintain every T", "Cost / 1,000 cycles", "Failures / 80", "Wasted cycles / engine"], rows, cls="grid num small")}
  {bullets(f"A failure costs 10 planned stops → the schedule must protect the weakest engine (128). Ten cycles later already 3 failures.",
           f"Price: each engine is stopped ~{s7.sched_tr['wasted'][i]:.0f} cycles early. This is what a predictive policy can save (Part 1: life 128–362).")}"""


def page_theta():
    s7 = step7()
    show = [5, 8, s7.th - 1, s7.th, s7.th + 5, 30, 60]
    rows = [[t, f"{s7.pred_tr['cost_rate'][s7.ix(t)]:.2f}", int(s7.pred_tr["n_fail"][s7.ix(t)]), f"{s7.pred_tr['wasted'][s7.ix(t)]:.1f}"] for t in show]
    return f"""
  {head(f"Scan θ on the train engines: θ* = {s7.th}, 0 failures; the curve is a cliff on the left, a gentle slope on the right")}
  {fig_cost_theta()}
  <div class="two"><div>{table(["θ", "Cost (train OOF)", "Failures / 80", "Wasted / engine"], rows, cls="grid num small", bold_row=3)}</div>
  <div>{bullets(f"θ 5 below the optimum: <b>+{s7.left5:.0%}</b> cost ({s7.fail_left5} failures); 5 above: only +{s7.right5:.0%} → when unsure, go higher.",
                f"Closest call at θ* = {s7.th}: stopped {s7.near_miss:.0f} cycles before failure ({s7.near_miss5:.0f} with θ = {s7.th + 5}).")}</div></div>
  {fig_boot_theta()}"""


def page_compare():
    s7 = step7()
    sched = s7.res[s7.names[1]]["cost_rate"]
    rows = []
    for n in s7.names:
        r = s7.res[n]
        d = r["cost_rate"] / sched - 1
        rows.append([n, f"{r['cost_rate']:.2f}", f"{r['n_fail']}", f"{r['wasted']:.0f}", f"{s7.used(n):.0f}%",
                     "—" if n == s7.names[1] else f"{d:+.0%}".replace("-", "−")])
    return f"""
  {head(f"20 unseen engines: {s7.saving:.0f}% cheaper than the fixed schedule, 0 failures")}
  {fig_policy_bar()}
  {table(["Policy (20 validation engines)", "Cost / 1,000 cycles", "Failures", "Wasted / engine", "Life used", "vs schedule"], rows, cls="grid num small", bold_row=2)}
  {bullets(f"The saving comes from using the life: {s7.used(s7.names[2]):.0f}% instead of {s7.used(s7.names[1]):.0f}%. Same number of stops (20), more cycles produced.",
           f"Only 20 engines → paired bootstrap 90% interval: <b>{s7.ci[0]:.0f}–{s7.ci[1]:.0f}%</b> cheaper.",
           f"Perfect model (knows the true RUL): {s7.res[s7.names[4]]['cost_rate']:.2f} → Gradient Boosting is already close to the best possible.")}"""


def page_sensitivity():
    s7 = step7()
    se = s7.sens
    rows = [[f"{r:g}", int(se.loc[r, "T"]), int(se.loc[r, "theta"]), f"{se.loc[r, 'saving']:.0f}%"] for r in [2, 5, 10, 20, 50]]
    return f"""
  {head(f"The cost ratio 10 is an assumption: from 1.5 to 50 the rule stays {se['saving'].min():.0f}–{se['saving'].max():.0f}% cheaper")}
  {fig_sensitivity()}
  <div class="two"><div>{table(["Failure / planned stop", "Schedule T*", "θ*", "Saving"], rows, cls="grid num small")}</div>
  <div>{bullets("For every ratio, T* and θ* are re-chosen on train, then scored on validation.",
                "Failures more expensive → the schedule must stop earlier and wastes more, while θ* grows only a little → the saving grows.",
                "In a plant: the formula stays, only the two prices change.")}</div></div>"""


def page_classification():
    s7 = step7()
    va = s7.va
    yt, ya = va["RUL"].to_numpy() <= H, va["pred"].to_numpy() <= s7.th
    cm = [[f"<b>true: fails within {H} cycles</b>", int((yt & ya).sum()), int((yt & ~ya).sum())],
          [f"<b>true: more than {H} left</b>", int((~yt & ya).sum()), int((~yt & ~ya).sum())]]
    pm = s7.res[s7.names[2]]["cost_rate"]
    return f"""
  {head(f"Seen as classification: recall per row is only {s7.r_va[s7.ix(s7.th)]:.2f}, yet 20 / 20 engines are stopped in time")}
  <div class="two"><div>{table([f"Validation rows, θ = {s7.th}", "alarm", "no alarm"], cm, cls="grid num small")}</div>
  <div>{bullets(f"Per row: precision {s7.p_va[s7.ix(s7.th)]:.2f}, recall {s7.r_va[s7.ix(s7.th)]:.2f}. "
                f"Per engine: every engine got its first alarm {s7.alarm_lo:.0f}–{s7.alarm_hi:.0f} cycles before failure (median {s7.alarm_med:.0f}).",
                "The policy needs one timely alarm per engine; later rows do not matter → per-row recall is the wrong question.")}</div></div>
  {fig_classification()}
  {bullets(f"θ with the best F1 = {s7.th_f1}: validation cost {s7.cost_f1:.2f} vs {pm:.2f} (<b>+{s7.cost_f1 / pm - 1:.0%}</b>). "
           "F1 counts a false alarm and a missed failure as equal; here a failure costs 10×. Metrics judge the model; θ is a business decision → choose it by cost.")}"""


def page_model_value():
    s7 = step7()
    v = s7.value
    rows = [[n, f"{r.rmse:.1f}", f"{int(r.theta)}", f"{r.cost:.2f}", f"{r.wasted:.0f}", f"{r.share:.0f}%"] for n, r in v.iterrows()]
    gb, ridge = v.loc["Gradient Boosting (Part 2.1)"], v.loc["Ridge (Part 2.1)"]
    return f"""
  {head(f"Value of accuracy: the weak linear model already earns {ridge['share']:.0f}% of the maximum saving, Gradient Boosting {gb['share']:.0f}%")}
  {fig_model_value()}
  {table(["Prediction source", "Validation RMSE", "θ*", "Cost / 1,000 cycles", "Wasted / engine", "Share of max. saving"], rows, cls="grid num small")}
  {bullets("Same policy, three RUL sources, each with its own θ* chosen on train. A less accurate model needs a larger safety margin θ → stops earlier → wastes more.",
           "The decision rule creates most of the value; a better model makes the margin smaller. This tells a plant how much a better model is worth.")}"""


# ---------------------------------------------------------------- TOC + SUMMARY
def part_findings():
    f, s5, s6, s7 = facts(), step5(), step6(), step7()
    return {
        "1": ("What does the data say?",
              f"Life {f.life_lo}–{f.life_hi} cycles; 14 of 24 columns useful; wear shows only in the last ~{RUL_CAP} cycles; sensors overlap (s9–s14: r 0.96)"),
        "2": ("How to label, split and score honestly?",
              f"RUL capped at {RUL_CAP}; split by engine (a random split looks {f.leak30:.1f}× better than reality); NASA score punishes late errors"),
        "2.1": ("How well does classic ML predict RUL?",
                f"Mean {f.v_mean:.0f} → linear {f.v_roll:.1f} (underfits) → <b>Gradient Boosting</b>: validation {f.val_gb:.1f}, test <b>{f.t_gb.RMSE:.1f}</b>"),
        "2.2": ("Does deep learning beat the trees?",
                f"No: LSTM test {s5.t_ens:.1f}; errors correlate {s5.corr:.2f} with GB → the limit is the data → keep GB"),
        "3": ("What does the model rely on?",
              f"{', '.join(s6.imp.index[:5])}; SHAP ≈ permutation ({s6.spear:.2f}); the worst late engine looks healthy in its sensors"),
        "4": ("When to stop the machine, and what does it save?",
              f"Stop when predicted RUL ≤ {s7.th}: <b>{s7.saving:.0f}% cheaper</b> than the best fixed schedule, 0 of 20 engines failed"),
    }


def page_toc():
    f = facts()
    fnd = part_findings()
    rows = ""
    for key, name in PARTS.items():
        secs = [(n, sec) for n, (p, sec, _) in enumerate(PAGES, start=1) if p == key]
        q, res = fnd[key]
        lst = " · ".join(f"{sec} <span class='pgr'>{n}</span>" for n, sec in secs)
        rows += (f"<tr><td class='n'>{key}</td><td><b>{PART_TITLES[key]}</b><br><i>{q}</i></td>"
                 f"<td>{res}<div class='secs'>{lst}</div></td></tr>")
    return f"""
  <h1>Predictive Maintenance on NASA C-MAPSS</h1>
  <p class="sub">Predict how many cycles an engine has left (RUL), then decide <b>when to stop it</b> for maintenance.</p>
  <p class="setup">Data FD001: 100 engines run to failure (train) · 100 engines cut off before failure (test) · 21 sensors · {f.n_rows:,} rows.
     Python · pandas · scikit-learn · PyTorch · SHAP.</p>
  <table class="toc"><tr><th>Part</th><th>Question</th><th>Finding · sections with page numbers</th></tr>{rows}</table>
  <p class="setup">Summary of all models and the final decision: page {len(PAGES)}.</p>"""


def page_summary():
    f, s5, s7 = facts(), step5(), step7()
    val = step4_val_table()
    ridge_name = f"Ridge α={RIDGE_ALPHA} · 84 window features"
    rows = [["Predict the mean", "2", f"{f.v_mean:.1f}", f"{f.t_mean.RMSE:.1f}", f"{f.t_mean.NASA:,.0f}"],
            ["Linear · 14 raw sensors", "2.1", f"{val.loc['Linear · 14 raw sensors', 'RMSE']:.1f}", "", ""],
            ["Linear · 84 window features", "2.1", f"{f.v_roll:.1f}", "", ""],
            [f"Ridge (α={RIDGE_ALPHA}) · 84 window features", "2.1", f"{val.loc[ridge_name, 'RMSE']:.1f}", f"{f.t_ridge.RMSE:.1f}", f"{f.t_ridge.NASA:,.0f}"]]
    for n in [r for r in val.index if r.startswith(("Decision", "Random", "Gradient Boosting · hand"))]:
        rows.append([n, "2.1", f"{val.loc[n, 'RMSE']:.1f}", "", ""])
    rows += [["<b>Gradient Boosting · tuned by CV (final model)</b>", "2.1", f"<b>{f.val_gb:.1f}</b>", f"<b>{f.t_gb.RMSE:.1f}</b>", f"<b>{f.t_gb.NASA:,.0f}</b>"],
             ["LSTM · one seed (mean ± std of 3 seeds)", "2.2", f"{s5.v_seed.mean():.1f} ± {s5.v_seed.std():.1f}",
              f"{s5.t_seed.mean():.1f} ± {s5.t_seed.std():.1f}", f"{s5.t_nasa_seed.min():,.0f}–{s5.t_nasa_seed.max():,.0f}"],
             ["LSTM · ensemble of 3 seeds", "2.2", f"{s5.v_ens:.1f}", f"{s5.t_ens:.1f}", f"{s5.t_ens_nasa:,.0f}"]]
    sched, pm = s7.res[s7.names[1]], s7.res[s7.names[2]]
    b = f.best
    return f"""
  {head("Summary: Gradient Boosting + a cost-based stop rule")}
  {table(["Model", "Part", "Validation RMSE<br>(20 engines)", "Test RMSE<br>(100 engines)", "Test NASA<br>score"], rows, cls="grid num small")}
  <p class="setup">Models chosen on validation / cross-validation only. The test set was scored for the finalists, once, at the end
     (empty cell = not carried to the test). Lower is better everywhere.</p>
  <div class="next"><b>Final model:</b> HistGradientBoostingRegressor, learning_rate {b['learning_rate']:.3f}, {b['max_iter']} trees,
     max_depth {'none' if b['max_depth'] is None else b['max_depth']}, min_samples_leaf {b['min_samples_leaf']}, 84 rolling features, retrained on 100 engines.<br>
     <b>Stop rule (Part 4, 20 unseen engines):</b> stop when predicted RUL ≤ {s7.th} (deployment: {s7.th + 5}, safety margin) →
     {pm['cost_rate']:.2f} vs {sched['cost_rate']:.2f} per 1,000 cycles: <b>{s7.saving:.0f}% cheaper</b> (90% interval {s7.ci[0]:.0f}–{s7.ci[1]:.0f}%), 0 failures.</div>
  <h3>What I learned</h3>
  {bullets(f"<b>Honest evaluation first:</b> a random split looked {f.leak30:.1f}× better than reality. Every split, CV and threshold choice is done by engine.",
           f"<b>Features and data beat model tuning:</b> window features −{1 - f.v_roll / f.v_raw:.0%}, trees fixed the underfit, tuning +{f.gain:.1f}, "
           "deep learning no gain; GB and LSTM fail on the same engines.",
           f"<b>Decide with cost, not with RMSE or F1:</b> the best-F1 threshold costs {s7.cost_f1 / pm['cost_rate'] - 1:.0%} more.")}
  <h3>Next steps in a real factory</h3>
  {bullets("Several operating conditions (FD002 / FD004): normalise sensors per condition. Predict a range (quantiles) instead of one number.",
           "Real costs from the plant, parts lead time, sensor-drift monitoring, regular retraining. A first dashboard is already built (FastAPI + JavaScript).")}"""


# (phần, mục notebook in ở banner, hàm vẽ trang). Trang 1 (mục lục) và trang cuối (tổng kết) không thuộc phần nào.
PAGES = [
    ("", "Overview", page_toc),
    ("1", "0 Data & lifetime", page_data),
    ("1", "1.1–1.2 Missing & constant columns", page_constant),
    ("1", "1.3 Sensors over time", page_by_cycle),
    ("1", "1.4 Aligned to failure · smoothing", page_aligned),
    ("1", "1.5 Correlation between sensors", page_corr),
    ("1", "1.6–1.7 Correlation with RUL · final list", page_corr_rul),
    ("2", "2.1–2.2 RUL label & cap", page_label),
    ("2", "2.3–2.5 Split, leakage, test set", page_split),
    ("2", "3.1–3.2 Metrics & baseline", page_metric),
    ("2.1", "3.3 Rolling-window features", page_features),
    ("2.1", "3.4–3.5 Scaling · Linear Regression", page_linear),
    ("2.1", "3.6 Ridge", page_ridge),
    ("2.1", "3.7 Where the linear model fails", page_linear_where),
    ("2.1", "3.8 Underfitting", page_underfit),
    ("2.1", "4.1 Decision tree", page_tree),
    ("2.1", "4.2 Overfitting", page_overfit),
    ("2.1", "4.3–4.4 Random Forest & Gradient Boosting", page_ensembles),
    ("2.1", "4.5–4.6 Cross-validation & tuning", page_cv),
    ("2.1", "4.7 Validation comparison", page_val),
    ("2.1", "4.8 Test set", page_test),
    ("2.2", "5.1–5.2 Autograd & gradient descent", page_gd),
    ("2.2", "5.3–5.5 Sequences & LSTM model", page_lstm_input),
    ("2.2", "5.6–5.7 Training & seeds", page_lstm_train),
    ("2.2", "5.8 LSTM vs Gradient Boosting", page_lstm_val),
    ("2.2", "5.9–5.10 Test & DL vs ML", page_lstm_test),
    ("3", "6.1 Permutation per feature", page_perm),
    ("3", "6.2 Correlated sensors · drop-column", page_group_perm),
    ("3", "6.3–6.4 SHAP summary", page_shap_summary),
    ("3", "6.4 SHAP vs permutation per sensor", page_shap_sensor),
    ("3", "6.5 Dependence", page_dependence),
    ("3", "6.6 One prediction explained", page_local),
    ("3", "6.7 Late test engine", page_case67),
    ("3", "6.8 EDA vs model", page_eda_vs_shap),
    ("4", "7.1 Cost model", page_cost),
    ("4", "7.2 Fixed schedule", page_schedule),
    ("4", "7.3 Threshold θ", page_theta),
    ("4", "7.4 Policy comparison", page_compare),
    ("4", "7.5 Sensitivity", page_sensitivity),
    ("4", "7.6 Classification view", page_classification),
    ("4", "7.7 Value of a better model", page_model_value),
    ("", "Summary", page_summary),
]


# ================================================================ HTML / PDF
CSS = """
@page { size: A4; margin: 13mm 15mm 12mm 15mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 11pt; color: #000; line-height: 1.35; margin: 0; }
section { page-break-after: always; position: relative; }
section:last-child { page-break-after: auto; }
.pno { position: absolute; top: 0; right: 0; font-size: 9pt; border: 1px solid #000; padding: 0.3mm 2mm; }
h1 { font-size: 20pt; margin: 0 0 2mm; }
h2.head { font-size: 14pt; margin: 0 15mm 2mm 0; padding-bottom: 1.2mm; border-bottom: 1.5px solid #000; line-height: 1.25; }
h3 { font-size: 11pt; margin: 3mm 0 1mm; }
.sub { font-size: 12.5pt; margin: 0 0 1.5mm; }
.setup { font-size: 9pt; color: #333; margin: 0 0 2mm; }
ul { margin: 2mm 0 2mm; padding-left: 6mm; }
li { margin-bottom: 1.6mm; }
img { display: block; margin: 1.5mm auto; }
table { border-collapse: collapse; width: 100%; margin: 1.5mm 0 2mm; }
table.grid th, table.grid td { border: 1px solid #000; padding: 1mm 2mm; text-align: left; vertical-align: top; font-size: 10pt; }
table.grid th { background: #e6e6e6; }
table.num td, table.num th { text-align: center; }
table.num td:first-child { text-align: left; }
.step { display: inline-block; background: #000; color: #fff; font-weight: bold; font-size: 10pt;
        letter-spacing: 0.3px; padding: 0.8mm 3mm; margin: 0 0 2mm; }
h3 { border-left: 3px solid #000; padding-left: 2mm; }
table.toc { margin: 1mm 0 3mm; }
table.toc th { text-align: left; font-size: 9.5pt; border-bottom: 1.5px solid #000; padding: 1mm 1.5mm; }
table.toc td { border-bottom: 1px solid #bbb; padding: 1.6mm 1.5mm; vertical-align: top; font-size: 10.5pt; }
table.toc td i { font-size: 9.5pt; color: #333; }
table.toc td.n { width: 12mm; font-weight: bold; font-size: 15pt; text-align: center; }
table.toc td.pg { width: 13mm; text-align: right; font-size: 10pt; white-space: nowrap; }
table.toc td .secs { font-size: 9pt; color: #222; margin-top: 1mm; line-height: 1.45; }
table.toc td .pgr { display: inline-block; border: 1px solid #000; font-size: 8pt; padding: 0 1mm; margin-left: 0.5mm; }
.sec { display: block; font-size: 9.5pt; font-weight: bold; margin: -1mm 0 1.5mm; color: #333; }
.two { display: flex; gap: 4mm; align-items: flex-start; }
.two > * { flex: 1; min-width: 0; }
table.small th, table.small td { font-size: 8.8pt !important; padding: 0.6mm 1.5mm !important; }
.next { border: 1.5px solid #000; padding: 2mm 3mm; margin-top: 2mm; font-size: 10.5pt; }
.mono { font-family: Consolas, monospace; font-size: 9.5pt; }
.formula { font-family: Consolas, monospace; font-size: 10pt; text-align: center; border: 1px dashed #000; padding: 1.5mm; margin: 1mm 0 1.5mm; }
"""



def find_browser():
    for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"]:
        if Path(p).exists():
            return p
    raise FileNotFoundError("Edge/Chrome not found: open the HTML and print to PDF manually.")


def print_pdf(title, css, body, html_path, pdf_path, lang="en"):
    """Ghi HTML rồi dùng Edge/Chrome headless in ra PDF (giữ đúng font tiếng Việt và khổ A4)."""
    html_path.write_text(f'<!DOCTYPE html><html lang="{lang}"><head><meta charset="utf-8"><title>{title}</title>'
                         f"<style>{css}</style></head><body>{body}</body></html>", encoding="utf-8")
    pdf_path.unlink(missing_ok=True)
    subprocess.run([find_browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):   # Edge có thể chuyển việc cho tiến trình nền và trả về sớm
        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            break
        time.sleep(0.5)
    else:
        raise RuntimeError(f"PDF not created. Open {html_path} in a browser and print to PDF.")
    print("Wrote", pdf_path)


def main():
    pages = []
    for i, (part, sec, fn) in enumerate(PAGES, start=1):
        # banner: phần của project + mục notebook (đúng số mục trong notebook để đối chiếu)
        banner = f"PART {part} · {PARTS[part]}" if part else sec.upper()
        nb = f'<div class="sec">notebook {int(sec[0]):02d} · {sec}</div>' if part else ""
        pages.append(f'<section><div class="pno">{i} / {len(PAGES)}</div><div class="step">{banner}</div>{nb}{fn()}</section>')
    print_pdf("Predictive Maintenance – Interview Report", CSS, "\n".join(pages), REPORT_HTML, REPORT_PDF)


if __name__ == "__main__":
    main()
