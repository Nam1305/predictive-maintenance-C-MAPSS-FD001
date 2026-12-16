"""Build the printable interview report (bilingual EN/VI, black & white, A4).

Usage (from the project root):
    .venv\\Scripts\\python reports\\print\\build_report.py            # reuse cached leakage results
    .venv\\Scripts\\python reports\\print\\build_report.py --rerun    # rerun the leakage experiment

Output: reports/print/interview_report.pdf

To add a later step: write a `page_stepN()` function that draws its figures and
returns an HTML <section>, then append it to PAGES at the bottom.
"""
from pathlib import Path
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
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent
LEAK_CACHE = OUT_DIR / "leakage_results.csv"
HTML_OUT = OUT_DIR / "interview_report.html"
PDF_OUT = OUT_DIR / "interview_report.pdf"

COLS = ["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
DROP = ["setting_1", "setting_2", "setting_3", "s1", "s5", "s6", "s10", "s16", "s18", "s19"]
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
RUL_CAP = 125
RANDOM_STATE = 42

# ---------------------------------------------------------------- B&W chart style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.prop_cycle": matplotlib.cycler(color=["black"]),
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 200,
    "legend.frameon": False,
})


def fig_to_img(fig, width="100%"):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<img src="data:image/png;base64,{b64}" style="width:{width}">'


def load_data(name):
    return pd.read_csv(DATA_DIR / f"{name}.txt", sep=r"\s+", header=None, names=COLS)


def bi(en, vi):
    """A bilingual bullet: English line, Vietnamese line underneath."""
    return f'<li>{en}<span class="vi">{vi}</span></li>'


def caption(en, vi):
    return f'<p class="cap">{en}<span class="vi">{vi}</span></p>'


# ---------------------------------------------------------------- data
train = load_data("train_FD001")
train["RUL"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
train["RUL_capped"] = train["RUL"].clip(upper=RUL_CAP)
life = train.groupby("unit")["cycle"].max()

test = load_data("test_FD001")
rul_test = pd.read_csv(DATA_DIR / "RUL_FD001.txt", header=None, names=["RUL_true"])
n_test_over_cap = int((rul_test["RUL_true"] > RUL_CAP).sum())


def leakage_results(rerun=False):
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
r30, g30 = leak_mean.loc[30, "random_rows"], leak_mean.loc[30, "by_engine"]


# ---------------------------------------------------------------- page 1: overview
def page_overview():
    steps = [
        ("0", "Setup & data", "Môi trường & dữ liệu", True),
        ("1", "EDA: which sensors matter", "EDA: cảm biến nào có ích", True),
        ("2", "RUL labels & leak-free split", "Nhãn RUL & chia dữ liệu không rò rỉ", True),
        ("3", "Features & linear baseline", "Feature & model cơ sở", True),
        ("4", "Random Forest / Gradient Boosting", "Model cây", False),
        ("5", "LSTM (PyTorch)", "Deep learning", False),
        ("6", "Explainability (SHAP)", "Giải thích model", False),
        ("7", "Cost-based stop policy", "Chính sách dừng máy theo chi phí", False),
    ]
    rows = "".join(
        f'<tr><td class="n">{n}</td><td>{en}<span class="vi">{vi}</span></td>'
        f'<td class="st">{"✔ done" if d else "○ planned"}</td></tr>'
        for n, en, vi, d in steps
    )
    return f"""
<section>
  <h1>Predictive Maintenance on NASA C-MAPSS</h1>
  <p class="sub">Remaining Useful Life (RUL) prediction → machine-stop decision
     <span class="vi">Dự đoán tuổi thọ còn lại → quyết định dừng máy bảo trì</span></p>

  <div class="boxes">
    <div class="box"><b>Problem · Bài toán</b>
      <ul>{bi("Predict cycles left before failure from sensor data.",
              "Dự đoán số chu kỳ còn chạy được trước khi hỏng.")}
          {bi("Use it to decide <i>when</i> to stop for maintenance at lowest cost.",
              "Dùng dự đoán để chọn thời điểm dừng máy có chi phí thấp nhất.")}</ul></div>
    <div class="box"><b>Data · Dữ liệu (FD001)</b>
      <ul>{bi("100 engines run-to-failure (train), 100 truncated (test).",
              "100 động cơ chạy tới hỏng (train), 100 bị cắt ngang (test).")}
          {bi(f"21 sensors, 1 operating condition, {len(train):,} rows.",
              "21 cảm biến, 1 chế độ vận hành.")}</ul></div>
  </div>

  <h2>Pipeline <span class="vi-h">Các bước</span></h2>
  <table class="pipe">{rows}</table>

  <h2>Key findings so far <span class="vi-h">Kết quả chính</span></h2>
  <ol class="key">
    {bi(f"Engine life varies <b>{life.min()}–{life.max()}</b> cycles → a fixed maintenance schedule does not fit.",
        "Tuổi thọ chênh lệch lớn → bảo trì theo lịch cố định không phù hợp.")}
    {bi(f"<b>14 / 21</b> sensors are useful; degradation shows only in the last ~<b>{RUL_CAP}</b> cycles → cap RUL at {RUL_CAP}.",
        "Chỉ 14 cảm biến có ích; xuống cấp chỉ lộ ra ở ~125 chu kỳ cuối → cắt trần RUL.")}
    {bi(f"Random row split looks <b>{g30 / r30:.1f}× better</b> than reality (RMSE {r30:.1f} vs {g30:.1f}) → always split <b>by engine</b>.",
        "Chia ngẫu nhiên theo dòng cho điểm đẹp giả → phải chia theo động cơ.")}
    {bi("Rolling-window features + linear model: validation RMSE <b>42 → 15</b> cycles vs. naive baseline, but ~15 cycles <b>late</b> near failure → needs a non-linear model.",
        "Feature cửa sổ + model tuyến tính: RMSE 42 → 15, nhưng đoán muộn ở vùng gần hỏng → cần model phi tuyến.")}
  </ol>
</section>"""


# ---------------------------------------------------------------- page 2: step 0 + step 1 (columns)
def page_step0_1a():
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.hist(life, bins=20, color="0.6", edgecolor="black", linewidth=0.6)
    ax.axvline(life.mean(), color="black", linestyle="--", linewidth=1.2)
    ax.text(life.mean() + 4, ax.get_ylim()[1] * 0.9, f"mean {life.mean():.0f}", fontsize=9)
    ax.set_xlabel("cycles until failure")
    ax.set_ylabel("# engines")
    ax.set_title("Engine lifetime (100 training engines)")
    img_life = fig_to_img(fig, "88%")

    drop_rows = [
        ("setting_1–3", "Operating settings; FD001 has one condition", "Chế độ vận hành; FD001 chỉ có 1 chế độ"),
        ("s1, s5, s10, s16, s18, s19", "Constant (1 unique value)", "Không bao giờ thay đổi"),
        ("s6", "Only 2 values (21.60 / 21.61), 98% the same", "Chỉ 2 giá trị, gần như không đổi"),
    ]
    tbl = "".join(f'<tr><td class="mono">{c}</td><td>{en}<span class="vi">{vi}</span></td></tr>'
                  for c, en, vi in drop_rows)
    return f"""
<section>
  <h2 class="step">Step 0 · Data <span class="vi-h">Bước 0 · Dữ liệu</span></h2>
  {img_life}
  {caption(f"Same engine model, life ranges {life.min()}–{life.max()} cycles. A fixed schedule either wastes healthy life or misses early failures.",
           "Cùng loại động cơ nhưng tuổi thọ rất khác nhau → bảo trì theo lịch hoặc lãng phí, hoặc để máy hỏng.")}

  <h2 class="step">Step 1 · EDA <span class="vi-h">Bước 1 · Khám phá dữ liệu</span></h2>
  <h3>Dropped 10 of 24 columns <span class="vi-h">Loại 10 cột</span></h3>
  <table class="grid">
    <tr><th>Columns</th><th>Reason · Lý do</th></tr>{tbl}
  </table>
  <ul>
    {bi("No missing values (simulated data). Real plant data would need gap handling.",
        "Không có giá trị thiếu. Dữ liệu nhà máy thật sẽ phải xử lý thiếu.")}
    {bi("Kept <b>14 sensors</b>: " + ", ".join(SENSORS) + ".", "Giữ lại 14 cảm biến.")}
  </ul>
</section>"""


# ---------------------------------------------------------------- page 3: step 1 (trends + noise)
def page_step1b():
    fig, axes = plt.subplots(2, 2, figsize=(8, 5), sharex=True)
    for ax, s in zip(axes.flat, ["s11", "s4", "s12", "s7"]):
        for _, d in train.groupby("unit"):
            ax.plot(d["RUL"], d[s], color="0.75", linewidth=0.4, alpha=0.35)
        mc = train.groupby("RUL")[s].mean()
        mc = mc[mc.index <= 250]
        ax.plot(mc.index, mc.values, color="black", linewidth=2)
        ax.axvline(RUL_CAP, color="black", linestyle="--", linewidth=1)
        ax.set_xlim(250, 0)
        ax.set_title(s)
    for ax in axes[1]:
        ax.set_xlabel("cycles before failure  →  failure")
    axes[0, 0].text(RUL_CAP - 4, axes[0, 0].get_ylim()[1], " 125", va="top", fontsize=8)
    fig.suptitle("100 engines aligned at failure (grey) · fleet mean (black)", fontsize=11)
    img_aligned = fig_to_img(fig)

    d = train[train["unit"] == 1]
    fig, ax = plt.subplots(figsize=(8, 2.4))
    ax.plot(d["cycle"], d["s11"], color="0.7", linewidth=0.9, label="raw")
    ax.plot(d["cycle"], d["s11"].rolling(5).mean(), color="black", linestyle="--", linewidth=1.3, label="rolling mean 5")
    ax.plot(d["cycle"], d["s11"].rolling(20).mean(), color="black", linewidth=2, label="rolling mean 20")
    ax.set_xlabel("cycle")
    ax.set_ylabel("s11")
    ax.set_title("Noise vs. smoothing (engine 1, sensor s11)")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    img_smooth = fig_to_img(fig)

    return f"""
<section>
  <h2 class="step">Step 1 · Degradation trend <span class="vi-h">Bước 1 · Xu hướng xuống cấp</span></h2>
  {img_aligned}
  <ul>
    {bi("Flat while healthy, then bends up (s11, s4) or down (s12, s7) in the last ~100–150 cycles.",
        "Đi ngang khi máy khỏe, chỉ cong lên/xuống ở ~100–150 chu kỳ cuối.")}
    {bi("→ Sensors cannot tell RUL 300 from RUL 200. Motivates the RUL cap in Step 2.",
        "→ Không phân biệt được RUL 300 với 200 → lý do cắt trần RUL ở bước 2.")}
  </ul>
  {img_smooth}
  <ul>
    {bi("Raw signals are very noisy. Longer window = smoother but reacts later (later warning).",
        "Tín hiệu rất nhiễu. Cửa sổ dài hơn thì mượt hơn nhưng phản ứng chậm hơn.")}
  </ul>
</section>"""


# ---------------------------------------------------------------- page 4: step 1 (correlation)
def page_step1c():
    corr = train[SENSORS].corr()
    n = len(SENSORS)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    a = np.ma.array(corr.abs().values, mask=mask)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(a, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(n), SENSORS, fontsize=8)
    ax.set_yticks(range(n), SENSORS, fontsize=8)
    for i in range(n):
        for j in range(i + 1):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 else "black")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, label="|r|", shrink=0.8)
    ax.set_title("Correlation between sensors (darker = stronger)")
    img_heat = fig_to_img(fig, "74%")

    cr = train[SENSORS].corrwith(train["RUL"]).sort_values(key=abs)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(cr.index, cr.abs(), color=["black" if v < 0 else "white" for v in cr],
            edgecolor="black", linewidth=0.8)
    ax.set_xlabel("|correlation with RUL|")
    ax.set_title("Sensor ranking vs. RUL")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="black", ec="black"),
                       plt.Rectangle((0, 0), 1, 1, fc="white", ec="black")],
              labels=["rises near failure", "falls near failure"], fontsize=8, loc="lower right")
    img_rank = fig_to_img(fig, "80%")

    return f"""
<section>
  <h2 class="step">Step 1 · Correlation <span class="vi-h">Bước 1 · Tương quan</span></h2>
  {img_heat}
  <ul>
    {bi("<b>s9 & s14: r = 0.96</b>, both are core speed → nearly duplicate information.",
        "s9 và s14 gần như trùng thông tin (cùng là tốc độ lõi).")}
    {bi("Many pairs |r| ≈ 0.8: they reflect the same wear process (multicollinearity).",
        "Nhiều cặp tương quan cao vì cùng phản ánh một quá trình mòn (đa cộng tuyến).")}
  </ul>
  {img_rank}
  <ul>
    {bi("Strongest: s11, s4, s12, s7 (|r| ≈ 0.7). Weakest: s9, s14.",
        "Mạnh nhất: s11, s4, s12, s7. Yếu nhất: s9, s14.")}
    {bi("Pearson is linear only, but the trend is flat-then-bend → rough ranking; SHAP in Step 6.",
        "Pearson chỉ đo quan hệ đường thẳng, xu hướng thật thì cong → chỉ là xếp hạng thô; bước 6 dùng SHAP.")}
  </ul>
</section>"""


# ---------------------------------------------------------------- page 5: step 2 (labels + split)
def page_step2a():
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.7), sharey=True)
    styles = ["-", "--", ":"]
    for u, ls in zip([1, 2, 3], styles):
        d = train[train["unit"] == u]
        axes[0].plot(d["cycle"], d["RUL"], color="black", linestyle=ls, label=f"engine {u}")
        axes[1].plot(d["cycle"], d["RUL_capped"], color="black", linestyle=ls, label=f"engine {u}")
    axes[0].set_title("Raw RUL: linear from start")
    axes[1].set_title(f"Capped at {RUL_CAP}: flat, then linear")
    for ax in axes:
        ax.set_xlabel("cycle")
    axes[0].set_ylabel("RUL")
    axes[0].legend(fontsize=8)
    img_cap = fig_to_img(fig)

    # schematic: random row split vs split by engine
    rng = np.random.default_rng(0)
    n_eng, n_seg = 6, 40
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.2))
    for ax, title, by_engine in [(axes[0], "Random rows  ✗", False), (axes[1], "By engine  ✓", True)]:
        val_engines = {1, 4}
        for e in range(n_eng):
            for t in range(n_seg):
                is_val = (e in val_engines) if by_engine else rng.random() < 0.2
                ax.add_patch(plt.Rectangle((t, e), 1, 0.8, fc="black" if is_val else "white",
                                           ec="0.6", lw=0.3))
        ax.set_xlim(0, n_seg)
        ax.set_ylim(n_eng, -0.2)
        ax.set_yticks([e + 0.4 for e in range(n_eng)], [f"engine {e + 1}" for e in range(n_eng)], fontsize=8)
        ax.set_xticks([])
        ax.set_xlabel("time (cycles) →", fontsize=8)
        ax.spines[:].set_visible(False)
        ax.set_title(title)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec="0.4"),
                        plt.Rectangle((0, 0), 1, 1, fc="black")],
               labels=["train", "validation"], ncol=2, loc="lower center", fontsize=8,
               bbox_to_anchor=(0.5, -0.08))
    img_split = fig_to_img(fig)

    return f"""
<section>
  <h2 class="step">Step 2 · RUL label <span class="vi-h">Bước 2 · Tạo nhãn RUL</span></h2>
  <p class="formula">RUL = last cycle of engine − current cycle, then <b>clip at {RUL_CAP}</b></p>
  {img_cap}
  <ul>
    {bi(f"Label shape now matches sensor shape (flat → decline). {(train['RUL'] > RUL_CAP).mean():.0%} of rows capped.",
        "Hình dạng nhãn khớp với hình dạng cảm biến → model dễ học hơn.")}
  </ul>

  <h2 class="step">Step 2 · Train / validation split <span class="vi-h">Chia train / validation</span></h2>
  {img_split}
  <ul>
    {bi("Random rows: neighbouring cycles of the <i>same engine</i> land in both sets → model memorises the engine.",
        "Chia ngẫu nhiên: các chu kỳ liền kề của cùng một máy nằm ở cả 2 bên → model “nhớ” máy.")}
    {bi("By engine (<span class='mono'>GroupShuffleSplit</span>): 80 train / 20 validation engines, never mixed — like a new machine in production.",
        "Chia theo động cơ: 80/20 động cơ, không trộn — giống gặp máy mới ngoài thực tế.")}
  </ul>
</section>"""


# ---------------------------------------------------------------- page 6: step 2 (leakage experiment)
def page_step2b():
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(leak_mean))
    wdt = 0.36
    ax.bar(x - wdt / 2, leak_mean["random_rows"], wdt, yerr=leak_std["random_rows"], capsize=3,
           color="white", edgecolor="black", hatch="///", label="random rows (leaky)")
    ax.bar(x + wdt / 2, leak_mean["by_engine"], wdt, yerr=leak_std["by_engine"], capsize=3,
           color="0.25", edgecolor="black", label="by engine (honest)")
    for i, w in enumerate(leak_mean.index):
        for off, col in [(-wdt / 2, "random_rows"), (wdt / 2, "by_engine")]:
            v = leak_mean.loc[w, col]
            ax.text(i + off, v + leak_std.loc[w, col] + 0.4, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, ["raw (window 1)", "rolling mean 10", "rolling mean 30"])
    ax.set_ylabel("validation RMSE (cycles)")
    ax.set_title("Same model, same data, only the split differs")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0, leak_mean.values.max() * 1.3)
    img = fig_to_img(fig)

    tbl = "".join(
        f"<tr><td>{w}</td><td>{leak_mean.loc[w, 'random_rows']:.1f}</td>"
        f"<td>{leak_mean.loc[w, 'by_engine']:.1f}</td>"
        f"<td><b>{leak_mean.loc[w, 'by_engine'] / leak_mean.loc[w, 'random_rows']:.1f}×</b></td></tr>"
        for w in leak_mean.index)
    return f"""
<section>
  <h2 class="step">Step 2 · Data-leakage experiment <span class="vi-h">Thí nghiệm rò rỉ dữ liệu</span></h2>
  <p class="setup">Setup: Random Forest (50 trees), 14 sensors, target = capped RUL, 5 random seeds, mean ± std.</p>
  {img}
  <table class="grid num">
    <tr><th>Window</th><th>Random rows</th><th>By engine</th><th>Over-optimism</th></tr>{tbl}
  </table>
  <ul>
    {bi("Raw values: both splits ≈ equal. Testing only this case would wrongly suggest random split is fine.",
        "Giá trị thô: hai cách gần bằng nhau → dễ kết luận sai là chia ngẫu nhiên không sao.")}
    {bi(f"Longer window → bigger gap: up to <b>{g30 / r30:.1f}×</b>. Smoothed features carry engine identity, so leakage grows.",
        "Cửa sổ càng dài, khoảng cách càng lớn: feature mượt mang “dấu vân tay” của từng máy.")}
    {bi("Rule: split by engine before any feature engineering. Test set is used only once, at the end.",
        "Nguyên tắc: chia theo động cơ trước khi làm feature. Tập test chỉ dùng 1 lần ở cuối.")}
  </ul>

  <h3>Official test set <span class="vi-h">Tập test chính thức</span></h3>
  <ul>
    {bi(f"Predict once per engine at its last recorded cycle. True RUL: {rul_test['RUL_true'].min()}–{rul_test['RUL_true'].max()}.",
        "Dự đoán 1 lần cho mỗi động cơ, tại chu kỳ cuối cùng được ghi.")}
    {bi(f"<b>{n_test_over_cap} engines</b> have true RUL &gt; {RUL_CAP}: the model will under-predict them by design (known limitation).",
        "11 động cơ có RUL thật > 125 → model chắc chắn đoán thấp (hạn chế đã biết).")}
  </ul>
</section>"""


# ---------------------------------------------------------------- pages 7-9: step 3 (features + linear baseline)
sys.path.insert(0, str(ROOT / "src"))
from functools import lru_cache  # noqa: E402
from pm.features import add_rolling_features, evaluate, nasa_score, rmse  # noqa: E402
from pm.data import load_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402

RIDGE_ALPHA = 100   # chosen on validation in notebook 03 (largest alpha within 2% of best RMSE)


@lru_cache(maxsize=None)
def step3_data():
    """84 rolling features + the fixed train/validation split of step 2 (computed once, shared by 3 pages)."""
    df, feats = add_rolling_features(train, SENSORS, windows=(10, 30))
    tu, vu = load_split()
    return df, feats, df[df["unit"].isin(tu)], df[df["unit"].isin(vu)], tu, vu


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
        res[name] = evaluate(y_va, np.clip(pipe.predict(va[cols]), 0, RUL_CAP))
    err = np.clip(pipes["ridge"].predict(va[feats]), 0, RUL_CAP) - y_va.values
    bins = pd.cut(y_va, [-1, 25, 50, 75, 100, 124, RUL_CAP],
                  labels=["0–25", "26–50", "51–75", "76–100", "101–124", "125"])
    by_bin = pd.Series(err, index=y_va.index).groupby(bins, observed=True).agg(["mean", "count"])
    return pd.DataFrame(res).T, by_bin, pipes


def page_step3a():
    df, feats, *_ = step3_data()

    # NASA score: asymmetric penalty
    d = np.linspace(-40, 40, 200)
    fig, ax = plt.subplots(figsize=(7, 1.9))
    ax.plot(d, np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1), color="black", linewidth=2,
            label="NASA score")
    ax.plot(d, np.abs(d) / 10, color="0.55", linestyle="--", linewidth=1.2, label="symmetric |d| / 10")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.text(-14, 18, "EARLY\n(safe, wastes life)", fontsize=8)
    ax.text(4, 26, "LATE\n(fails before repair)", fontsize=8)
    ax.set_xlabel("d = predicted − true RUL (cycles)")
    ax.set_ylabel("penalty")
    ax.set_title("NASA score: a late error costs more than an early one")
    ax.legend(fontsize=7, loc="upper left")
    img_nasa = fig_to_img(fig, "74%")
    early20, late20 = nasa_score([0], [-20]), nasa_score([0], [20])

    # Rolling features of s11 on engine 1
    d1 = df[df["unit"] == 1]
    fig, axes = plt.subplots(3, 1, figsize=(8, 3.7), sharex=True)
    axes[0].plot(d1["cycle"], d1["s11"], color="0.7", linewidth=0.8, label="raw s11")
    axes[0].plot(d1["cycle"], d1["s11_mean30"], color="black", linewidth=2, label="mean30")
    axes[0].legend(fontsize=8, loc="upper left", ncol=2)
    axes[1].plot(d1["cycle"], d1["s11_std30"], color="black")
    axes[1].set_ylabel("std30")
    axes[2].plot(d1["cycle"], d1["s11_slope30"], color="black")
    axes[2].axhline(0, color="0.5", linewidth=0.8)
    axes[2].set_ylabel("slope30")
    axes[2].set_xlabel("cycle  (engine 1 fails at cycle %d)" % d1["cycle"].max())
    full = d1["cycle"] >= 30
    for ax, col in [(axes[1], "s11_std30"), (axes[2], "s11_slope30")]:
        lo, hi = d1.loc[full, col].min(), d1.loc[full, col].max()
        ax.set_ylim(lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo))
    for ax in axes:
        ax.axvspan(0, 29, color="0.88")
    axes[2].text(2, axes[2].get_ylim()[0], " window < 30 points", va="bottom", fontsize=7)
    axes[0].set_title("Sensor s11, engine 1: level (mean), volatility (std), speed of change (slope)")
    img_feat = fig_to_img(fig)

    # Noise of one reading vs. wear signal (s11)
    u1 = train.loc[train["unit"] == 1, "s11"].to_numpy()
    noise = np.std(np.diff(u1)) / np.sqrt(2)
    drift = (train[train["RUL"] <= 5].groupby("unit")["s11"].mean().mean()
             - train[train["RUL"] >= 150].groupby("unit")["s11"].mean().mean())
    wear_cycles = noise / (drift / 145)   # wear happens over the last ~150 cycles

    return f"""
<section>
  <h2 class="step">Step 3 · Metrics &amp; features <span class="vi-h">Bước 3 · Thước đo &amp; feature</span></h2>
  <table class="grid">
    <tr><th>Metric</th><th>Question it answers · Trả lời câu hỏi gì</th></tr>
    <tr><td><b>MAE</b></td><td>How many cycles off, on average?<span class="vi">Trung bình lệch bao nhiêu chu kỳ (dễ giải thích nhất).</span></td></tr>
    <tr><td><b>RMSE</b></td><td>Squares each error before averaging → big misses weigh more. RMSE ≫ MAE ⇒ some large errors.<span class="vi">Bình phương rồi mới lấy trung bình → phạt nặng lỗi lớn; căn chỉ để đưa đơn vị về chu kỳ.</span></td></tr>
    <tr><td><b>NASA score</b></td><td>Asymmetric: late prediction (machine fails first) costs more than early.<span class="vi">Bất đối xứng: đoán muộn (máy hỏng trước) bị phạt nặng hơn đoán sớm.</span></td></tr>
  </table>
  {img_nasa}
  {caption(f"Same 20-cycle error: early → penalty {early20:.1f}, late → <b>{late20:.1f}</b>. All three metrics are kept for every later model (trees, LSTM).",
           "Cùng lệch 20 chu kỳ, đoán muộn bị phạt gần gấp đôi. Ba metric dùng xuyên suốt mọi model sau này.")}

  <p class="formula">14 sensors × window N∈{{10,30}} × <b>mean</b> (level) · <b>std</b> (volatility) · <b>slope</b> (trend) = 84 features</p>
  {img_feat}
  <ul>
    {bi(f"One reading is noisy (σ ≈ {noise:.2f}) — as large as ~{wear_cycles:.0f} cycles of wear. Averaging N cycles cuts noise by √N.",
        "Một lần đo rất nhiễu, bằng mức mòn của cả chục chu kỳ → lấy trung bình N chu kỳ giảm nhiễu √N lần.")}
    {bi("<b>slope</b> = speed of wear: jumps ~3× in the last ~40 cycles. Two engines at the same level but different slope have very different RUL.",
        "slope = tốc độ xuống cấp, tăng vọt ở ~40 chu kỳ cuối → cùng mức cảm biến nhưng slope khác thì RUL khác hẳn.")}
    {bi("Longer window = smoother but ~N/2 cycles late → short (10) + long (30). Past cycles only, inside each engine → no leakage.",
        "Cửa sổ dài mượt hơn nhưng trễ ~N/2 chu kỳ → dùng cả 10 và 30. Chỉ dùng quá khứ, tính riêng từng máy → không rò rỉ.")}
  </ul>
</section>"""


def page_step3b():
    res, by_bin, pipes = step3_results()
    df, feats, tr, va, tu, vu = step3_data()
    roll = res.loc["Linear · 84 window features", "RMSE"]
    raw = res.loc["Linear · 14 raw sensors", "RMSE"]

    # Same Linear Regression, raw sensors vs. window features, on 3 validation engines
    show = vu[:3]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.6), sharey=True)
    per_eng = {}
    for ax, u in zip(axes, show):
        d = va[va["unit"] == u]
        p_raw = np.clip(pipes["raw"].predict(d[SENSORS]), 0, RUL_CAP)
        p_roll = np.clip(pipes["roll"].predict(d[feats]), 0, RUL_CAP)
        per_eng[u] = (rmse(d["RUL_capped"], p_raw), rmse(d["RUL_capped"], p_roll))
        ax.plot(d["cycle"], p_raw, color="0.72", linewidth=0.9, label=f"raw ({per_eng[u][0]:.1f})")
        ax.plot(d["cycle"], p_roll, color="black", linewidth=1.1, label=f"window ({per_eng[u][1]:.1f})")
        ax.plot(d["cycle"], d["RUL_capped"], color="black", linewidth=2.4, linestyle="--", label="true")
        ax.set_title(f"engine {u}", fontsize=10)
        ax.set_xlabel("cycle", fontsize=9)
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("RUL")
    fig.suptitle("Same Linear Regression, only the features differ (legend: RMSE per engine)", fontsize=10)
    img_eng = fig_to_img(fig)
    worse = [u for u, (a, b) in per_eng.items() if b > a]

    fig, ax = plt.subplots(figsize=(7, 2.3))
    ax.bar(by_bin.index.astype(str), by_bin["mean"], color=["black" if v > 0 else "white" for v in by_bin["mean"]],
           edgecolor="black")
    for i, (v, n) in enumerate(zip(by_bin["mean"], by_bin["count"])):
        ax.text(i, v + (0.8 if v > 0 else -0.8), f"{v:+.0f}", ha="center", va="bottom" if v > 0 else "top", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(by_bin["mean"].min() * 1.5, by_bin["mean"].max() * 1.35)
    ax.set_xlabel("true RUL (cycles)")
    ax.set_ylabel("mean error (pred − true)")
    ax.set_title("Where does the model err?  black = LATE (dangerous) · white = early")
    img_err = fig_to_img(fig, "84%")

    tbl = "".join(f"<tr><td style='text-align:left'>{n}</td><td>{r.RMSE:.1f}</td><td>{r.MAE:.1f}</td>"
                  f"<td>{r.NASA:.1f}</td></tr>" for n, r in res.iterrows())
    late = by_bin.loc[["26–50", "51–75"], "mean"].mean()
    healthy_share = by_bin.loc["125", "count"] / by_bin["count"].sum()
    return f"""
<section>
  <h2 class="step">Step 3 · Linear baseline results <span class="vi-h">Bước 3 · Kết quả model tuyến tính</span></h2>
  <table class="grid num">
    <tr><th>Model (validation, 20 engines)</th><th>RMSE</th><th>MAE</th><th>NASA score / row</th></tr>{tbl}
  </table>
  <ul>
    {bi(f"Using sensors at all: 42 → {raw:.0f}. Window features on top: <b>{raw:.1f} → {roll:.1f}</b> (−{1 - roll / raw:.0%}) with the <i>same</i> model.",
        f"Dùng cảm biến: 42 → {raw:.0f}. Thêm feature cửa sổ: giảm thêm {1 - roll / raw:.0%} với cùng một model → feature quan trọng hơn chọn model.")}
    {bi("Model = Pipeline(scaler, Linear Regression): 84 weights + 1 intercept fitted by least squares on train only. Predictions clipped to [0, 125].",
        "Model = scaler + Linear Regression: tìm 84 hệ số + 1 hệ số tự do, chỉ học trên train; dự đoán cắt về [0, 125].")}
  </ul>
  {img_eng}
  <ul>
    {bi("Window features: smoother, and reach 0 at failure; raw sensors still say ~20 cycles left when engine 1 fails.",
        "Feature cửa sổ mượt hơn và về 0 đúng lúc hỏng; cảm biến thô vẫn báo còn ~20 chu kỳ khi máy 1 hỏng.")}
    {bi(f"Not better on every engine (engine {', '.join(map(str, worse))}: raw wins) → judge on all 20 engines, never on one.",
        "Không thắng trên mọi máy → phải đánh giá trên cả 20 động cơ, không kết luận từ 1 máy.")}
  </ul>
  {img_err}
  <ul>
    {bi(f"Healthy engines: ~{-by_bin.loc['125', 'mean']:.0f} cycles early (harmless). RUL 26–75, where decisions are made: <b>~{late:.0f} cycles late</b>.",
        f"Máy khỏe: đoán sớm ~{-by_bin.loc['125', 'mean']:.0f} (vô hại). Vùng RUL 26–75, nơi ra quyết định: đoán muộn ~{late:.0f} chu kỳ.")}
    {bi("Cause: wear accelerates (curve), a linear model draws a straight line. Train ≈ validation error → <b>underfitting</b> → Step 4: non-linear trees.",
        "Nguyên nhân: mòn tăng tốc theo đường cong, model tuyến tính chỉ vẽ đường thẳng; train ≈ val → underfit → bước 4 dùng model cây.")}
    {bi(f"{healthy_share:.0%} of validation rows are healthy (RUL = 125) → one RMSE number is dominated by the least important rows.",
        f"{healthy_share:.0%} số dòng là máy khỏe → một con số RMSE bị chi phối bởi những dòng ít quan trọng nhất.")}
  </ul>
</section>"""


@lru_cache(maxsize=None)
def step3_scaling_and_ridge():
    df, feats, tr, va, tu, vu = step3_data()
    y_tr, y_va = tr["RUL_capped"], va["RUL_capped"]
    score = lambda p: rmse(y_va, np.clip(p, 0, RUL_CAP))

    exp = {}
    exp["lr"] = (score(make_pipeline(StandardScaler(), LinearRegression()).fit(tr[feats], y_tr).predict(va[feats])),
                 score(LinearRegression().fit(tr[feats], y_tr).predict(va[feats])))
    exp["ridge"] = (score(make_pipeline(StandardScaler(), Ridge(RIDGE_ALPHA)).fit(tr[feats], y_tr).predict(va[feats])),
                    score(Ridge(RIDGE_ALPHA).fit(tr[feats], y_tr).predict(va[feats])))
    # Scaling validation with ITS OWN mean/std (what a Pipeline prevents), on engines close to failure
    m = make_pipeline(StandardScaler(), LinearRegression()).fit(tr[feats], y_tr)
    late = va[va["RUL_capped"] <= 30]
    p_ok = np.clip(m.predict(late[feats]), 0, RUL_CAP)
    p_bad = np.clip(m[-1].predict(StandardScaler().fit_transform(late[feats])), 0, RUL_CAP)
    exp["own"] = (rmse(late["RUL_capped"], p_ok), rmse(late["RUL_capped"], p_bad),
                  late["RUL_capped"].mean(), p_ok.mean(), p_bad.mean())

    alphas = [0.1, 1, 10, 100, 1_000, 10_000]
    sweep = [score(make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(tr[feats], y_tr).predict(va[feats]))
             for a in alphas]

    # Bootstrap engines 20x (same seed and procedure as notebook 03) and track 4 near-duplicate coefficients
    coefs = ["s9_mean30", "s14_mean30", "s9_mean10", "s14_mean10"]
    rng = np.random.default_rng(42)
    runs = {"Linear Regression": [], f"Ridge (α={RIDGE_ALPHA})": []}
    for _ in range(20):
        units = rng.choice(tu, size=len(tu), replace=True)
        d = pd.concat([tr[tr["unit"] == u] for u in units])
        for name, model in [("Linear Regression", LinearRegression()), (f"Ridge (α={RIDGE_ALPHA})", Ridge(RIDGE_ALPHA))]:
            p = make_pipeline(StandardScaler(), model).fit(d[feats], d["RUL_capped"])
            runs[name].append(pd.Series(p[-1].coef_, index=feats)[coefs])
    runs = {k: pd.DataFrame(v) for k, v in runs.items()}
    return exp, alphas, sweep, coefs, runs


def page_step3c():
    exp, alphas, sweep, coefs, runs = step3_scaling_and_ridge()
    lr_name, rg_name = list(runs)

    fig, ax = plt.subplots(figsize=(7, 2.1))
    ax.semilogx(alphas, sweep, "o-", color="black")
    ax.axhspan(min(sweep), min(sweep) * 1.02, color="0.85", label="within 2% of best")
    ax.axvline(RIDGE_ALPHA, color="black", linestyle=":", linewidth=1)
    ax.text(RIDGE_ALPHA * 1.15, max(sweep) * 0.97, f"chosen α = {RIDGE_ALPHA}", fontsize=8, va="top")
    ax.set_xlabel("α (log scale)")
    ax.set_ylabel("val RMSE")
    ax.set_title("Choosing Ridge α on validation")
    ax.legend(fontsize=8, loc="upper left")
    img_alpha = fig_to_img(fig, "80%")

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.6), sharey=True)
    labels = [c.replace("_", "\n") for c in coefs]
    for ax, (name, C) in zip(axes, runs.items()):
        ax.boxplot([C[c] for c in coefs], tick_labels=labels, widths=0.55,
                   medianprops={"color": "black", "linewidth": 1.5})
        ax.axhline(0, color="0.5", linewidth=0.8)
        ax.set_title(name, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("coefficient\n(standardized)")
    fig.suptitle("Coefficients over 20 bootstrap re-trainings: taller box = less stable", fontsize=10)
    img_coef = fig_to_img(fig)

    lr_std = runs[lr_name].std()
    rg_std = runs[rg_name].std()
    lr_mean = runs[lr_name].mean()
    own_ok, own_bad, true_m, ok_m, bad_m = exp["own"]
    return f"""
<section>
  <h2 class="step">Step 3 · Scaling, Pipeline &amp; Ridge <span class="vi-h">Bước 3 · Chuẩn hóa, Pipeline &amp; Ridge</span></h2>
  <table class="grid num">
    <tr><th>Experiment (validation RMSE)</th><th>Done right</th><th>Done wrong</th></tr>
    <tr><td style="text-align:left">Linear Regression: with vs. without scaling</td><td>{exp["lr"][0]:.1f}</td><td>{exp["lr"][1]:.1f}</td></tr>
    <tr><td style="text-align:left">Ridge α={RIDGE_ALPHA}: with vs. without scaling</td><td>{exp["ridge"][0]:.1f}</td><td>{exp["ridge"][1]:.1f}</td></tr>
    <tr><td style="text-align:left">Engines near failure (RUL ≤ 30): scale with <i>train</i> stats vs. their <i>own</i> stats</td><td>{own_ok:.1f}</td><td><b>{own_bad:.1f}</b></td></tr>
  </table>
  <ul>
    {bi("Plain regression: scaling changes nothing. Ridge penalises w² → small-unit features (slope ≈ 0.01) need large w and get shrunk unfairly; scaling puts all features on one scale. Trees do not need it.",
        "Hồi quy thường: không đổi. Ridge phạt w² → feature đơn vị nhỏ (slope) bị phạt oan; chuẩn hóa đưa mọi feature về cùng thang. Model cây không cần.")}
    {bi(f"Scaler mean/std are <i>learned</i> → part of the model → fit on train only. Wrong way: engines with true RUL ≈ {true_m:.0f} predicted ≈ <b>{bad_m:.0f}</b> (right way ≈ {ok_m:.0f}) — no error is raised.",
        f"Mean/std của scaler là thứ học được → là một phần của model, chỉ học từ train. Làm sai: máy sắp hỏng bị báo còn ~{bad_m:.0f} chu kỳ, mà code không báo lỗi.")}
    {bi("<span class='mono'>Pipeline</span> = scaler + model as one object: cannot be fit on validation by mistake, refits per CV fold, saved as one file (dashboard loads it).",
        "Pipeline gói scaler + model thành một khối: không thể lỡ fit trên validation, tự fit lại mỗi fold, lưu thành 1 file.")}
  </ul>
  {img_alpha}
  {img_coef}
  <ul>
    {bi(f"Multicollinearity: s9_mean30 and s9_mean10 get opposite signs (≈ {lr_mean['s9_mean30']:+.0f} / {lr_mean['s9_mean10']:+.0f}) and s14_mean30 flips sign between re-trainings.",
        "Đa cộng tuyến: các feature trùng thông tin nhận hệ số trái dấu, đổi dấu sau mỗi lần train → không đọc được.")}
    {bi(f"Ridge (loss + α·Σw²) prefers small, shared weights: coefficient spread drops ~{(lr_std / rg_std).mean():.0f}× at almost the same RMSE. α chosen as the largest within 2% of the best.",
        "Ridge chọn hệ số nhỏ, chia đều → độ dao động giảm vài lần, RMSE gần như không đổi. Chọn α lớn nhất trong 2% so với tốt nhất.")}
    {bi("No score gain is expected: Ridge fights overfitting, the problem here is underfitting. Same L2 idea returns as weight decay in the LSTM (Step 5).",
        "Ridge chống overfit, còn vấn đề ở đây là underfit nên không tăng điểm. Ý tưởng L2 quay lại ở bước 5 (weight decay).")}
  </ul>
</section>"""


CSS = """
@page { size: A4; margin: 14mm 15mm 14mm 15mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; color: #000; line-height: 1.35; margin: 0; }
section { page-break-after: always; }
section:last-child { page-break-after: auto; }
h1 { font-size: 20pt; margin: 0 0 2mm; }
h2 { font-size: 13pt; margin: 5mm 0 2mm; border-bottom: 1.5px solid #000; padding-bottom: 1mm; }
h2.step:first-child { margin-top: 0; }
h3 { font-size: 11pt; margin: 3mm 0 1.5mm; }
.sub { font-size: 12pt; margin: 0 0 5mm; }
.vi { display: block; font-style: italic; color: #555; font-size: 9pt; }
.vi-h { font-weight: normal; font-style: italic; color: #555; font-size: 0.8em; margin-left: 2mm; }
ul, ol { margin: 1.5mm 0 3mm; padding-left: 6mm; }
li { margin-bottom: 1.5mm; }
img { display: block; margin: 2mm auto; }
.cap { margin: 0 0 3mm; }
.boxes { display: flex; gap: 4mm; }
.box { flex: 1; border: 1px solid #000; padding: 2.5mm 3mm; }
.box ul { margin-bottom: 0; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0 3mm; }
table.pipe td { border-bottom: 1px solid #bbb; padding: 1.4mm 2mm; vertical-align: top; }
table.pipe td.n { width: 8mm; font-weight: bold; text-align: center; }
table.pipe td.st { width: 24mm; text-align: right; white-space: nowrap; }
table.grid th, table.grid td { border: 1px solid #000; padding: 1.2mm 2mm; text-align: left; vertical-align: top; }
table.grid th { background: #e6e6e6; }
table.num td, table.num th { text-align: center; }
ol.key li { margin-bottom: 2.5mm; }
.mono { font-family: Consolas, monospace; font-size: 9.5pt; }
.formula { font-family: Consolas, monospace; text-align: center; border: 1px dashed #000; padding: 1.5mm; margin: 1mm 0 2mm; }
.setup { font-size: 9pt; color: #333; margin: 0 0 1mm; }
"""

PAGES = [page_overview, page_step0_1a, page_step1b, page_step1c, page_step2a, page_step2b,
         page_step3a, page_step3b, page_step3c]


def find_browser():
    for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"]:
        if Path(p).exists():
            return p
    raise FileNotFoundError("Edge/Chrome not found: open the HTML and print to PDF manually.")


def main():
    body = "\n".join(p() for p in PAGES)
    html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f"<title>Predictive Maintenance – Interview Report</title><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")
    HTML_OUT.write_text(html, encoding="utf-8")
    PDF_OUT.unlink(missing_ok=True)
    subprocess.run([find_browser(), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF_OUT}", HTML_OUT.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):   # Edge may hand off to a background process and return early
        if PDF_OUT.exists() and PDF_OUT.stat().st_size > 0:
            break
        time.sleep(0.5)
    else:
        raise RuntimeError(f"PDF not created. Open {HTML_OUT} in a browser and print to PDF.")
    print("Wrote", PDF_OUT)


if __name__ == "__main__":
    main()
