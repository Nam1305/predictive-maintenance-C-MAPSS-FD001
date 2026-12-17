"""Đóng gói dashboard thành web TĨNH (chỉ HTML/JS/JSON) để host miễn phí, không cần server Python.

Chạy từ thư mục gốc project (cần môi trường có torch, giống lúc chạy server):
    python deploy/build_static.py            # chỉ build ra deploy/hf_static/
    python deploy/build_static.py --upload   # build rồi upload lên Hugging Face Space loại "static" (miễn phí)

Ý tưởng: mô phỏng chỉ replay 20 validation unit CỐ ĐỊNH của train_FD001, nên mọi dự đoán của mọi model
tính trước được hết. Script này dùng CHÍNH backend thật (build_registry + Fleet._predict) để dự đoán
từng cycle của từng unit, lưu vào data.json. Trên trình duyệt, deploy/sim.js chạy lại logic của
simulator.py (tick, ngưỡng, hysteresis, bảo trì, chi phí) và tra số dự đoán trong data.json.
→ Số trên dashboard tĩnh giống hệt bản có server, chỉ khác là không gọi được /api/predict với dữ liệu mới.
"""
from __future__ import annotations

import dataclasses
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))           # để import được package app
sys.path.insert(0, str(ROOT / "src"))   # để import được package pm

from app.backend.predictors import build_registry  # noqa: E402
from app.backend.simulator import Engine, Fleet, Policy, ReplaySource  # noqa: E402
from pm.data import RUL_CAP, SENSORS  # noqa: E402

DEPLOY = ROOT / "deploy"
FRONTEND = ROOT / "app" / "frontend"
OUT = DEPLOY / "hf_static"

# README có YAML header: Hugging Face đọc để biết đây là Space tĩnh (miễn phí, không cần PRO)
SPACE_README = """---
title: Predictive Maintenance Dashboard
emoji: 🛠️
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
pinned: false
---

# Fleet Health Monitor: Predictive Maintenance (NASA C-MAPSS FD001)

Dashboard mô phỏng một fleet engine, replay dữ liệu sensor thật của 20 validation engine trong C-MAPSS FD001.
Dự đoán RUL của từng model (Linear, Gradient Boosting, LSTM ensemble) được tính trước bằng chính các model đã train,
mô phỏng (tick, ngưỡng cảnh báo, bảo trì, chi phí) chạy trực tiếp trên trình duyệt.
"""


def export_data(fleet: Fleet) -> dict:
    """Dự đoán của mọi model cho mọi cycle của 20 validation unit, cùng dữ liệu sensor để vẽ biểu đồ."""
    units = {}
    for u, df in fleet.units.items():
        # Engine đặt ở cycle cuối → history = cả đời engine; _predict(backfill=True) dự đoán MỌI cycle,
        # dòng i chỉ nhìn dữ liệu tới cycle i (giống hệt lúc mô phỏng chạy live trên server)
        e = Engine(slot="X", unit=u, source=ReplaySource(df, len(df) - 1))
        preds = {}
        for name in fleet.predictors:
            fleet._predict(e, backfill=True, model=name)
            cache = e.preds[name]
            preds[name] = [cache[int(c)] for c in df["cycle"]]
        units[str(u)] = {
            "cycle": df["cycle"].astype(int).tolist(),
            "rul": df["RUL"].astype(int).tolist(),                     # RUL thật (chưa cap)
            "s": {s: df[s].round(4).tolist() for s in SENSORS},       # sensor gốc, làm tròn như API
            "pred": preds,
        }
        print(f"  unit {u}: {len(df)} cycle")
    return {
        "meta": {"sensors": SENSORS, "sensor_meta": fleet.sensor_meta, "rul_cap": RUL_CAP},
        "models": [p.info() for p in fleet.predictors.values()],
        "default_model": fleet.model,
        "policy": dataclasses.asdict(Policy()),
        "units": units,
    }


def main():
    if OUT.exists():
        shutil.rmtree(OUT)   # xoá bản cũ, không sót file thừa
    OUT.mkdir(parents=True)

    print("Load model + dữ liệu (giống lúc server khởi động)...")
    fleet = Fleet(build_registry())
    print(f"Model: {list(fleet.predictors)}")
    data = export_data(fleet)
    # separators gọn: bỏ khoảng trắng → file nhỏ hơn, điện thoại tải nhanh hơn
    (OUT / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Frontend giữ nguyên, chỉ copy sang
    for f in ("app.js", "charts.js", "style.css"):
        shutil.copy2(FRONTEND / f, OUT / f)
    shutil.copy2(DEPLOY / "sim.js", OUT / "sim.js")

    # index.html: đường dẫn /static/... → tương đối (bản tĩnh không có route /static),
    # và nạp sim.js TRƯỚC app.js để nó kịp thay fetch("/api/...") bằng mô phỏng trên trình duyệt
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    html = html.replace('"/static/', '"')
    html, n = re.subn(r'(\s*)<script src="charts\.js', r'\1<script src="sim.js"></script>\1<script src="charts.js', html, count=1)
    if n != 1:
        raise SystemExit("Không tìm thấy thẻ <script> charts.js trong index.html để chèn sim.js")
    (OUT / "index.html").write_text(html, encoding="utf-8")
    (OUT / "README.md").write_text(SPACE_README, encoding="utf-8")

    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"OK: {len(list(OUT.iterdir()))} file, {size:.1f} MB -> {OUT}")


def upload():
    """Đẩy deploy/hf_static lên Space (cần `hf auth login` trước).

    Không dùng lệnh `hf upload`: lệnh đó luôn gọi create_repo trước, mà HF trả 402 (đòi PRO) cho
    repo Space không khai báo SDK static, kể cả khi Space đã tồn tại. upload_folder chỉ upload, không tạo repo.
    """
    from huggingface_hub import HfApi

    commit = HfApi().upload_folder(repo_id=SPACE_ID, repo_type="space", folder_path=OUT,
                                   commit_message="Deploy static dashboard")
    print(f"Đã upload: {commit.commit_url}")
    print(f"Link dashboard: https://{SPACE_ID.replace('/', '-').lower()}.static.hf.space")


SPACE_ID = "PhamHoangNam/pm-dashboard"   # Space static đã tạo sẵn trên Hugging Face

if __name__ == "__main__":
    main()
    if "--upload" in sys.argv:   # python deploy/build_static.py --upload → build xong upload luôn
        upload()
