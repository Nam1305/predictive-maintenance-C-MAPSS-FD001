# Fleet Health Monitor: dashboard mô phỏng Predictive Maintenance

Dashboard mô phỏng một fleet engine chạy song song, mỗi tick = 1 cycle. Sensor thay đổi theo thời gian,
model dự đoán RUL liên tục, engine nào RUL dự đoán chạm ngưỡng thì chuyển vàng/đỏ để báo nên bảo trì.

## Chạy

```bash
pip install fastapi uvicorn          # thêm vào môi trường đang dùng cho notebook
python -m uvicorn app.backend.main:app --reload --port 8000   # chạy từ thư mục gốc project
```

Mở http://localhost:8000. Tài liệu API tự sinh có ở http://localhost:8000/docs.
Thêm `#E06` vào cuối link để mở thẳng bảng chi tiết của engine E06.

Lần chạy đầu, server tự train các model cho dashboard rồi lưu vào `models/dashboard_*` (lần sau load luôn).
Nên train trước 1 lần cho khỏi chờ lúc khởi động (~1 phút, phần lớn là LSTM; cuối cùng in val RMSE để so với notebook):

```bash
python -m app.backend.dashboard_models
```

## Các model trên dashboard

| Model | Bước | Input | Val RMSE (20 engine) | Test RMSE (100 engine) |
|---|---|---|---|---|
| Linear Regression (rolling window) | 3 | 84 feature mean/std/slope, cửa sổ 10 và 30 | 14.8 | – |
| **Gradient Boosting** (mặc định) | 4 | cùng 84 feature | **11.5** | **14.1** |
| LSTM ensemble (3 seed) | 5 | sequence 30 cycle × 14 sensor đã standardize | 11.9 | 15.0 |
| Mock | – | RUL thật + nhiễu (chỉ để demo UI, không đưa vào so sánh) | – | – |

**Vì sao không dùng thẳng `04_gb_tuned.joblib` và `05_lstm_ensemble.pt`?** Hai file đó được train lại trên cả
100 engine để chấm tập test, tức là đã thấy 20 validation engine mà dashboard đang replay (leakage).
`dashboard_models.py` train lại đúng như phần validation của notebook (GB: cùng hyperparameter, 80 train engine;
LSTM: 70 fit engine + early stopping 10 engine, seed 42/0/1) và cho đúng val RMSE của notebook (11.46 và 11.92).

**Một đường tính feature duy nhất.** Feature lúc backfill lịch sử và lúc dự đoán live đều tính bằng numpy
(`_features_at` trong `predictors.py`). Nếu backfill dùng pandas còn live dùng numpy, hai bên lệch ~1e-10:
Linear không sao nhưng GB đổi nhánh cây ở ~10% cycle (sensor C-MAPSS có giá trị rời rạc nên feature hay trùng
đúng ngưỡng chia), khiến biểu đồ và số live lệch nhau tới 1 cycle. Val RMSE của GB theo đường numpy vẫn 11.46.

## Dữ liệu mô phỏng lấy từ đâu

Đây **không phải số bịa**. Mỗi engine phát lại (replay) đúng lịch sử sensor thật của 1 unit trong `train_FD001`,
và chỉ lấy từ **validation units**, tức 20 engine model chưa thấy lúc train. Nhờ vậy:
- dự đoán trên dashboard trung thực, giống như gặp engine mới ngoài thực tế;
- biết được RUL thật ở mọi cycle, nên so sánh được dự đoán với thực tế (tick "Hiện RUL thật").

Khi engine được bảo trì hoặc bị hỏng, slot đó nằm xưởng `downtime` tick rồi chạy lại với 1 unit khác.

## Cấu trúc

```
app/
├── backend/
│   ├── main.py         ← FastAPI: API + vòng lặp mô phỏng nền + phục vụ frontend
│   ├── simulator.py    ← Fleet, Engine, ReplaySource, Policy (ngưỡng, chi phí), so sánh model
│   ├── predictors.py   ← các model dự đoán RUL, dạng plug-in
│   └── dashboard_models.py ← train GB + LSTM cho dashboard (không leakage), kiểm tra khớp notebook
└── frontend/           ← HTML/CSS/JS thuần, biểu đồ SVG tự vẽ, không cần build và không cần mạng
```

## Giao diện (phong cách màn hình nhà máy)

- **Phong cách ISA-101 (High Performance HMI):** nền xám trung tính; trạng thái bình thường để màu xám,
  chỉ bất thường mới có màu (vàng ▲ cảnh báo, đỏ ◆ nên bảo trì, xanh ■ đang bảo trì, đỏ sẫm ✖ hỏng).
  Mỗi mức có hình riêng nên người mù màu vẫn phân biệt được.
- **Icon engine:** turbofan nhìn chính diện, cánh quạt quay theo tốc độ mô phỏng, đứng yên khi bảo trì/hỏng, viền và huy hiệu đổi theo trạng thái.
- **Cấu trúc nhà máy:** engine gom theo Line (4 engine/line: E01–E04 → Line A, mã A-01…). Chỉ map ở frontend,
  API vẫn dùng slot `E01`… Tên nhà máy, mã site, số engine mỗi line sửa ở hằng số `PLANT`, `PER_LINE` đầu `frontend/app.js`.
- **Panel Demo:** nút chạy/dừng, tốc độ, số engine, chọn model, "Hiện RUL thật" gom vào 1 panel thu gọn được.
  Khi chuyển sang dữ liệu thật thì bỏ panel này và badge `SIMULATION` trên header.
- Tên trên header (wordmark) là chữ dựng bằng CSS, sửa ở `frontend/index.html` và `PLANT.company` trong `frontend/app.js`.

## So sánh model trên 1 engine

Bấm vào thẻ engine → panel **So sánh model trên engine này**: cùng lịch sử sensor, mỗi model 1 đường
(màu cố định theo model), đường đứt nét là RUL thật. Rê chuột lên biểu đồ để xem giá trị từng cycle.
Bên dưới là nhận xét tự động và bảng chỉ số (mở "Cách đọc bảng này" để xem định nghĩa từng cột).
Nút **Dùng** trong bảng đổi model đang ra quyết định cho cả fleet.

Chỉ số tính ở backend (`Fleet._compare_stats`), sai số = dự đoán − RUL thật (cap 125), dương = đoán muộn:
RMSE cả đời, RMSE vùng RUL thật ≤ 50, bias, % cycle đoán muộn, độ rung, cycle báo đỏ lần đầu và RUL thật lúc đó.
Dự đoán của các model khác chỉ được tính khi mở chi tiết (lần đầu batch cả lịch sử, sau đó chỉ cycle mới),
nên mô phỏng vẫn chỉ chạy model đang chọn ở mỗi tick.

## Cắm thêm model

Mọi model đều có cùng giao diện trong `predictors.py`:

```python
class BasePredictor:
    name, label, short, description
    min_history = 1        # số cycle tối thiểu trước khi dự đoán được
    compare = True         # có đưa vào bảng so sánh không
    metrics_key = None     # tên dòng trong reports/results/05_*_metrics.csv
    def predict(self, history, context) -> float: ...       # RUL ở dòng cuối
    def predict_all(self, history, context) -> np.ndarray: ... # RUL ở mọi dòng (nên override cho nhanh)
```

`history` gồm các cycle đã chạy của 1 engine (cột `cycle` + 14 sensor), dòng cuối là cycle hiện tại.
Viết class mới, thêm vào `build_registry()`, khởi động lại server là model hiện trong dropdown và bảng so sánh.
Thêm màu cho model mới ở `MODEL_COLORS` đầu `frontend/app.js`.

## API

| Method | Path | Dùng để |
|---|---|---|
| GET | `/api/fleet` | Snapshot cả fleet: KPI, từng engine, 40 sự kiện gần nhất |
| GET | `/api/engines/{slot}` | Lịch sử sensor + RUL dự đoán/thật của 1 engine, kèm `compare`: dự đoán và chỉ số của mọi model |
| POST | `/api/engines/{slot}/maintain` | Dừng máy bảo trì |
| GET | `/api/sim/state` | Đang chạy/dừng, tốc độ, model, chính sách, KPI |
| POST | `/api/sim/control` | `{"action": "start" \| "pause" \| "step" \| "reset" \| "speed", "speed": 5, "fleet_size": 12}` |
| POST | `/api/sim/policy` | `{"warning_rul": 60, "critical_rul": 25, "auto_maintain": true, "cost_planned": 1, "cost_failure": 10}` |
| GET | `/api/models` | Danh sách model đã đăng ký + model đang dùng |
| POST | `/api/models/active` | `{"model": "gradient_boosting"}` (hoặc `linear_rolling`, `lstm`, `mock`) |
| POST | `/api/predict` | **Điểm tích hợp:** `{"model": "...", "history": [{"cycle": 1, "s2": 642.3, ...}, ...]}` → `{"pred_rul", "status"}` |

`/api/predict` không phụ thuộc mô phỏng: khi có dữ liệu thật thì hệ thống khác gửi lịch sử sensor lên là nhận về RUL + mức cảnh báo.

## Sau này: chuyển sang dữ liệu thật

Thay `ReplaySource` trong `simulator.py` bằng một nguồn có cùng các hàm `history()`, `current()`, `next_reading()`
(vd. đọc từ database hoặc MQTT). Phần dự đoán, cảnh báo, API và frontend giữ nguyên.
Lưu ý: dữ liệu thật không có RUL thật, nên ẩn các ô "RUL thật" và "Sai số" đi.

## Các ý nằm trên dashboard (để kể khi phỏng vấn)

- **Hysteresis:** đã lên đỏ thì RUL phải vượt ngưỡng + 5 mới hạ xuống, tránh đèn nhấp nháy khi dự đoán dao động quanh ngưỡng.
- **Sensor strip / σ:** mỗi ô là độ lệch (trung bình 10 cycle gần nhất) so với lúc engine còn khoẻ (RUL > 125),
  tính theo chiều xuống cấp (↑ hoặc ↓, lấy từ dấu tương quan với RUL).
- **Trade-off chi phí:** ngưỡng thấp thì ít "cycle bỏ phí" nhưng dễ hỏng đột ngột, ngưỡng cao thì ngược lại.
  Bước 7 (GB, chi phí hỏng = 10× bảo trì): θ* = 11, bỏ phí TB 10 cycle, 0/20 hỏng, rẻ hơn bảo trì định kỳ 34%.
