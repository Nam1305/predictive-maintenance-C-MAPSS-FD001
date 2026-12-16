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

Lần chạy đầu, server tự train Linear Regression (bước 3) mất khoảng 3 giây rồi lưu ở `models/dashboard_linear_rolling.joblib`.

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
│   ├── simulator.py    ← Fleet, Engine, ReplaySource, Policy (ngưỡng, chi phí)
│   └── predictors.py   ← các model dự đoán RUL, dạng plug-in
└── frontend/           ← HTML/CSS/JS thuần, biểu đồ SVG tự vẽ, không cần build và không cần mạng
```

## Cắm model mới (bước 4, 5)

Mọi model đều có cùng giao diện trong `predictors.py`:

```python
class BasePredictor:
    name, label, description
    min_history = 1                              # LSTM: = độ dài sequence
    def predict(self, history: pd.DataFrame, context: dict) -> float: ...
```

`history` gồm các cycle đã chạy của 1 engine (cột `cycle` + 14 sensor), dòng cuối là cycle hiện tại.

- **Tree model (bước 4):** chỉ cần `joblib.dump(model, "models/tree.joblib")` với cùng 84 feature rolling window
  như bước 3. Khởi động lại server là model tự hiện trong dropdown (đã đăng ký sẵn `JoblibPredictor`).
- **LSTM (bước 5):** viết `LSTMPredictor(BasePredictor)`, đặt `min_history = seq_len`, load `models/lstm.pt`,
  chuẩn hoá sensor giống lúc train, rồi thêm vào `build_registry()`.

`last_row_features()` tính feature rolling cho dòng cuối bằng numpy và đã kiểm tra khớp với
`add_rolling_features()` (sai lệch < 1e-10), nên model train trong notebook dùng được ngay trên dashboard.

## API

| Method | Path | Dùng để |
|---|---|---|
| GET | `/api/fleet` | Snapshot cả fleet: KPI, từng engine, 40 sự kiện gần nhất |
| GET | `/api/engines/{slot}` | Lịch sử sensor + RUL dự đoán/thật của 1 engine |
| POST | `/api/engines/{slot}/maintain` | Dừng máy bảo trì |
| GET | `/api/sim/state` | Đang chạy/dừng, tốc độ, model, chính sách, KPI |
| POST | `/api/sim/control` | `{"action": "start" \| "pause" \| "step" \| "reset" \| "speed", "speed": 5, "fleet_size": 12}` |
| POST | `/api/sim/policy` | `{"warning_rul": 60, "critical_rul": 25, "auto_maintain": true, "cost_planned": 1, "cost_failure": 10}` |
| GET | `/api/models` | Danh sách model đã đăng ký + model đang dùng |
| POST | `/api/models/active` | `{"model": "linear_rolling"}` |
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
- **Trade-off chi phí:** ngưỡng thấp thì ít "cycle bỏ phí" nhưng dễ hỏng đột ngột, ngưỡng cao thì ngược lại. Bước 7 sẽ tối ưu ngưỡng này.
