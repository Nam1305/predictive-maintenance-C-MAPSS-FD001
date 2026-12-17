# Ôn phỏng vấn: Predictive Maintenance

Đọc cùng `GLOSSARY.md` (thuật ngữ) và `reports/print/interview_report.pdf` (bản in theo từng notebook).
Mọi con số dưới đây đều lấy từ `reports/results/` và đã chạy lại được.

## 1. Kể project trong 2 phút

Thứ tự: *vấn đề → dữ liệu → cách làm → kết quả → quyết định → bài học*. Bản tiếng Anh để nói nguyên văn:

> **Problem.** In a plant you can run a machine until it breaks, maintain it on a fixed schedule, or maintain it based on its condition. I wanted to build the third option end to end and measure what it is worth in money.
>
> **Data.** I used NASA C-MAPSS FD001: 100 turbofan engines recorded from new until failure, 21 sensors per cycle. Lifetimes range from 128 to 362 cycles, which is exactly why a fixed schedule wastes a lot of life.
>
> **Approach.** I labelled each cycle with its Remaining Useful Life, capped at 125, and split train and validation by engine, because a random row split leaks: it reported RMSE 9 instead of the honest 23. I built rolling-window features (mean, standard deviation and slope over 10 and 30 cycles), then compared a linear baseline, Random Forest, Gradient Boosting tuned with GroupKFold, and an LSTM in PyTorch.
>
> **Result.** Gradient Boosting was best: test RMSE 14.1 against 16.7 for the linear model. The LSTM reached 15.0 and varied a lot between seeds, so with only 100 engines I chose the tree model. SHAP showed that temperature, pressure and core-speed sensors drive the prediction, which matches the EDA.
>
> **Decision.** The part I care most about: I turned the prediction into a stop rule, "stop when predicted RUL is at most θ", and chose θ by cost, with a failure costing ten times a planned stop. On 20 held-out engines, the predictive policy cost 34% less than the best fixed schedule, with zero unplanned failures, and used 95% of engine life instead of 62%.
>
> **Lesson.** The cost curve is asymmetric: stopping five cycles too late costs 84% more, five cycles too early only 3% more. So in deployment I would add a safety margin, and I would pick thresholds by business cost, not by RMSE or F1.

## 2. Ba câu hỏi chuẩn bị thêm (PLAN mục 8)

**Áp dụng vào máy thật ở HOYA, dữ liệu sẽ khác C-MAPSS thế nào?**
- **Ít ca hỏng:** máy thật được bảo trì trước khi hỏng, nên hiếm khi có run-to-failure. Nhãn RUL không tạo trực tiếp được.
- **Nhiều operating condition:** máy chạy nhiều sản phẩm, nhiều recipe. Phải chuẩn hóa sensor theo từng chế độ (giống FD002/FD004), nếu không model học nhầm "đổi recipe" thành "xuống cấp".
- **Dữ liệu bẩn:** thiếu dòng, sensor chết, tần số lấy mẫu khác nhau, đồng hồ lệch giữa các máy.
- **Nhãn hỏng không rõ:** log bảo trì ghi tay, không biết hỏng vì lý do gì hay bảo trì phòng ngừa. Cần làm việc với kỹ sư hiện trường để định nghĩa "hỏng".

**Nhà máy không có dữ liệu chạy tới hỏng thì làm sao?**
- **Anomaly detection** trên dữ liệu lúc máy khỏe: Isolation Forest, autoencoder (lỗi tái tạo tăng = máy lệch khỏi trạng thái bình thường), hoặc control chart theo sensor.
- Dùng **health index** thay cho RUL: điểm 0–1 đo độ lệch so với lúc khỏe, rồi đặt ngưỡng cảnh báo cùng kỹ sư.
- Khi bắt đầu có vài ca hỏng: dùng **survival analysis** (xử lý được dữ liệu bị cắt ngang, censored) trước khi đủ dữ liệu cho regression.

**Triển khai model trong nhà máy cần thêm gì?**
- **Pipeline dữ liệu thời gian thực:** đọc sensor (OPC UA, MQTT), tính rolling feature đúng như lúc train. Dashboard của project đã gặp lỗi này: pandas và numpy lệch 1e-10 làm cây GB rẽ nhánh khác, nên phải dùng **một** đường tính feature duy nhất.
- **Monitoring:** theo dõi **data drift** (phân phối sensor đổi sau khi thay linh kiện, đổi recipe) và sai số khi có nhãn thật.
- **Retrain định kỳ** và versioning model, có validation theo engine trước khi đưa lên.
- **Cảnh báo có hysteresis** (đèn không nhấp nháy quanh ngưỡng) và **biên an toàn** cho ngưỡng dừng máy.
- **Giải thích được:** kèm SHAP của từng cảnh báo để kỹ sư biết sensor nào gây ra.

## 3. Câu hỏi dễ bị hỏi vặn

| Câu hỏi | Ý chính để trả lời |
|---|---|
| Vì sao không chọn LSTM, model "xịn" hơn? | 100 engine là ít; rolling feature đã bắt được xu hướng; GB chính xác hơn (14,1 so với 15,0), ổn định hơn (LSTM 14,1–16,7 tùy seed), nhanh và giải thích được. |
| RMSE 14 có tốt không? | Các bài báo LSTM trên FD001 báo cáo khoảng 13–16. Quan trọng hơn: dùng để dừng máy thì đạt 92% mức tiết kiệm của model hoàn hảo. |
| Vì sao cap RUL ở 125? | Lúc máy mới, sensor chưa xuống cấp nên không phân biệt được RUL 300 với 200. Ép model đoán điều đó chỉ thêm nhiễu. |
| θ = 11 có quá sát không? | Có rủi ro: đường chi phí bất đối xứng. θ = 16 vẫn tiết kiệm 32%, nên triển khai thật sẽ chọn có biên. Tốt hơn nữa là dự đoán khoảng (quantile, conformal). |
| Vì sao chọn θ trên out-of-fold mà không trên dự đoán train? | Dự đoán in-sample quá tốt (RMSE 6,8 so với 13,7 OOF), chọn θ trên đó sẽ quá sát và gây hỏng khi gặp engine mới. |
| Tại sao không đánh giá chính sách trên tập test? | Engine test bị cắt trước khi hỏng, không biết thời điểm hỏng thật nên không mô phỏng chi phí được. |
| Kết quả 34% có chắc không? | Chỉ 20 engine, nên có khoảng bootstrap 90%: 29–39%. Sensitivity với tỷ lệ chi phí 5–20: vẫn rẻ hơn 34–41%. |
| Engine bị đoán muộn nhất trên test? | Engine 67, muộn 32 cycle: sensor trông khỏe hơn 90% engine cùng RUL. Đây là giới hạn của dữ liệu, không sửa bằng model được, nên cần biên an toàn. |
