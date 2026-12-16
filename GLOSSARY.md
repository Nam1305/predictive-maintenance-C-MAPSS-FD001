# Sổ tay thuật ngữ

Ghi lại các khái niệm theo từng bước của project. Đọc lại file này trước khi đi phỏng vấn.

## Bước 0: Môi trường và dữ liệu

| Thuật ngữ | Giải thích ngắn | Ví dụ trong project |
|---|---|---|
| **Virtual environment (venv)** | Môi trường Python riêng cho từng project, giữ phiên bản thư viện tách biệt | `.venv/` trong thư mục project |
| **pip** | Công cụ cài thư viện Python | `pip install pandas` |
| **Jupyter Notebook** | File `.ipynb` gồm cell code và cell chữ xen kẽ, chạy từng đoạn | `notebooks/00_setup_and_data.ipynb` |
| **Kernel** | Tiến trình Python thực thi code trong notebook | Chọn kernel `.venv` trong VS Code |
| **DataFrame** | Bảng dữ liệu của pandas: dòng là quan sát, cột là biến | `train` có 20.631 dòng × 26 cột |
| **Multivariate time series** | Chuỗi thời gian nhiều biến: nhiều đại lượng đo theo thời gian | 21 cảm biến đo ở mỗi chu kỳ |
| **Run-to-failure data** | Dữ liệu ghi từ lúc máy mới chạy tới lúc hỏng | Tập train của C-MAPSS |
| **RUL (Remaining Useful Life)** | Số chu kỳ còn lại trước khi hỏng | Hỏng ở chu kỳ 200, đang ở chu kỳ 150 thì RUL = 50 |
| **Predictive maintenance** | Bảo trì dựa trên dự đoán tình trạng từng máy, thay vì theo lịch cố định | Mục tiêu của cả project |
| **Preventive (scheduled) maintenance** | Bảo trì định kỳ theo lịch, không nhìn vào tình trạng máy | Cách làm sẽ được dùng để so sánh ở bước 7 |
| **Operating condition (setting)** | Chế độ vận hành: máy đang được cho chạy thế nào, không phải tình trạng sức khỏe | Độ cao, số Mach, góc ga; FD001 chỉ có 1 chế độ |
| **Tập test bị cắt ngang** | Giữ dữ liệu từ chu kỳ 1, bỏ phần đuôi tới lúc hỏng, để giống tình huống dùng model thật | Đáp án RUL nằm trong `RUL_FD001.txt` |
| **X và y** | X: đầu vào (feature); y: đáp án (nhãn) model phải đoán | X = giá trị cảm biến, y = RUL |
| **K-Fold / GroupKFold** | Xoay vòng phần validation qua K phần; GroupKFold giữ mỗi nhóm nằm trọn trong một phần | Chia theo động cơ để tránh rò rỉ |

**Thư viện**

| Thư viện | Vai trò |
|---|---|
| NumPy | Tính toán mảng và ma trận, nền móng cho các thư viện khác |
| pandas | Đọc, lọc, gom nhóm dữ liệu dạng bảng |
| Matplotlib | Vẽ biểu đồ |
| scikit-learn | Thuật toán ML cổ điển, chia dữ liệu, đánh giá model |
| PyTorch | Deep Learning |
| SHAP | Giải thích dự đoán của model |

## Bước 1: EDA

| Thuật ngữ | Giải thích ngắn | Ví dụ trong project |
|---|---|---|
| **EDA** | Khám phá dữ liệu trước khi làm model: thiếu, lỗi, phân bố, xu hướng, quan hệ | `01_eda.ipynb` |
| **Thống kê mô tả** | count, mean, std, min, phân vị 25/50/75%, max | `describe()` |
| **Mean và median** | Trung bình cộng và giá trị chính giữa; mean > median thì phân bố lệch phải | Tuổi thọ: mean 206 > median 199 |
| **Độ lệch chuẩn (std)** | Mức dao động quanh trung bình; phụ thuộc đơn vị đo nên không dùng một mình để loại cột | `s8` có std 0,07 nhưng vẫn hữu ích |
| **Phân vị, IQR** | Giá trị mà k% dữ liệu nằm dưới; IQR = khoảng từ 25% đến 75% | Tuổi thọ: IQR = 177 → 229 |
| **Giá trị thiếu (NaN)** | Ô không có dữ liệu; kiểm tra bằng `isna()` | FD001 không có |
| **Biến hằng (zero variance)** | Cột không (hoặc gần như không) đổi nên không mang thông tin | `s1, s5, s10, s16, s18, s19`, `s6` |
| **Nhiễu** | Dao động ngẫu nhiên quanh tín hiệu thật; che xu hướng, gây báo động giả | Mọi cảm biến đều nhiễu |
| **Rolling mean** | Trung bình N điểm gần nhất để làm mượt; trễ khoảng N/2 chu kỳ và mất N−1 điểm đầu | `rolling(20).mean()` |
| **Degradation trend** | Xu hướng thay đổi của cảm biến khi máy xuống cấp | Cảm biến chỉ cong rõ trong 100–150 chu kỳ cuối |
| **Tương quan Pearson (r)** | Mức hai biến cùng tăng giảm theo đường thẳng, từ −1 đến +1 | `s11` với RUL: r ≈ −0,70 |
| **Đa cộng tuyến** | Nhiều feature trùng thông tin; làm hệ số Linear Regression lớn, trái dấu, không ổn định | `s9` và `s14`: r = 0,96 |
| **Ridge (L2)** | Linear Regression có phạt tổng bình phương trọng số, chọn cách chia đều nên hệ số ổn định | Dùng ở bước 3 |

## Bước 2: Nhãn RUL và chia dữ liệu

| Thuật ngữ | Giải thích ngắn | Ví dụ trong project |
|---|---|---|
| **Supervised learning** | Học từ các cặp (X, y) có sẵn đáp án | X = cảm biến, y = RUL |
| **Regression / Classification** | Đoán một con số liên tục / đoán một nhóm (có/không) | RUL là regression; "hỏng trong 30 chu kỳ?" là classification |
| **Train / Validation / Test** | Model học / mình dùng để chọn model / đánh giá 1 lần ở cuối | 80 động cơ / 20 động cơ / `test_FD001` |
| **RUL cắt trần (piecewise-linear)** | Nhãn đi ngang ở mức trần rồi mới giảm, khớp với lúc cảm biến bắt đầu đổi | `min(RUL, 125)`, 38,9% số dòng bị cắt |
| **Data leakage** | Thông tin của tập đánh giá lọt vào lúc train, điểm đẹp giả | Chu kỳ liền kề của cùng động cơ nằm ở cả train và validation |
| **Group split** | Chia theo nhóm, mỗi nhóm nằm trọn một bên | `GroupShuffleSplit(groups=unit)` |
| **Overfit vào tập test** | Chọn model theo điểm test nên điểm test không còn trung thực | Lý do chỉ dùng test 1 lần |

## Bước 3: Feature engineering và baseline

| Thuật ngữ | Giải thích ngắn | Ví dụ trong project |
|---|---|---|
| **Baseline** | Cách đoán đơn giản nhất, làm mốc mà model thật phải vượt qua | Luôn đoán RUL trung bình của train: val RMSE 41,7 |
| **MAE** | Trung bình trị tuyệt đối sai số: "trung bình lệch bao nhiêu cycle" | Linear Regression rolling: 11,6 |
| **RMSE** | Bình phương từng sai số, lấy trung bình rồi khai căn; phạt nặng lỗi lớn, RMSE ≥ MAE | 14,8; khoảng cách với MAE cho biết có lỗi lớn |
| **NASA score (asymmetric)** | Phạt late prediction (đoán RUL cao hơn thật) nặng hơn early prediction | Lệch 20 cycle: sớm 3,7, muộn 6,4 |
| **Feature engineering** | Tự tạo feature mới từ dữ liệu thô để model dễ học | 14 sensor → 84 feature |
| **Rolling window feature** | Thống kê trên N cycle gần nhất, chỉ dùng quá khứ, tính riêng từng engine | `s11_mean30`, `s11_std30`, `s11_slope30` |
| **Slope (least squares)** | Độ dốc đường thẳng khớp qua N điểm = tốc độ thay đổi mỗi cycle; chống nhiễu tốt hơn (cuối − đầu)/N | `s11_slope30` tăng khoảng 3 lần ở 40 cycle cuối của engine 1 |
| **Noise và √N** | Lấy trung bình N giá trị thì nhiễu giảm √N lần, nhưng trễ khoảng N/2 cycle | Dùng cả window 10 (nhanh) và 30 (mượt) |
| **Standardization** | z = (x − mean) / std, đưa mọi feature về cùng thang; bắt buộc với Ridge và neural network, không cần với model cây | `StandardScaler` |
| **Pipeline** | Gói scaler và model thành một khối: scaler chỉ học từ train, dùng lại đúng mean/std đó khi dự đoán | `make_pipeline(StandardScaler(), LinearRegression())` |
| **Linear Regression** | RUL = w₀ + Σ wᵢ·xᵢ; tìm w sao cho tổng bình phương sai số trên train nhỏ nhất | 84 hệ số + 1 intercept |
| **Clip dự đoán** | Kéo dự đoán ngoài khoảng hợp lệ về biên, không đổi model | `np.clip(pred, 0, 125)`: RMSE 15,7 → 14,8 |
| **Underfit / Overfit** | Underfit: sai nhiều cả trên train (model quá đơn giản). Overfit: train tốt hơn validation nhiều (học thuộc) | Train 15,7 ≈ val 14,8 → underfit |
| **Hyperparameter** | Tham số mình chọn, không phải model học; chọn trên validation | α của Ridge: chọn 100 (lớn nhất trong 2% so với tốt nhất) |
| **Bootstrap** | Rút mẫu có hoàn lại để giả lập "có bộ dữ liệu hơi khác" | Rút 80 engine 20 lần, đo độ ổn định hệ số |
| **Error theo nhóm RUL** | Sai số có dấu chia theo giai đoạn, cho biết model sai ở đâu và về phía nào | Late khoảng 15 cycle ở vùng RUL 26–75 |
