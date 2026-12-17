# Kế hoạch project: Predictive Maintenance trên NASA C-MAPSS

## 1. Mục tiêu

| Mục tiêu | Đo bằng gì |
|---|---|
| **Hiểu** các khái niệm ML/DL cốt lõi, đủ để giải thích lại khi phỏng vấn | Trả lời được câu hỏi kiểm tra cuối mỗi bước mà không cần nhìn tài liệu |
| **Làm được** pipeline hoàn chỉnh: dữ liệu → feature → model → đánh giá → quyết định | 8 notebook chạy từ đầu đến cuối không lỗi |
| **Có project để ghi vào CV** ứng tuyển HOYA (AI cho sản xuất) | README có bảng kết quả, biểu đồ, và 3 bullet CV với số liệu thật |

**Bài toán:** Từ dữ liệu 21 cảm biến của động cơ, dự đoán **RUL (Remaining Useful Life)**, tức số chu kỳ còn chạy được trước khi hỏng. Sau đó dùng RUL dự đoán để **quyết định khi nào dừng máy bảo trì** sao cho tổng chi phí thấp nhất.

**Phần JD HOYA mà project này đáp ứng:**
- *Machine maintenance forecasting*: bước 2–5
- *Machine stop control / production decision-making*: bước 7
- *ML & DL theory, Python, Scikit-learn, PyTorch*: bước 3–6

---

## 2. Cách học ở mỗi bước

Mỗi bước đi theo cùng một vòng:

1. **Khái niệm:** đọc phần giải thích trong notebook (tiếng Việt, ví dụ gắn với nhà máy).
2. **Code:** tự chạy từng cell và đọc chú thích "vì sao làm vậy".
3. **Thử nghiệm:** đổi một tham số trong phần "Tự thử" rồi quan sát kết quả thay đổi.
4. **Kiểm tra:** trả lời 2–3 câu hỏi cuối notebook trong chat với Claude.
5. **Ghi lại:** bổ sung thuật ngữ mới vào `GLOSSARY.md`, ghi số liệu vào bảng kết quả (mục 6), rồi commit git.

**Quy tắc chung**
- Cố định `random_state = 42` / `torch.manual_seed(42)` để kết quả chạy lại vẫn giống nhau.
- Chỉ dùng **tập test chính thức** (`test_FD001` + `RUL_FD001`) khi đánh giá cuối cùng. Mọi lựa chọn model và tham số đều làm trên **validation** tách từ tập train.
- Không ghi vào CV con số nào mà bạn chưa tự chạy ra và giải thích được.

---

## 3. Cấu trúc thư mục

```
predictive-maintenance/
├── PLAN.md                  ← file này
├── README.md                ← trang giới thiệu project (tiếng Anh, bước 8)
├── GLOSSARY.md              ← sổ tay thuật ngữ, cập nhật sau mỗi bước
├── INTERVIEW.md             ← bài nói 2 phút + câu hỏi phỏng vấn (bước 8)
├── requirements.txt         ← phiên bản đã pin
├── app/                     ← dashboard FastAPI + JS (Fleet Health Monitor)
├── deploy/                  ← bản tĩnh của dashboard cho Hugging Face Spaces
├── data/raw/                ← dữ liệu C-MAPSS (không đưa vào git)
├── notebooks/
│   ├── 00_setup_and_data.ipynb        ✅
│   ├── 01_eda.ipynb                   ✅
│   ├── 02_labels_and_split.ipynb      ✅
│   ├── 03_features_and_baseline.ipynb ✅
│   ├── 04_tree_models.ipynb           ✅
│   ├── 05_lstm_pytorch.ipynb          ✅
│   ├── 06_explainability.ipynb        ✅
│   └── 07_maintenance_policy.ipynb    ✅
├── src/pm/                  ← hàm dùng chung (tách ra từ bước 3)
│   ├── data.py              ← đọc dữ liệu, tạo nhãn RUL
│   └── features.py          ← tạo feature cửa sổ trượt
├── models/                  ← model đã train (không đưa vào git)
└── reports/figures/         ← biểu đồ dùng trong README
```

---

## 4. Lịch 2 ngày

| Ngày | Buổi | Bước | Thời gian ước tính |
|---|---|---|---|
| **1** | Sáng | ✅ 0. Môi trường và dữ liệu | (đã xong) |
| | | ✅ 1. EDA: khám phá dữ liệu cảm biến | 1,5 giờ |
| | | 2. Tạo nhãn RUL và chia dữ liệu | 1,5 giờ |
| | Chiều | 3. Feature engineering và model baseline | 2 giờ |
| | Tối | 4. Model cây: Random Forest, Gradient Boosting | 2,5 giờ |
| **2** | Sáng | 5. Deep Learning: LSTM với PyTorch | 3 giờ |
| | Chiều | ✅ 6. Giải thích model (SHAP) | 1 giờ |
| | | 7. Chính sách dừng máy theo chi phí | 2 giờ |
| | Tối | 8. README, cập nhật CV, ôn phỏng vấn | 1,5 giờ |

Ngày 1 tập trung vào **ML cổ điển**, phần nền tảng quan trọng nhất. Ngày 2 là **Deep Learning, giải thích model và ra quyết định**.
Nếu bị chậm, **ưu tiên giữ bước 7** (đây là điểm khác biệt của project), và rút gọn bước 6.

---

## 5. Chi tiết từng bước

### Bước 0: Môi trường và dữ liệu ✅

- **Đã làm:** tạo `.venv`, cài thư viện, tải C-MAPSS, đọc dữ liệu bằng pandas, vẽ phân bố tuổi thọ.
- **Khái niệm:** virtual environment, pip, Jupyter, kernel, DataFrame, chuỗi thời gian nhiều biến, run-to-failure, RUL.
- **Kết quả chính:** 100 động cơ, tuổi thọ từ 128 đến 362 chu kỳ (trung bình 206). Vì tuổi thọ chênh nhau nhiều, bảo trì theo lịch cố định không hiệu quả.

---

### Bước 1: EDA (khám phá dữ liệu) · `01_eda.ipynb` ✅

**Mục tiêu:** Hiểu cảm biến nào mang thông tin về sự xuống cấp, và cảm biến nào vô dụng.

**Công việc**
1. Thống kê mô tả từng cột (`describe()`), kiểm tra giá trị thiếu (`isna()`).
2. Tìm cột gần như không đổi (độ lệch chuẩn ≈ 0). Các cột này không mang thông tin nên loại bỏ.
3. Vẽ giá trị từng cảm biến theo chu kỳ cho 5–10 động cơ. Cảm biến nào có xu hướng tăng hoặc giảm rõ khi gần hỏng?
4. Vẽ cảm biến theo **số chu kỳ trước khi hỏng** (căn mọi động cơ về cùng điểm hỏng) để thấy xu hướng chung.
5. Vẽ ma trận tương quan (correlation heatmap) giữa các cảm biến. Cảm biến nào gần như trùng thông tin với nhau?
6. Chốt danh sách cảm biến dùng cho các bước sau.

**Khái niệm:** EDA, thống kê mô tả (mean, std, phân vị), giá trị thiếu, biến hằng (zero variance), nhiễu cảm biến, tương quan (correlation) và đa cộng tuyến, xu hướng xuống cấp (degradation trend).

**Thư viện:** pandas (`describe`, `groupby`, `corr`), Matplotlib (`plot`, `subplots`, `imshow`).

**Đầu ra:** danh sách cảm biến được giữ lại (dự kiến khoảng 14 trên 21), 2–3 biểu đồ lưu vào `reports/figures/`.

**Câu hỏi kiểm tra**
- Vì sao nên loại cảm biến có độ lệch chuẩn gần 0?
- Hai cảm biến tương quan 0,95 với nhau thì có nên giữ cả hai không? Với model nào thì việc đó quan trọng?
- Dữ liệu cảm biến có nhiễu. Nhiễu gây khó khăn gì khi nhìn xu hướng, và có cách nào làm mượt?

---

### Bước 2: Tạo nhãn RUL và chia dữ liệu · `02_labels_and_split.ipynb` ✅

**Mục tiêu:** Biến dữ liệu thô thành bài toán **supervised learning**, và chia dữ liệu đúng cách để **không rò rỉ dữ liệu**.

**Công việc**
1. Tạo nhãn: `RUL = max_cycle của động cơ − cycle hiện tại`.
2. **Cắt trần RUL ở 125** (piecewise-linear RUL). Lúc máy còn mới, cảm biến chưa thể hiện xuống cấp, nên không thể phân biệt RUL 300 với RUL 200. Vẽ nhãn trước và sau khi cắt.
3. Chia train/validation **theo động cơ** bằng `GroupShuffleSplit` (khoảng 80 động cơ train, 20 động cơ validation).
4. **Thí nghiệm rò rỉ dữ liệu:** chia ngẫu nhiên theo dòng và chia theo động cơ, train cùng một model đơn giản rồi so điểm validation. Chia ngẫu nhiên sẽ cho điểm "đẹp giả".
5. Chuẩn bị tập test chính thức: lấy **chu kỳ cuối cùng** của mỗi động cơ test, ghép với `RUL_FD001.txt`.

**Khái niệm:** supervised learning, feature (X) và nhãn (y), regression và classification, train/validation/test, **data leakage**, chia theo nhóm (group split), vì sao cần giữ riêng tập test.

**Thư viện:** pandas, scikit-learn (`GroupShuffleSplit`, `train_test_split`).

**Đầu ra:** hàm `load_data()` và `add_rul()` (sẽ chuyển vào `src/pm/data.py`), danh sách động cơ train/val cố định.

**Câu hỏi kiểm tra**
- Vì sao chia ngẫu nhiên theo dòng lại gây rò rỉ dữ liệu ở bài toán này?
- Validation khác test ở điểm nào? Nếu dùng test để chọn model thì có vấn đề gì?
- Vì sao cắt RUL ở 125 lại giúp model học tốt hơn?

**Liên hệ phỏng vấn:** Đây cũng là câu chuyện "chia theo cluster để tránh leakage" bạn đã làm ở ImageFind.

---

### Bước 3: Feature engineering và model baseline · `03_features_and_baseline.ipynb` ✅

**Mục tiêu:** Có model đầu tiên và **mốc so sánh**. Hiểu cách tạo feature từ chuỗi thời gian và cách đánh giá model hồi quy.

**Công việc**
1. **Baseline ngây thơ:** luôn dự đoán RUL trung bình. Mọi model sau đó phải tốt hơn con số này.
2. **Feature cửa sổ trượt:** với mỗi cảm biến, tính trên N chu kỳ gần nhất (N = 10, 30):
   - mean (mức trung bình),
   - std (độ dao động),
   - slope (độ dốc, tức xu hướng tăng hay giảm).
3. **Chuẩn hóa** bằng `StandardScaler`. Đặt scaler trong `Pipeline` để scaler chỉ "học" từ tập train.
4. Train **Linear Regression** và **Ridge** (Linear Regression có regularization).
5. Đánh giá bằng 3 metric:
   - **RMSE** phạt nặng lỗi lớn;
   - **MAE** là lỗi trung bình, dễ hiểu;
   - **NASA score** là metric bất đối xứng: phạt nặng hơn khi dự đoán **muộn**, vì dự đoán muộn nghĩa là máy hỏng trước khi kịp bảo trì.
6. Vẽ RUL dự đoán so với RUL thật cho vài động cơ validation.
7. Tách hàm tạo feature ra `src/pm/features.py` để dùng lại ở các bước sau.

**Khái niệm:** feature engineering, cửa sổ trượt (rolling window), chuẩn hóa (standardization) và lý do cần nó, `Pipeline` (chống rò rỉ khi chuẩn hóa), Linear Regression, regularization (Ridge/L2), RMSE, MAE, metric bất đối xứng, baseline.

**Thư viện:** pandas (`rolling`), NumPy (`polyfit` để tính slope), scikit-learn (`Pipeline`, `StandardScaler`, `LinearRegression`, `Ridge`, `mean_squared_error`).

**Đầu ra:** RMSE/MAE/NASA score của baseline và của Linear/Ridge trên validation, ghi vào bảng kết quả.

**Câu hỏi kiểm tra**
- Vì sao phải fit `StandardScaler` trên train rồi mới áp dụng cho validation/test, mà không fit trên toàn bộ dữ liệu?
- RMSE khác MAE thế nào? Khi nào nên dùng cái nào?
- Trong bảo trì, dự đoán RUL **cao hơn** thực tế hay **thấp hơn** thực tế thì nguy hiểm hơn? Vì sao?

---

### Bước 4: Model cây · `04_tree_models.ipynb` ✅

**Mục tiêu:** Hiểu các model cây, hiện tượng **overfitting**, và cách **tune hyperparameter** đúng cách.

**Công việc**
1. **Decision Tree:** cho cây sâu không giới hạn, so điểm train với validation để thấy overfitting rõ ràng. Sau đó giới hạn `max_depth` và quan sát thay đổi.
2. **Random Forest:** nhiều cây kết hợp (bagging), xem điểm cải thiện ra sao.
3. **Gradient Boosting** (`HistGradientBoostingRegressor`): các cây học nối tiếp để sửa lỗi của cây trước (boosting). Đây cùng ý tưởng với XGBoost và LightGBM.
4. **Cross-validation theo nhóm:** `GroupKFold` (5 fold, chia theo động cơ).
5. **Tune hyperparameter** bằng `RandomizedSearchCV` kết hợp `GroupKFold`, với các tham số `max_depth`, `n_estimators`, `learning_rate`.
6. Chọn model tốt nhất trên validation, rồi đánh giá **một lần duy nhất** trên tập test chính thức.

**Khái niệm:** Decision Tree, overfitting và underfitting, bias–variance trade-off, ensemble, bagging và boosting, hyperparameter và parameter, cross-validation, GroupKFold, random search.

**Thư viện:** scikit-learn (`DecisionTreeRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, `GroupKFold`, `RandomizedSearchCV`), joblib (lưu model vào `models/`).

**Đầu ra:** model cây tốt nhất (lưu file), điểm trên validation và test.

**Câu hỏi kiểm tra**
- Overfitting là gì? Nhìn vào điểm train và validation thì nhận ra nó thế nào?
- Random Forest và Gradient Boosting khác nhau ở cách kết hợp các cây như thế nào?
- Parameter khác hyperparameter ở điểm nào? Cho ví dụ của mỗi loại trong model cây.
- Vì sao cross-validation ở đây phải dùng `GroupKFold` mà không dùng `KFold` thường?

---

### Bước 5: Deep Learning với LSTM (PyTorch) · `05_lstm_pytorch.ipynb` ✅

**Mục tiêu:** Hiểu cách mạng nơ-ron học, và vì sao LSTM hợp với chuỗi thời gian. Viết được vòng train bằng PyTorch.

**Công việc**
1. **Tensor:** chuyển dữ liệu từ NumPy sang PyTorch.
2. **Tạo chuỗi đầu vào:** mỗi mẫu là 30 chu kỳ liên tiếp × khoảng 14 cảm biến (đã chuẩn hóa), nhãn là RUL tại chu kỳ cuối. Động cơ có ít hơn 30 chu kỳ thì xử lý bằng padding.
3. **Dataset và DataLoader:** chia dữ liệu thành batch, xáo trộn (shuffle) ở tập train.
4. **Model:** 1–2 lớp LSTM, nối với lớp Linear để ra 1 số (RUL).
5. **Vòng train:** forward → tính loss (MSE) → backward → optimizer (Adam) cập nhật trọng số, lặp qua nhiều epoch.
6. **Early stopping:** dừng khi loss validation không giảm sau K epoch, và lưu lại model tốt nhất.
7. Vẽ **learning curve** (loss train và loss validation theo epoch).
8. So sánh với model cây tốt nhất ở bước 4, trên cùng validation và test.
9. *(Nếu dư thời gian)* Thử 1D-CNN thay cho LSTM.

**Khái niệm:** tensor, neuron và layer, activation function, loss function (MSE), gradient, gradient descent, backpropagation, optimizer (Adam), learning rate, epoch và batch, RNN và LSTM (vì sao LSTM nhớ được xu hướng dài), dropout, early stopping, learning curve. **Khi nào chọn Deep Learning, khi nào chọn ML cổ điển.**

**Thư viện:** PyTorch (`torch.tensor`, `Dataset`, `DataLoader`, `nn.LSTM`, `nn.Linear`, `nn.MSELoss`, `optim.Adam`).

**Đầu ra:** model LSTM (lưu file), learning curve, bảng so sánh LSTM với model cây.

**Tham khảo:** Các bài báo dùng LSTM trên FD001 thường báo cáo RMSE test khoảng 13–16. Kết quả của bạn ở quanh mức này là hợp lý. Mục tiêu ở đây là **hiểu**, không phải phá kỷ lục.

**Câu hỏi kiểm tra**
- Trình bày một vòng train: forward, loss, backward, optimizer step. Mỗi bước làm gì?
- Learning rate quá lớn hoặc quá nhỏ thì chuyện gì xảy ra?
- Vì sao LSTM đọc được trực tiếp chuỗi 30 chu kỳ, còn model cây cần ta tự tạo feature cửa sổ trượt?
- Với dữ liệu ít (100 động cơ), bạn chọn LSTM hay Gradient Boosting? Vì sao?

---

### Bước 6: Giải thích model · `06_explainability.ipynb` ✅

**Mục tiêu:** Trả lời câu hỏi *"vì sao model nói máy sắp hỏng?"*. Kỹ sư sản xuất chỉ tin và dùng model khi hiểu được lý do.

**Công việc**
1. **Permutation importance** (scikit-learn): xáo trộn từng feature rồi đo điểm model giảm bao nhiêu.
2. **SHAP** cho model cây tốt nhất:
   - *summary plot* cho thấy feature nào quan trọng nhất trên toàn bộ dữ liệu;
   - *waterfall plot* giải thích một dự đoán cụ thể ("động cơ 17 bị dự đoán RUL = 20 vì cảm biến s11 tăng cao...").
3. So sánh kết quả với nhận xét từ EDA ở bước 1: có khớp không?

**Khái niệm:** feature importance, permutation importance, giá trị SHAP, giải thích toàn cục (global) và cục bộ (local).

**Thư viện:** scikit-learn (`permutation_importance`), shap (`TreeExplainer`).

**Đầu ra:** biểu đồ SHAP trong `reports/figures/`, danh sách 3–5 cảm biến quan trọng nhất.

**Câu hỏi kiểm tra**
- Vì sao trong nhà máy, model giải thích được thường được ưu tiên hơn model chính xác hơn một chút nhưng là "hộp đen"?
- Giá trị SHAP dương của một feature có ý nghĩa gì với dự đoán RUL?

**Kết quả chính**
- Sensor quan trọng nhất: **`s4`, `s2`, `s15`, `s11`** (nhiệt độ, áp suất, bypass ratio) và cặp tốc độ lõi **`s9`/`s14`**. Permutation và SHAP đồng ý cao (Spearman 0,90).
- Drop-column (GroupKFold CV): bỏ một sensor bất kỳ tăng ≤ 0,24 RMSE (trùng thông tin); bỏ cặp `s9`/`s14` tăng **1,44**. Permutation từng feature bị chia nhỏ hoặc thổi phồng khi feature correlated.
- SHAP dependence: "đi ngang rồi gãy" tại một ngưỡng (`s4_mean10` ≈ 1.412,5), giải thích vì sao linear model underfit.
- Late prediction nặng nhất trên test (engine 67, +32 cycle): sensor trông khỏe hơn 90% engine cùng RUL → giới hạn ở dữ liệu, bước 7 cần biên an toàn.
- So với EDA: chiều ảnh hưởng khớp, thứ hạng khác (Spearman 0,26) vì correlation đo từng sensor riêng lẻ, model đo thông tin bổ sung.

---

### Bước 7: Chính sách dừng máy theo chi phí · `07_maintenance_policy.ipynb` ✅

**Mục tiêu:** Biến con số RUL thành **quyết định** dừng máy và đo được **lợi ích bằng tiền**. Đây là điểm khác biệt chính của project.

**Thiết lập**
- Mô phỏng trên **các động cơ validation**. Vì biết toàn bộ vòng đời của chúng, ta xác định được thời điểm hỏng thật.
- Mô hình chi phí (giả định, ghi rõ trong notebook):
  - **Bảo trì có kế hoạch:** chi phí `C_pm` (ví dụ 1 đơn vị) cộng với phần tuổi thọ bị bỏ phí (dừng sớm bao nhiêu chu kỳ).
  - **Hỏng đột ngột:** chi phí `C_fail` (ví dụ 10 đơn vị), vì hỏng hàng, dừng dây chuyền, sửa chữa lớn.

**Công việc**
1. So sánh 3 chính sách:
   - **Chạy đến khi hỏng** (run-to-failure);
   - **Bảo trì định kỳ** mỗi T chu kỳ (chọn T tốt nhất trên train);
   - **Bảo trì dự đoán:** dừng khi RUL dự đoán ≤ ngưỡng θ.
2. Quét ngưỡng θ từ 5 đến 60, vẽ tổng chi phí theo θ, và chọn θ cho chi phí thấp nhất.
3. **Phân tích độ nhạy:** khi tỷ lệ `C_fail / C_pm` thay đổi (5, 10, 20), θ tối ưu thay đổi thế nào?
4. **Cách nhìn phân loại:** bài toán "máy có hỏng trong 30 chu kỳ tới không?". Tính confusion matrix, precision, recall tại ngưỡng đã chọn.
5. Tóm tắt bằng một câu dễ hiểu, ví dụ: *"Bảo trì dự đoán giảm X% chi phí so với bảo trì định kỳ, và chỉ để Y/20 động cơ hỏng đột ngột."*

**Khái niệm:** ngưỡng quyết định (decision threshold), ma trận chi phí, chi phí kỳ vọng, false positive (dừng máy nhầm) và false negative (bỏ sót, máy hỏng), confusion matrix, precision, recall, trade-off giữa chúng, phân tích độ nhạy.

**Thư viện:** NumPy, pandas, Matplotlib, scikit-learn (`confusion_matrix`, `precision_score`, `recall_score`).

**Đầu ra:** biểu đồ chi phí theo ngưỡng, bảng so sánh 3 chính sách, kết luận bằng số.

**Câu hỏi kiểm tra**
- Trong bài này, false positive và false negative là gì? Cái nào đắt hơn?
- Nếu chi phí hỏng đột ngột tăng gấp đôi, ngưỡng θ nên tăng hay giảm? Vì sao?
- Vì sao chọn θ dựa trên chi phí lại tốt hơn chọn θ dựa trên RMSE?

**Kết quả chính**
- Đo bằng **cost rate** (chi phí / 1.000 cycle vận hành), để tuổi thọ bỏ phí được tính tiền tự động. T và θ chọn trên **dự đoán out-of-fold của 80 engine train** (in-sample RMSE 6,8 so với OOF 13,7: chọn θ trên in-sample sẽ quá sát), báo cáo trên 20 engine validation. Test không mô phỏng được vì dữ liệu dừng trước khi hỏng.
- Scheduled: T* = 127, ngay dưới tuổi thọ ngắn nhất (128) → bỏ phí 39% tuổi thọ. Predictive: θ* = 11 → **5,17 so với 7,87 / 1.000 cycle, tiết kiệm 34% (bootstrap 90%: 29–39%), 0/20 engine hỏng**, dùng 95% tuổi thọ.
- Đường cost bất đối xứng: θ* − 5 tốn thêm 84% (8 engine hỏng), θ* + 5 chỉ thêm 3% → khi triển khai nên có biên an toàn (θ = 16 vẫn tiết kiệm 32%).
- Sensitivity (C_fail / C_pm = 5, 10, 20): predictive vẫn rẻ hơn 34–41%. Hỏng càng đắt thì T* giảm (184 → 127), θ* tăng 9 → 11 rồi đứng yên (80 engine không có lần hỏng hiếm hơn để phạt).
- Classification view (hỏng trong 30 cycle?): precision 1,00, recall 0,35 theo dòng, nhưng 20/20 engine dừng kịp. θ chọn theo F1 (31) đắt hơn 12% → θ phải chọn bằng chi phí.
- Giá trị của model: Ridge đạt 88%, GB đạt 92% mức tiết kiệm tối đa (perfect model 4,94). Phần lớn giá trị đến từ việc chuyển sang bảo trì theo tình trạng máy.

---

### Bước 8: Hoàn thiện, cập nhật CV và ôn phỏng vấn

**Đã làm**
- `README.md` tiếng Anh: bài toán, dữ liệu, leakage, bảng model, explainability, bảng chính sách, giới hạn, cách chạy lại, link dashboard trên Hugging Face.
- Chạy lại toàn bộ 8 notebook từ đầu (`nbconvert --execute`): không lỗi, 9 file `reports/results/*.csv` giống hệt bản trước → kết quả tái lập được.
- `requirements.txt` đã pin phiên bản (Python 3.14, torch CPU).
- CV: cập nhật mục project trong `CV/cv_AIE_HOYA.tex` (file HOYA đã có sẵn, `cv_AIE.tex` giữ nguyên) với số thật: test RMSE 14,1 so với 16,7, tiết kiệm 34%, 0/20 hỏng; bỏ "1D-CNN" vì chưa làm; thêm Scikit-learn vào Technical Skills.
- `INTERVIEW.md`: bài nói 2 phút (tiếng Anh), trả lời 3 câu hỏi chuẩn bị thêm, bảng câu hỏi dễ bị hỏi vặn.
- Đã push lên GitHub (public): https://github.com/Nam1305/predictive-maintenance-C-MAPSS-FD001. Còn lại: tự ôn theo `INTERVIEW.md`.

**Công việc**
1. **README.md** (tiếng Anh): bài toán, dữ liệu, cách tiếp cận, bảng kết quả, 3–4 biểu đồ chính, giới hạn và hướng phát triển, hướng dẫn chạy lại.
2. Chạy lại toàn bộ notebook từ đầu ("Restart & Run All") để chắc chắn không lỗi.
3. Cập nhật `requirements.txt` với phiên bản cụ thể (`pip freeze`).
4. Push lên GitHub (repo public).
5. **Thêm project vào CV** (tạo `cv_HOYA.tex`, giữ nguyên `cv_AIE.tex`), điền số thật vào mẫu bullet:
   > - Built an RUL prediction pipeline on **NASA C-MAPSS** sensor data with **Scikit-learn** (Random Forest, Gradient Boosting) and an **LSTM in PyTorch**, using engine-level splits to prevent leakage; test **RMSE X** vs. **Y** for a linear baseline.
   > - Explained predictions with **SHAP**, identifying the sensors that drive degradation.
   > - Designed a **cost-based machine-stop policy** on top of the predicted RUL, cutting the simulated maintenance cost by **Z%** vs. scheduled maintenance.
6. **Ôn phỏng vấn:** đọc lại `GLOSSARY.md`, trả lời lại toàn bộ câu hỏi kiểm tra, và tập kể project trong 2 phút theo thứ tự *vấn đề → dữ liệu → cách làm → kết quả → quyết định → bài học*.

**Câu hỏi phỏng vấn nên chuẩn bị thêm**
- Nếu áp dụng project này vào máy thật ở HOYA, dữ liệu sẽ khác C-MAPSS ở điểm nào? (dữ liệu bị thiếu, ít ca hỏng, máy có nhiều chế độ vận hành, nhãn hỏng không rõ ràng)
- Nếu nhà máy **không có dữ liệu chạy tới hỏng**, làm sao vẫn làm bảo trì dự đoán được? (phát hiện bất thường, ví dụ Isolation Forest hoặc Autoencoder)
- Triển khai model trong nhà máy cần thêm gì? (pipeline dữ liệu thời gian thực, theo dõi model bị trôi (drift), cảnh báo, train lại định kỳ)

---

## 6. Bảng kết quả (điền dần)

| Model | Val RMSE | Val MAE | Val NASA score | Test RMSE | Test NASA score |
|---|---|---|---|---|---|
| Baseline: dự đoán trung bình | 41,7 | 36,9 | 315,9 (TB/dòng) | 43,1 | 33.629 |
| Linear Regression (14 cảm biến thô) | 19,9 | 15,1 | 6,8 (TB/dòng) | | |
| Linear Regression / Ridge α=100 (84 feature cửa sổ) | 14,8 / 15,0 | 11,6 / 11,8 | 3,3 / 3,3 (TB/dòng) | – / 16,7 | – / 438 |
| Decision Tree (không giới hạn / max_depth=7) | 19,9 / 15,9 | 12,2 / 10,9 | 25,2 / 7,5 | | |
| Random Forest (200 cây, max_features=0,33) | 12,1 | 8,7 | 2,65 | | |
| **Gradient Boosting (tuned, GroupKFold CV 13,7)** | **11,5** | **8,1** | **2,36** | **14,1** | **288** |
| LSTM 1 layer, hidden 32 (3 seed: trung bình ± std) | 12,43 ± 0,20 | 8,6 | 2,70 | 15,45 ± 1,07 | 285–711 |
| LSTM ensemble 3 seed | 11,9 | 8,4 | 2,42 | 15,0 | 403 |

Test: model train lại trên 100 engine với hyperparameter đã chọn; RUL thật không cap; NASA score là **tổng** trên 100 engine (định nghĩa chính thức).

| Chính sách (20 engine validation, C_pm = 1, C_fail = 10) | Chi phí / 1.000 cycle | Số lần hỏng đột ngột | Cycle bỏ phí trung bình | Tiết kiệm so với định kỳ |
|---|---|---|---|---|
| Chạy đến khi hỏng | 49,14 | 20/20 | 0 | – |
| Bảo trì định kỳ (T = 127) | 7,87 | 0/20 | 76,5 | 0% |
| **Bảo trì dự đoán, GB (θ = 11)** | **5,17** | **0/20** | **10,1** | **34% (29–39%)** |
| Bảo trì dự đoán, GB (θ = 16, biên an toàn) | 5,32 | 0/20 | 15,6 | 32% |
| Bảo trì dự đoán, Ridge (θ = 18) | 5,28 | 0/20 | 14,1 | 33% |
| Perfect model (mốc lý thuyết) | 4,94 | 0/20 | 1,0 | 37% |

Tổng chi phí của 20 engine đánh lừa: định kỳ và dự đoán đều tốn 20 đơn vị, nhưng sản xuất được 2.540 so với 3.869 cycle. T, θ chọn trên train (out-of-fold); khoảng trong ngoặc là bootstrap 90% theo engine.

---

## 7. Theo dõi tiến độ

- [x] Bước 0: Môi trường và dữ liệu
- [x] Bước 1: EDA
- [x] Bước 2: Nhãn RUL và chia dữ liệu
- [x] Bước 3: Feature engineering và baseline
- [x] Bước 4: Model cây
- [x] Bước 5: LSTM với PyTorch
- [x] Bước 6: Giải thích model (SHAP)
- [x] Bước 7: Chính sách dừng máy theo chi phí
- [x] Bước 8: README, CV, ôn phỏng vấn

## 8. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Thiếu thời gian | Giữ bước 7. Rút gọn bước 6 xuống chỉ còn permutation importance. Bỏ phần 1D-CNN ở bước 5. |
| LSTM train chậm trên CPU | Giảm số epoch, dùng batch lớn hơn, chỉ 1 lớp LSTM với hidden 32–64. FD001 nhỏ nên vài phút là đủ. |
| Chưa hiểu một khái niệm | Dừng lại hỏi trong chat trước khi sang bước tiếp. Hiểu quan trọng hơn làm xong. |
| Kết quả kém hơn mong đợi | Vẫn ghi lại trung thực và phân tích lý do. Phân tích lỗi tốt là điểm cộng khi phỏng vấn. |
