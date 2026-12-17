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

## Bước 4: Model cây

| Thuật ngữ | Giải thích ngắn | Ví dụ trong project |
|---|---|---|
| **Decision Tree (CART)** | Chuỗi câu hỏi `feature <= threshold`; mỗi lần chia chọn câu hỏi giảm MSE nhiều nhất; leaf dự đoán bằng trung bình label | Gốc: `s4_mean10 <= 1412,4` |
| **Node / leaf** | Node là một câu hỏi; leaf là điểm cuối, cho ra giá trị dự đoán | Cây 3 tầng có 8 leaf, RUL từ 8 đến 115 |
| **Overfitting** | Train tốt hơn validation rất nhiều: model học thuộc cả noise của train | Cây không giới hạn: train 0,0, val 19,9 |
| **Bias–variance trade-off** | Model đơn giản: bias cao (underfit). Model phức tạp: variance cao (overfit). Tốt nhất ở giữa | Val RMSE thấp nhất ở `max_depth = 7` |
| **Ensemble** | Kết hợp nhiều model thành một | Random Forest, Gradient Boosting |
| **Bagging (Random Forest)** | Train nhiều cây sâu **độc lập** trên bootstrap + random feature subset, rồi lấy **trung bình** → giảm variance | 1 cây 20,3 → 200 cây 12,1 |
| **`max_features`** | Mỗi node chỉ xét ngẫu nhiên một phần feature, để các cây khác nhau | 0,33 → 28/84 feature mỗi node |
| **Boosting (Gradient Boosting)** | Train cây **nối tiếp**, mỗi cây nhỏ học residual của các cây trước → giảm bias | `HistGradientBoostingRegressor`, cùng họ XGBoost, LightGBM |
| **Residual** | Phần còn sai = thật − dự đoán hiện tại; với MSE chính là (âm) gradient | Cây thứ k học residual sau k−1 cây |
| **Learning rate (boosting)** | Mỗi cây chỉ sửa một phần lỗi; nhỏ thì cần nhiều cây hơn nhưng ổn định hơn | lr 0,3: tốt nhất 12,4 rồi tăng lại; lr 0,05: 11,4 |
| **Parameter / hyperparameter** | Parameter: model tự học (threshold, giá trị leaf). Hyperparameter: ta chọn trước (`max_depth`, `learning_rate`) | |
| **Cross-validation (k-fold)** | Chia train thành k phần, lần lượt lấy 1 phần đánh giá; báo trung bình ± std | 5 fold trên 80 engine |
| **GroupKFold** | CV chia theo nhóm, mỗi engine nằm trọn trong 1 fold | KFold theo dòng 7,4 (đẹp giả) và GroupKFold 13,8 |
| **Random search** | Rút ngẫu nhiên N tổ hợp hyperparameter thay vì thử hết như grid search | 30 tổ hợp: 13,82 → 13,73, nhỏ hơn std giữa fold (0,6) |
| **Refit trên toàn bộ dữ liệu** | Sau khi chọn xong hyperparameter, train lại model cuối trên mọi dữ liệu có label | Model cuối train trên 100 engine |
| **Đánh giá test một lần** | Chỉ chạy test sau khi mọi lựa chọn đã xong, không sửa model theo điểm test | Test RMSE 14,1, NASA 288 |

## Bước 5: Deep Learning với LSTM (PyTorch)

| Thuật ngữ | Giải thích ngắn | Ví dụ trong project |
|---|---|---|
| **Tensor** | Mảng nhiều chiều của PyTorch: như `np.array`, thêm GPU và autograd | Input LSTM: tensor (batch, 30, 14) |
| **Gradient** | ∂loss/∂w: tăng w một chút thì loss tăng hay giảm, nhanh cỡ nào. Dương → giảm w | loss = (2w − 4)², tại w = 3: gradient = 8 |
| **Autograd / backpropagation** | PyTorch ghi lại phép tính, `loss.backward()` đi ngược từ loss về mọi weight theo chain rule | Một lệnh tính gradient cho cả 6.177 weight |
| **Gradient descent** | Lặp: w ← w − learning rate × gradient | Tìm lại đúng w, b của Linear Regression |
| **Training loop** | forward → loss → backward → optimizer step (và `zero_grad` vì PyTorch cộng dồn gradient) | Mục 5.2 và 5.6 |
| **Learning rate** | Độ dài mỗi bước. Quá lớn: diverge. Quá nhỏ: hội tụ rất chậm | lr 1,05: RMSE 96 → 3.797; lr 0,005: còn 68 sau 40 bước |
| **Loss function (MSE)** | Thứ model tối thiểu hóa khi train; MSE = trung bình bình phương sai số | Label chia 125 để loss có độ lớn khoảng 1 |
| **Optimizer (Adam)** | Gradient descent có momentum và bước riêng cho từng weight; lr mặc định 0,001 thường dùng được | `torch.optim.Adam(model.parameters(), lr=1e-3)` |
| **Batch / epoch** | Batch: số mẫu cho một lần update. Epoch: một lượt qua toàn bộ tập train | Batch 256 → 57 update mỗi epoch |
| **Shuffle** | Xáo thứ tự mẫu mỗi epoch, để batch không toàn cycle liền nhau của một engine | Chỉ shuffle tập train |
| **Neuron / layer / activation** | Neuron: tổng có trọng số + activation (non-linear). Không có activation thì nhiều layer vẫn chỉ là linear model | `tanh`, `sigmoid` trong LSTM; `nn.Linear(32, 1)` |
| **RNN / hidden state** | Đọc sequence từng bước, mang theo hidden state làm "trí nhớ" | Hidden state 32 số ở cycle cuối → RUL |
| **Vanishing gradient** | Gradient bị nhân liên tiếp qua nhiều bước nên tiêu biến; RNN thường không học được quan hệ xa | Vấn đề mà LSTM giải quyết |
| **LSTM (gates, cell state)** | Cell state cập nhật bằng phép cộng; forget/input/output gate (sigmoid, 0–1) quyết định quên, ghi, xuất | 1 layer, hidden 32: 6.144 weight |
| **Sequence / padding** | Mẫu = 30 cycle gần nhất × 14 sensor. Cycle đầu chưa đủ 30: lặp lại cycle đầu (edge padding), không điền 0 | X_fit (14.379, 30, 14) |
| **Dropout** | Lúc train ngẫu nhiên tắt một phần neuron để chống overfit; `model.eval()` thì tắt dropout | Dropout 0,2 trước layer Linear |
| **Early stopping / patience** | Dừng khi loss trên tập riêng không tốt hơn sau K epoch, lấy lại weight tốt nhất | Patience 10, best epoch 15; ES set là 10 engine tách từ train, không dùng validation |
| **Learning curve** | Train và validation loss theo epoch: cùng giảm = đang học; train giảm, validation đứng/tăng = overfit | Train 13,3 ≈ ES 12,2 ở epoch 15 |
| **Seed variance** | Cùng cấu hình, đổi random seed cho model khác. Báo cáo trung bình ± std của nhiều seed | Val 12,43 ± 0,20; test 14,05 đến 16,65 |
| **Ensemble nhiều seed** | Trung bình dự đoán của nhiều model, giảm variance (như bagging) | Val 11,92, tốt hơn cả 3 seed đơn lẻ |
| **Deep Learning hay ML cổ điển** | Ít dữ liệu dạng bảng và feature tốt: Gradient Boosting. Nhiều dữ liệu thô tần số cao (rung động, ảnh): Deep Learning | Test: GB 14,1 / 288; LSTM ensemble 15,0 / 403 |

## Bước 6: Giải thích model (SHAP)

| Thuật ngữ | Giải thích ngắn | Ví dụ trong project |
|---|---|---|
| **Explainability / interpretability** | Trả lời "vì sao model dự đoán như vậy"; kỹ sư chỉ tin và dùng model khi lý do khớp với vật lý | "Engine 5 còn 14 cycle vì s9, s2, s4, s15 đều ở mức sắp hỏng" |
| **Global / local explanation** | Global: model dựa vào feature nào trên toàn bộ dữ liệu. Local: vì sao một dự đoán cụ thể ra con số đó | Summary plot (global), waterfall plot (local) |
| **Permutation importance** | Xáo trộn một feature trên validation, đo metric xấu đi bao nhiêu. Dùng được với mọi model | Xáo `s9_mean10`: RMSE tăng 3,3 cycle |
| **Group permutation** | Xáo cả nhóm feature cùng lúc bằng một hoán vị, để feature "anh em" không đỡ cho nhau | Nhóm `s9+s14`: 8,64, gấp đôi tổng từng feature (4,26) |
| **Drop-column importance** | Bỏ hẳn feature rồi **train lại**, đo metric xấu đi: thông tin mà feature khác không có | Bỏ `s4`: +0,09 CV RMSE; bỏ cặp `s9`/`s14`: +1,44 |
| **Correlated feature (trong importance)** | Feature trùng thông tin làm importance bị chia nhỏ (từng cái trông yếu) hoặc thổi phồng (permutation tạo dữ liệu không có thật) | `s9`/`s14` (r = 0,96) |
| **Shapley value** | Từ lý thuyết trò chơi: chia "lợi nhuận" công bằng bằng cách lấy trung bình đóng góp của mỗi người chơi qua mọi thứ tự tham gia | Người chơi = feature, lợi nhuận = dự đoán − trung bình |
| **SHAP value** | Đóng góp của một feature vào **một** dự đoán, đơn vị là cycle RUL. Âm: kéo RUL xuống (trông gần hỏng); dương: đẩy lên (trông khỏe) | `s4_mean10` = −10,8 ở cycle cuối engine 54 |
| **Base value (expected value)** | Dự đoán trung bình khi chưa biết gì về máy; điểm xuất phát của mọi giải thích | 86,96 = RUL trung bình trên train |
| **Additivity (tính cộng)** | base value + tổng SHAP của mọi feature = dự đoán. Nhờ đó cộng SHAP theo sensor là hợp lệ | Sai số 2·10⁻¹³ |
| **TreeExplainer** | Tính SHAP **chính xác** và nhanh cho model cây; model khác (LSTM) phải dùng explainer xấp xỉ, chậm hơn | 4 giây cho 4.070 dòng × 84 feature |
| **Summary plot (beeswarm)** | Mỗi chấm là một dòng, trục x là SHAP, màu là giá trị feature: cho biết feature nào quan trọng và theo chiều nào | `s4_mean10` cao (đậm) nằm bên trái: nhiệt độ cao → RUL thấp |
| **Dependence plot** | Giá trị feature (x) và SHAP của nó (y): cho thấy **hình dạng** quan hệ | `s4_mean10`: phẳng, rồi gãy tại 1.412,5 |
| **Waterfall plot** | Từ base value, từng feature cộng/trừ vào cho tới dự đoán của một dòng | Engine 5, cycle 249: 87,0 → 14,1 |
| **Univariate correlation và model importance** | Correlation đo một sensor đứng riêng; importance đo thông tin sensor **thêm vào** khi đã có sensor khác. Hai thứ hạng có thể rất khác nhau | `s9`: hạng 13 theo EDA, hạng 4 theo SHAP (Spearman 0,26) |

## Bước 7: Chính sách dừng máy theo chi phí

| Thuật ngữ | Giải thích ngắn | Ví dụ trong project |
|---|---|---|
| **Maintenance policy** | Quy tắc quyết định **khi nào** dừng máy bảo trì; model chỉ tạo ra tiền khi có policy dùng nó | Run-to-failure, scheduled, predictive |
| **Run-to-failure** | Chạy tới khi hỏng rồi sửa: không bỏ phí tuổi thọ, nhưng lần nào cũng trả chi phí hỏng | 49,1 / 1.000 cycle |
| **Scheduled (preventive) maintenance** | Bảo trì mỗi T cycle, bất kể tình trạng máy; T phải an toàn cho engine yếu nhất | T* = 127, bỏ phí 39% tuổi thọ |
| **Predictive / condition-based maintenance** | Dừng dựa trên tình trạng máy đo được (RUL dự đoán ≤ θ) | θ* = 11: 5,17 / 1.000 cycle, tiết kiệm 34% |
| **Decision threshold (θ)** | Ngưỡng biến một con số liên tục thành quyết định có/không; là quyết định kinh doanh, chọn bằng chi phí | Dừng khi RUL dự đoán ≤ 11 |
| **Cost model (C_pm, C_fail)** | Giả định chi phí cho từng kết cục; chỉ **tỷ lệ** giữa chúng ảnh hưởng tới quyết định | C_pm = 1, C_fail = 10 |
| **Cost rate (renewal-reward)** | Tổng chi phí / tổng thời gian vận hành; tự tính tiền cho tuổi thọ bỏ phí, công bằng giữa các policy | Tổng chi phí đều 20, nhưng 2.540 so với 3.869 cycle |
| **Out-of-fold (OOF) prediction** | Dự đoán cho mỗi dòng bằng model **không** train trên engine đó (`cross_val_predict` + `GroupKFold`); dùng để chọn ngưỡng không bị lạc quan | Train in-sample RMSE 6,8 so với OOF 13,7 |
| **Asymmetric cost curve** | Lệch ngưỡng về hai phía tốn khác nhau: phía rủi ro là vách đứng, phía an toàn là dốc thoải | θ* − 5: +84%; θ* + 5: +3% |
| **Safety margin** | Cố ý chọn ngưỡng an toàn hơn tối ưu một chút, như phí bảo hiểm cho rủi ro dữ liệu chưa thấy | θ = 16 vẫn tiết kiệm 32% |
| **False positive / false negative (bảo trì)** | FP: dừng máy khi còn khỏe (bỏ phí, chi phí mềm). FN: không cảnh báo khi sắp hỏng (C_fail, chi phí cứng) | FN đắt gấp 10 lần |
| **Precision / recall** | Precision = TP/(TP+FP): alarm có đúng không. Recall = TP/(TP+FN): bắt được bao nhiêu trường hợp sắp hỏng | Theo dòng: 1,00 / 0,35; theo engine: 20/20 dừng kịp |
| **F1 và metric theo chi phí** | F1 coi FP và FN ngang giá; khi chi phí không đối xứng, ngưỡng tối ưu theo F1 khác ngưỡng tối ưu theo tiền | θ_F1 = 31 đắt hơn θ* 12% |
| **Sensitivity analysis** | Đổi giả định (tỷ lệ chi phí) rồi xem quyết định và kết luận có đổi không | Tỷ lệ 5, 10, 20: vẫn tiết kiệm 34–41% |
| **Paired bootstrap** | Rút lại cùng một bộ engine cho cả hai policy để so sánh, loại nhiễu do engine dễ/khó | Tiết kiệm 34%, khoảng 90%: 29–39% |
| **Value of accuracy** | Model tốt hơn được quy ra tiền: sai số nhỏ hơn → biên an toàn hẹp hơn → bỏ phí ít hơn | Ridge 88%, GB 92% mức tiết kiệm tối đa |
