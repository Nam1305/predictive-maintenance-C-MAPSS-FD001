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

**Thư viện**

| Thư viện | Vai trò |
|---|---|
| NumPy | Tính toán mảng và ma trận, nền móng cho các thư viện khác |
| pandas | Đọc, lọc, gom nhóm dữ liệu dạng bảng |
| Matplotlib | Vẽ biểu đồ |
| scikit-learn | Thuật toán ML cổ điển, chia dữ liệu, đánh giá model |
| PyTorch | Deep Learning |
| SHAP | Giải thích dự đoán của model |
