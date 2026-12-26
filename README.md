# Đề tài: Ứng dụng các thuật toán học máy không giám sát trong phân cụm điểm du lịch tại Việt Nam

- **Sinh viên thực hiện:** Trần Mạnh Trung
- **MSSV:** DTC235200776
- **Giảng viên hướng dẫn:** Tiến sĩ Trần Quang Quý

## Cấu trúc thư mục dự án

```text
Vietnam_Tourism_Clustering/
├── data/
│   ├── places.csv                     # Dữ liệu gốc (315 điểm du lịch Việt Nam)
│   ├── places_excel_utf8bom.csv       # Bản UTF-8 BOM để mở trực tiếp trên Excel
│   ├── places_cleaned.csv             # Dữ liệu sạch sau tiền xử lý (Giai đoạn 2)
│   ├── X_features.npy                 # Ma trận đặc trưng TF-IDF SVD + rating (315 x 31)
│   └── places_clustered.csv           # Dữ liệu đã gắn nhãn cụm & tọa độ PCA 2D (Giai đoạn 3 & 4)
├── notebooks/
│   ├── 01_EDA_va_TienXuLy.ipynb       # Giai đoạn 1 & 2: EDA + Tiền xử lý tiếng Việt
│   ├── 02_HuanLuyen_va_DanhGia.ipynb  # Giai đoạn 3: Huấn luyện & so sánh 4 thuật toán
│   └── 03_PhanTichCum_va_HoSo.ipynb   # Giai đoạn 4: Phân tích chuyên sâu & đặt tên 6 cụm
├── models/
│   ├── tfidf_vectorizer.pkl           # Bộ vector hóa TF-IDF
│   ├── svd_model.pkl                  # Mô hình giảm chiều TruncatedSVD (30 chiều)
│   ├── rating_scaler.pkl              # StandardScaler cho điểm rating
│   ├── preprocessing_config.pkl       # Tham số tiền xử lý (median_rating, stopwords...)
│   ├── kmeans_best_model.pkl          # Mô hình phân cụm tối ưu (K-Means, k = 6)
│   ├── gmm_model.pkl                  # Mô hình Gaussian Mixture (full, k = 6)
│   ├── agg_model.pkl                  # Mô hình Agglomerative Clustering (Ward, k = 6)
│   ├── pca_2d.pkl                     # Mô hình chiếu PCA 2D
│   ├── clustering_metadata.pkl        # Bảng chỉ số so sánh 4 thuật toán
│   └── cluster_labels.pkl             # Hồ sơ & tên ngữ nghĩa 6 cụm
├── docs/
│   └── DTC235200776_TranManhTrung_SuonDuAn.docx  # Sườn dự án nộp giảng viên
├── app.py                             # Giai đoạn 4: Ứng dụng Web Demo Streamlit
├── requirements.txt                   # Danh sách thư viện Python cần thiết
└── README.md
```

## Hướng dẫn chạy cục bộ (Local với môi trường `tourism`)

1. **Chạy các Notebook theo thứ tự** (trong VS Code chọn kernel `tourism` Python 3.11):
   - `notebooks/01_EDA_va_TienXuLy.ipynb` (Giai đoạn 1 & 2)
   - `notebooks/02_HuanLuyen_va_DanhGia.ipynb` (Giai đoạn 3)
   - `notebooks/03_PhanTichCum_va_HoSo.ipynb` (Giai đoạn 4 - Phần 1)
2. **Khởi chạy ứng dụng Web Demo Streamlit** (Giai đoạn 4 - Phần 2):
   ```powershell
   D:\Users\Admin\miniconda3\envs\tourism\python.exe -m streamlit run app.py
   ```
   *(Hoặc nếu đã kích hoạt môi trường `tourism` / cài gói từ `requirements.txt`: `streamlit run app.py`)*

## Deploy miễn phí lên Render (Link chạy chính thức)
Dự án đã có sẵn cấu hình chuẩn cho Render (`render.yaml`, `.python-version`, `.streamlit/config.toml`):
1. Đăng nhập [dashboard.render.com](https://dashboard.render.com) bằng tài khoản GitHub.
2. **Cách 1 (Khuyên dùng - Blueprint):** Chọn **New + -> Blueprint**, trỏ tới repo `Vietnam_Tourism_Clustering` -> Render tự đọc `render.yaml` và triển khai gói Free.
3. **Cách 2 (Web Service thủ công):** Chọn **New + -> Web Service**, nhánh `main`, **Build Command:** `pip install -r requirements.txt`, **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`, biến môi trường `PYTHON_VERSION=3.11.11`.

## Cách chạy nhanh trên Google Colab (cho Notebook)
1. Truy cập [colab.research.google.com](https://colab.research.google.com).
2. Chọn **Tải sổ tay lên (Upload notebook)** và mở lần lượt các file trong `notebooks/`.
3. Tải `data/places.csv` (hoặc các tệp trung gian trong `data/` và `models/`) lên phiên làm việc Colab và chạy lần lượt các ô lệnh.
