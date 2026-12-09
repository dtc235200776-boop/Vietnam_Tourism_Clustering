# Đề tài: Ứng dụng các thuật toán học máy không giám sát trong phân cụm điểm du lịch tại Việt Nam

- **Sinh viên thực hiện:** Trần Mạnh Trung
- **MSSV:** DTC235200776
- **Giảng viên hướng dẫn:** Tiến sĩ Trần Quang Quý

## Cấu trúc thư mục dự án

```text
Vietnam_Tourism_Clustering/
├── data/
│   ├── places.csv                 # Dữ liệu gốc (315 điểm du lịch Việt Nam)
│   └── places_excel_utf8bom.csv   # Bản UTF-8 BOM để mở trực tiếp trên Excel
├── notebooks/
│   └── 01_EDA_va_TienXuLy.ipynb   # Notebook Giai đoạn 1 & 2 (EDA + Tiền xử lý)
├── models/                        # Nơi lưu mô hình đã huấn luyện (.pkl) ở Giai đoạn 3
├── docs/
│   └── DTC235200776_TranManhTrung_SuonDuAn.docx  # Sườn dự án nộp giảng viên
├── requirements.txt               # Danh sách thư viện Python cần thiết
└── README.md
```

## Cách chạy nhanh trên Google Colab (Khuyên dùng)
1. Truy cập [colab.research.google.com](https://colab.research.google.com).
2. Chọn **Tải sổ tay lên (Upload notebook)** và chọn file `notebooks/01_EDA_va_TienXuLy.ipynb`.
3. Tải file `data/places.csv` lên phiên làm việc Colab và chạy lần lượt các ô lệnh.
