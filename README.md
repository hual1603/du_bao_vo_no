# Đề 2: Dự báo vỡ nợ và Chấm điểm tín dụng khách hàng thẻ (Fintech)

Dự án môn **Học máy nâng cao** — triển khai thuật toán lõi hoàn toàn bằng NumPy (tối ưu hóa Gradient Descent, PLA/Pocket, Mạng Neural nhiều lớp MLP, PCA & Fisher LDA hai lớp) kết hợp quy trình tiền xử lý chống rò rỉ dữ liệu và đánh giá bài toán rủi ro tín dụng.

---

## 1. Nguồn dữ liệu & Kiểm chứng toàn vẹn

- **Bộ dữ liệu**: Default of Credit Card Clients (UCI Machine Learning Repository, ID 350) — tác giả I-Cheng Yeh & Che-hui Lien (2009).
- **Trang gốc**: <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>
- **Tệp dữ liệu**: `default of credit card clients.xls` (30.000 mẫu × 24 biến sau bỏ cột `ID`, 2 dòng tiêu đề, cột trạng thái kỳ gần nhất đặt tên là `PAY_0`).
- **Kích thước tệp**: `5,539,328 bytes` (`5.28 MB`).
- **Mã băm SHA-256**: `4cd2b8c533ea16075de5d8869dc3cac5c3149a2045cf2f2364cfabc386094900`
- **Ngày tải / kiểm chứng**: `2026-12-08` (kiểm chứng tự động qua `python download_data.py`).

---

## 2. Cấu trúc dự án & Phân công 4 thành viên

| Tệp mã nguồn | Thành viên phụ trách | Chức năng chính |
| --- | --- | --- |
| `download_data.py`, `data/download_data.py` | Thành viên 1 | Tải tự động từ UCI ID 350 (hoặc `ucimlrepo`), tính kích thước & SHA-256, xuất `outputs/data_metadata.json` |
| `data_prep.py` | Thành viên 1 | Xử lý 2 dòng tiêu đề, gộp mã ẩn `EDUCATION {0,5,6}->4` & `MARRIAGE {0}->3`, kiểm chứng mã `PAY_0`, One-Hot & z-score fit trên Train, chia phân tầng 60/20/20 (`SEED = 2026 + G`), vẽ 5 biểu đồ EDA |
| `features.py`, `feature.py` | Thành viên 1 | Xây dựng 14 đặc trưng nghiệp vụ (6 nhóm), kiểm chứng giả định `PAY_AMTk / BILL_AMT{k+1}`, tự cài đặt `NumpyPCA` & `NumpyBinaryLDA` (đối chiếu `sklearn`), chọn đặc trưng 3 họ (IV, SFS, L1), thực nghiệm B6.5 & vẽ 5 biểu đồ Chương 3 |
| `run_all.py` | Thành viên 1 | Điều phối toàn bộ pipeline từ tải dữ liệu đến TV2–TV4 chỉ bằng 1 lệnh duy nhất |
| `optim_linear.py`, `perceptron.py` | Thành viên 2 | Batch/SGD/Mini-batch/Momentum Logistic Regression, kiểm tra gradient, PLA/Pocket & kiểm tra khả tách tuyến tính LP |
| `mlp.py`, `hand_calc.py` | Thành viên 3 | MLP NumPy (ReLU/tanh/sigmoid, L2), kiểm tra gradient đa tầng, script đối chiếu 6 mẫu tính tay |
| `evaluate.py` | Thành viên 4 | Yêu cầu riêng R1–R4 (Scorecard WoE, Sorting Smoothing, Chi phí, XAI & Fairness) và đánh giá tập Test (Bootstrap CI) |
| `build_report_tv1.py` | Thành viên 1 | Sinh bản thảo báo cáo Word phần TV1 (`Bao_Cao_ThanhVien1_De2.docx`) trực tiếp từ số liệu & hình ảnh trong `outputs/` |

---

## 3. Hướng dẫn cài đặt & Chạy tái lập 100%

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy toàn bộ pipeline bằng một lệnh duy nhất
Nhóm sử dụng mã nhóm `G = 1`, tương ứng hạt giống `SEED = 2026 + 1 = 2027`:

```bash
python run_all.py --seed 2027
```

### Chạy riêng từng mô-đun của Thành viên 1
```bash
python download_data.py
python data_prep.py
python build_report_tv1.py
```

---

## 4. Đầu ra được sinh tự động (`outputs/`)

- **`outputs/data_metadata.json`**: Kích thước, mã SHA-256, ngày tải/kiểm chứng tệp UCI ID 350.
- **`outputs/run_summary.json`**: Tổng hợp thông số chạy, kiểm chứng PCA/LDA/gradient và kết quả tích hợp.
- **`outputs/figures/fig1_target_and_split.png` .. `fig5_correlation_heatmap.png`**: 5 biểu đồ EDA (300 DPI).
- **`outputs/figures/fig6_fisher_iv_comparison.png` .. `fig10_b65_feature_sets_hughes.png`**: 5 biểu đồ Chương 3 (Fisher/IV, PCA Scree, PCA Loadings, LDA 1D, B6.5 Hughes).
- **`outputs/tables/*.csv`**: Toàn bộ bảng từ điển 23 biến, phân bố Train/Val/Test, kiểm chứng mã ẩn `PAY_0`, kiểm chứng `PAY_AMTk/BILL_AMT{k+1}`, chỉ số Fisher/IV biến gốc & biến mới, bảng đối chiếu PCA & LDA với `sklearn`, tập đặc trưng chọn theo 3 họ và bảng hiệu năng B6.5.
