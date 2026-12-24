# Đề 2: Dự báo Vỡ nợ và Chấm điểm Tín dụng Khách hàng Thẻ (Fintech)

- **Môn học:** Học máy Nâng cao
- **Mã nhóm:** **`G = 10`** ⇒ **`SEED = 2026 + 10 = 2036`** (dùng thống nhất cho mọi phép ngẫu nhiên: chia dữ liệu, khởi tạo trọng số, xáo trộn mini-batch, chọn 6 mẫu tính tay, bootstrap CI).

---

## 1. Môi trường & Phiên bản thư viện

- **Python:** `3.12.10` (yêu cầu `>= 3.10`)
- **Thư viện chính (`requirements.txt`):**
  - `numpy>=1.24.0` (kiểm chứng trên `2.4.6`)
  - `pandas>=2.0.0` (kiểm chứng trên `3.0.3`)
  - `scipy>=1.10.0` (kiểm chứng trên `1.17.1`)
  - `matplotlib>=3.7.0` (kiểm chứng trên `3.10.9`)
  - `scikit-learn>=1.2.0` (kiểm chứng trên `1.8.0`)
  - `xlrd>=2.0.1`, `openpyxl>=3.1.0`
  - `pytest>=7.0.0` (kiểm thử đơn vị trong `tests/`)
  - `ucimlrepo>=0.0.7` (fallback tải tự động UCI ID 350)

### Cài đặt
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Nguồn dữ liệu & Kiểm chứng toàn vẹn

*(Theo quy định nộp bài, tệp dữ liệu gốc không commit kèm kho mã nguồn; chạy `python download_data.py` để tự động tải và kiểm chứng.)*

- **Tên bộ dữ liệu:** Default of Credit Card Clients (UCI Machine Learning Repository, **ID 350**) — I-Cheng Yeh & Che-hui Lien (2009).
- **Giấy phép:** `CC BY 4.0`
- **Đường dẫn gốc:** <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>
- **Đường dẫn ZIP trực tiếp:** <https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip>
- **Quy mô:** `30.000` khách hàng × `23` biến đầu vào + `1` nhãn nhị phân `default payment next month` (tỉ lệ vỡ nợ `22,12%`, 0 giá trị thiếu, 2 dòng tiêu đề, cột trạng thái tháng 9 tên là `PAY_0`).
- **Tệp dữ liệu:** `default of credit card clients.xls`
- **Kích thước:** `5,539,328 bytes` (`5.28 MB`)
- **Mã băm SHA-256:** `4cd2b8c533ea16075de5d8869dc3cac5c3149a2045cf2f2364cfabc386094900`
- **Ngày tải / kiểm chứng:** `2026-12-08` (siêu dữ liệu tự động lưu tại `tables/data_metadata.json`).

---

## 3. Hướng dẫn chạy tái lập 100%

### Chạy trọn bộ toàn bộ 4 thành viên (B1 → B9) bằng 1 lệnh duy nhất
```bash
python run_all.py --group 10
```
*(Tương đương `python run_all.py --seed 2036`.)*

### Chạy kiểm thử tự động (`tests/`)
```bash
python -m pytest -q
```

### Hoặc chạy riêng từng mô-đun
```bash
python download_data.py                                        # Tải & kiểm chứng SHA-256
python data_prep.py --group 10                                 # B1: Tiền xử lý & 5 biểu đồ EDA
python features.py --group 10                                  # B6: Đặc trưng mới, PCA/LDA NumPy, IV/SFS/L1, B6.5
python optim_linear.py --group 10                              # B3: GD/SGD/Mini-batch/Momentum, LR/Scaling, Sklearn
python perceptron.py --group 10                                # B4: LP, PLA/Pocket (5 seeds), vùng quyết định 2D
python mlp.py --group 10                                       # B5: MLP NumPy, grad check, kiến trúc, đối chứng Sklearn
python hand_calc.py --group 10                                 # B7: 6 mẫu tính tay đối chiếu B7.1–B7.3
python evaluate.py --all --group 10                            # B8 (R1–R4) & B9 (Test 1 lần, Bootstrap CI, 10 lỗi, PSI)
```

---

## 4. Nguyên tắc chia dữ liệu & Chống rò rỉ

- **Tỷ lệ chia phân tầng:** `60% Train (18.000) / 20% Val (6.000) / 20% Test (6.000)` bằng hai bước `train_test_split(..., stratify=..., random_state=2036)`.
- **Chống rò rỉ tuyệt đối:** Mọi phép fit (`StandardScaler`, ngưỡng cắt ngoại lai `PAY_RATIO_k`, ranh giới binning & WoE, PCA, LDA, chọn đặc trưng, chọn ngưỡng chi phí `tau`, chọn top-2 mô hình) chỉ học trên Train/Val. Tập Test chỉ mở khóa duy nhất một lần trong `evaluate.run_final_eval`.

---

## 5. Cấu trúc mã nguồn & Bảng truy vết sản phẩm (Phụ lục D)

### Bảng số liệu (`tables/`)

| Tệp kết quả | Tệp mã nguồn | Hàm sinh | Nội dung chính |
| --- | --- | --- | --- |
| `tables/data_metadata.json` | `download_data.py` | `verify_or_download_data` | Nguồn, kích thước, SHA-256, ngày tải/kiểm chứng UCI ID 350 |
| `tables/run_summary.json` | `run_all.py` | `main` | Tổng hợp thông số chạy toàn pipeline (`G=10`, `SEED=2036`) |
| `tables/b1_data_dictionary.csv` | `data_prep.py` | `build_data_dictionary` | Từ điển đầy đủ 23 biến gốc (kiểu, đơn vị, thang đo, miền giá trị) |
| `tables/b1_split_summary.csv` | `data_prep.py` | `prepare_data_bundle` | Phân bố kích thước và tỉ lệ nhãn trên Train/Val/Test |
| `tables/b1_hidden_pay_codes.csv` | `data_prep.py` | `analyze_hidden_pay_codes` | Kiểm chứng định lượng mã ẩn `PAY_0 ∈ {-2, -1, 0}` |
| `tables/b3_verification.csv` | `optim_linear.py` | `run_b3_experiments` | Grad check sai phân hữu hạn (`<=1e-6`) & đối chứng `sklearn` |
| `tables/b3_optimizers.csv` | `optim_linear.py` | `run_b3_experiments` | So sánh Batch GD, SGD, Mini-batch, Momentum theo số update |
| `tables/b3_lr_scaling.csv` | `optim_linear.py` | `run_b3_experiments` | 4 tốc độ học thang log & so sánh trước/sau z-score, số điều kiện Hessian |
| `tables/b4_lp_separability.csv` | `perceptron.py` | `run_b4_experiments` | Kết quả kiểm tra khả tách tuyến tính LP (HiGHS) |
| `tables/b4_pla_pocket_5seeds.csv` | `perceptron.py` | `run_b4_experiments` | Trung bình ± độ lệch chuẩn lỗi & Val Acc của PLA/Pocket (5 seeds) |
| `tables/b4_lr_invariance.csv` | `perceptron.py` | `run_b4_experiments` | Kiểm chứng tính bất biến của PLA theo tốc độ học khi `w0=0` |
| `tables/b4_model_comparison.csv` | `perceptron.py` | `run_b4_experiments` | So sánh PLA, Pocket, Logistic và MLP trên Validation |
| `tables/b5_grad_check.csv` | `mlp.py` | `run_b5_experiments` | Sai số tương đối gradient theo từng tầng (`W`, `b`) trên ≥2 kiến trúc |
| `tables/b5_arch_init_act.csv` | `mlp.py` | `run_b5_experiments` | So sánh 3 kiến trúc, khởi tạo 0/hằng/Xavier/He, ReLU/tanh/sigmoid |
| `tables/b5_optim_reg.csv` | `mlp.py` | `run_b5_experiments` | Mini-batch vs Momentum, L2 và Early Stopping |
| `tables/b5_sklearn_compare.csv` | `mlp.py` | `run_b5_experiments` | Đối chứng MLP NumPy với `MLPClassifier` (`scikit-learn`) |
| `tables/b6_orig_fisher_iv.csv` | `features.py` | `analyze_original_features` | Thang đo, Fisher và IV của 23 biến gốc |
| `tables/b6_payment_alignment.csv` | `features.py` | `verify_payment_alignment` | Kiểm chứng giả định `PAY_AMTk` trả cho `BILL_AMT{k+1}` |
| `tables/b6_new_features_fisher_iv.csv` | `features.py` | `analyze_engineered_features` | Công thức, Fisher & IV của 14 đặc trưng nghiệp vụ mới |
| `tables/b6_pca_variance_12.csv` | `features.py` | `run_pca_analysis` | Trị riêng NumPy vs sklearn & phương sai tích lũy 12 biến |
| `tables/b6_pca_bill6_variance.csv` | `features.py` | `run_pca_analysis` | PCA riêng 6 cột `BILL_AMT1..6` (câu hỏi nghiên cứu 3) |
| `tables/b6_pca_pay6_variance.csv` | `features.py` | `run_pca_analysis` | PCA riêng 6 cột `PAY_AMT1..6` |
| `tables/b6_pca_loadings_12.csv` | `features.py` | `run_pca_analysis` | Hệ số tải (loadings) PC1–PC4 trên 12 biến `BILL+PAY` |
| `tables/b6_pca_reconstruction.csv` | `features.py` | `run_pca_analysis` | Sai số tái tạo MSE/RMSE theo số thành phần `k` |
| `tables/b6_pca_verification.csv` | `features.py` | `run_pca_analysis` | Tổng hợp kiểm chứng PCA NumPy vs `sklearn` (`<=1e-6`) |
| `tables/b6_lda_verification.csv` | `features.py` | `run_lda_analysis` | Đối chiếu LDA hai lớp NumPy vs nghiệm đóng & `sklearn` |
| `tables/b6_lda_weights.csv` | `features.py` | `run_lda_analysis` | Trọng số `w_LDA` của từng đặc trưng |
| `tables/b6_feature_selection.csv` | `features.py` | `select_features_three_families` | Bảng tổng hợp chọn đặc trưng 3 họ (Lọc IV, Bọc SFS, Nhúng L1) |
| `tables/b6_l1_path.csv` | `features.py` | `select_features_three_families` | Đường chính quy hóa Logistic L1 theo `C` |
| `tables/b6_b65_comparison.csv` | `features.py` | `run_b65_feature_set_comparison` | So sánh B6.5 trên 8 bộ đặc trưng (3 seeds, mean ± std) |
| `tables/b7_six_samples.csv` | `hand_calc.py` | `run_b7_hand_calc` | 6 mẫu tính tay xen kẽ `+,-,+,-,+,-` (`SEED=2036`) |
| `tables/b7_hand_calc_summary.txt` | `hand_calc.py` | `run_b7_hand_calc` | Toàn bộ giá trị trung gian B7.1–B7.3 làm tròn 4 chữ số thập phân |
| `tables/woe_iv.csv`, `iv_summary.csv`, `score_table.csv`, `scorecard_*.csv`, `test_customers_*.csv` | `scorecard.py` | `run_r1_scorecard` | R1 — WoE/IV, Thẻ điểm tín dụng & 3 khách hàng Test |
| `tables/r2_ssm.csv`, `r2_reliability.csv`, `r2_comments.txt` | `ssm.py` | `run_r2_ssm` | R2 — Sorting Smoothing Method (Yeh & Lien, 2009) |
| `tables/r3_cost.csv`, `r3_comments.txt` | `cost_policy.py` | `run_r3_cost_policy` | R3 — Chính sách chi phí (`C_FN=5`, `C_FP=1`) |
| `tables/r4_reasons.csv`, `r4_fairness.csv`, `r4_proxy.csv`, `r4_discussion.txt` | `explain_fair.py` | `run_r4_explain_fair` | R4 — Reason codes, Fairness & Proxy correlations |
| `tables/test_summary.csv`, `bootstrap_paired.csv`, `errors_10.csv`, `error_groups.csv`, `psi.csv` | `evaluate.py` | `run_final_eval` | B9 — Tổng hợp Test 7 mô hình, Bootstrap CI, 10 lỗi, PSI |

### Biểu đồ (`figures/`)

| Tệp hình | Tệp mã nguồn | Hàm sinh | Nội dung |
| --- | --- | --- | --- |
| `figures/b1_target_and_split.png` | `data_prep.py` | `generate_eda_plots` | Mất cân bằng nhãn & kiểm chứng chia 60/20/20 |
| `figures/b1_pay0_hidden_codes.png` | `data_prep.py` | `generate_eda_plots` | Tần suất, tỉ lệ vỡ nợ & kiểm chứng mã ẩn `PAY_0` |
| `figures/b1_limit_age_distribution.png` | `data_prep.py` | `generate_eda_plots` | Phân bố `LIMIT_BAL` & `AGE` theo nhãn |
| `figures/b1_demographics_default_rate.png` | `data_prep.py` | `generate_eda_plots` | Tỉ lệ vỡ nợ kèm 95% CI theo `SEX`, `EDUCATION`, `MARRIAGE` |
| `figures/b1_correlation_heatmap.png` | `data_prep.py` | `generate_eda_plots` | Ma trận tương quan Pearson các biến định lượng/thứ tự |
| `figures/b3_optimizers_convergence.png` | `optim_linear.py` | `run_b3_experiments` | Hội tụ Batch, SGD, Mini-batch, Momentum theo số update |
| `figures/b3_lr_and_scaling.png` | `optim_linear.py` | `run_b3_experiments` | 4 tốc độ học thang log & ảnh hưởng chuẩn hóa z-score |
| `figures/b4_pla_pocket_errors.png` | `perceptron.py` | `run_b4_experiments` | Đường cong số lỗi PLA/Pocket qua 5 hạt giống |
| `figures/b4_decision_boundaries_2d.png` | `perceptron.py` | `run_b4_experiments` | Vùng quyết định 2D: Pocket vs Logistic vs MLP trên PC1–PC2 |
| `figures/b5_learning_curves.png` | `mlp.py` | `run_b5_experiments` | Đường cong học Train/Val BCE của MLP tốt nhất |
| `figures/b6_fisher_iv_comparison.png` | `features.py` | `generate_feature_plots` | Top 15 biến gốc & đặc trưng mới theo IV / Fisher |
| `figures/b6_pca_scree_cumulative.png` | `features.py` | `generate_feature_plots` | Scree plot & phương sai tích lũy PCA (12 biến, 6 BILL, 6 PAY) |
| `figures/b6_pca_loadings_pc1_pc2.png` | `features.py` | `generate_feature_plots` | Hệ số tải loadings của PC1 và PC2 |
| `figures/b6_lda_projection_distribution.png` | `features.py` | `generate_feature_plots` | Phân bố tọa độ chiếu 1D LDA trên Train & Val |
| `figures/b6_b65_feature_sets_hughes.png` | `features.py` | `generate_feature_plots` | So sánh B6.5 (mean ± std) & dấu hiệu hiện tượng Hughes |
| `figures/woe_trends.png`, `iv_bar.png`, `score_distribution.png` | `scorecard.py` | `plot_*` | R1 — WoE đơn điệu, IV, phân phối điểm thẻ Test |
| `figures/r2_ssm_logistic.png`, `r2_ssm_mlp.png` | `ssm.py` | `plot_ssm` | R2 — Scatter SSM, hồi quy & Reliability diagram |
| `figures/r3_strategy.png` | `cost_policy.py` | `plot_strategy` | R3 — Đường cong chiến lược & chi phí theo ngưỡng |
| `figures/r4_reasons.png`, `r4_fairness.png`, `r4_proxy.png` | `explain_fair.py` | `plot_*` | R4 — Reason codes, Fairness & tương quan proxy |
| `figures/roc_all.png`, `bootstrap_diff.png` | `evaluate.py` | `_plot_*` | B9 — Đường cong ROC 7 mô hình & Paired Bootstrap |
