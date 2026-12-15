# Dự báo Vỡ nợ và Chấm điểm Tín dụng Khách hàng Thẻ (Đề 2 — Học máy Nâng cao)

Bộ dữ liệu: **Default of Credit Card Clients** (UCI Machine Learning Repository, ID 350 — I-Cheng Yeh, 2009), gồm 30.000 khách hàng thẻ tín dụng tại Đài Loan với 23 biến đầu vào và nhãn nhị phân `default payment next month` (tỷ lệ vỡ nợ ≈ 22,12%).

---

## 1. Nguyên tắc chia dữ liệu & Chống rò rỉ

- **Tỷ lệ chia phân tầng:** **60% Train (18.000) / 20% Val (6.000) / 20% Test (6.000)** thông qua hai bước `train_test_split(..., stratify=..., random_state=SEED)` đồng nhất trên toàn bộ các module (`data_prep.py`, `scorecard.py`, `ssm.py`, `cost_policy.py`, `explain_fair.py`, `evaluate.py`).
- **Hạt giống cố định:** `SEED = 2026 + G` (mặc định `G = 1` → `SEED = 2027`).
- **Chống rò rỉ tuyệt đối:** Mọi phép học tham số (`StandardScaler`, ranh giới binning & WoE, hệ số mô hình, chọn ngưỡng chi phí `tau`, chọn top-2 mô hình theo `Val AUC`) chỉ sử dụng tập Train hoặc Val. Tập Test chỉ được mở khoá chấm **đúng một lần** trong `evaluate.run_final_eval` (gọi lần 2 trong cùng tiến trình sẽ raise `RuntimeError`).

---

## 2. Cấu trúc mã nguồn

### Module nền tảng (TV1, TV2, TV3)
- `data/download_data.py` — Kiểm tra tồn tại, kích thước và mã băm SHA-256 của tệp dữ liệu UCI.
- `data_prep.py` — Làm sạch mã ẩn (`EDUCATION ∈ {0,5,6} → 4`, `MARRIAGE = 0 → 3`), One-Hot encoding, chia 60/20/20 và chuẩn hoá z-score trên Train.
- `feature.py` — Xây dựng đặc trưng nghiệp vụ (`UTIL_1`, `UTIL_AVG_6M`, `PAY_RATIO_1..5`, `TOTAL_DELAY_MONTHS`, `MAX_DELAY_MONTHS`, `DEBT_TREND_6M`), PCA, LDA hai lớp và chọn đặc trưng 3 họ (Fisher, SFS, L1).
- `optim_linear.py` — Tự cài đặt Hồi quy Logistic L2 bằng NumPy (Batch GD, SGD, Mini-batch, Momentum) + kiểm tra gradient sai phân hữu hạn + đối chứng `sklearn`.
- `perceptron.py` — Tự cài đặt PLA, Pocket và kiểm tra tính khả tách tuyến tính bằng quy hoạch tuyến tính (`scipy.optimize.linprog`).
- `mlp.py` — Tự cài đặt MLP nhiều tầng (ReLU/tanh/sigmoid, L2, mini-batch) + kiểm tra gradient.

### Module phần Thành viên 4 (nhánh `feat/tv4`)
- `scorecard.py` (**R1**) — Phân nhóm đơn điệu trên Train, tính WoE/IV, huấn luyện Logistic WoE bằng `optim_linear.py`, quy đổi điểm chuẩn ngành (`PDO=20`, `Base Score=600`, `Base Odds=50:1`), chấm điểm 3 khách hàng Test đại diện.
- `ssm.py` (**R2**) — Cài đặt **Sorting Smoothing Method** (Yeh & Lien, 2009) cửa sổ `2n+1` (`n=50`), phá hoà theo trung bình nhóm không rò rỉ `Y`, hồi quy $P_i = A + B\cdot PD_i$, tính Brier score và vẽ Reliability diagram cho Logistic & MLP.
- `cost_policy.py` (**R3**) — Chính sách chi phí bất đối xứng ($C_{FN}=5, C_{FP}=1$), so sánh ngưỡng lý thuyết $\tau^* = C_{FP}/(C_{FP}+C_{FN}) = 1/6$ với ngưỡng thực nghiệm $\tau_{\text{emp}}$ tối ưu trên Val và đường cong chiến lược.
- `explain_fair.py` (**R4**) — (a) Trích xuất 3 reason codes hàng đầu cho 5 khách hàng Test rủi ro cao nhất và đối chiếu MLP (`gradient × input`); (b) Huấn luyện lại Logistic & MLP sau khi bỏ `SEX`, `MARRIAGE`, `AGE` (+ one-hot), đánh giá công bằng theo `SEX` (AUC, flag rate, miss rate, FPR, Demographic Parity, Equal Opportunity) và đo tương quan proxy trên Train (`Pearson r` cho `SEX`/`AGE`, correlation ratio $\eta$ cho `MARRIAGE`).
- `evaluate.py` (**B9 & Tích hợp TV4**) — Đánh giá Test 1 lần cho 7 mô hình (`Majority baseline`, `Logistic (biến gốc)`, `Logistic (biến mới)`, `Logistic WoE`, `PLA`, `Pocket`, `MLP`), Bootstrap CI 95% (1.000 lần), Paired Bootstrap cho top-2 theo `Val AUC`, phân tích 10 lỗi (5 FP, 5 FN) theo nhóm nguyên nhân và tính PSI (Train vs. Test). Hỗ trợ `--all` chạy trọn bộ R1–R4 + B9.
- `tests/` — Bộ kiểm thử `pytest` cho toàn bộ 5 module TV4 (`test_scorecard.py`, `test_ssm.py`, `test_cost_policy.py`, `test_explain_fair.py`, `test_evaluate.py`).

> **Lưu ý nhất quán đặc trưng giữa R2/R3/R4 và `evaluate.py`:** R2 (`ssm.py`), R3 (`cost_policy.py`) và R4 (`explain_fair.py`) dùng chung đầu vào biến gốc đã làm sạch từ `data_prep.py` để các ngưỡng $\tau_{\text{emp}}$ và hiệu chỉnh xác suất khớp 100% giữa R2–R3–R4; trong khi `evaluate.py` đánh giá song song cả biến gốc (`Logistic (biến gốc)`, `PLA`, `Pocket`) lẫn bộ biến mới của TV1 (`Logistic (biến mới)`, `MLP`) và `Logistic WoE`.

---

## 3. Cài đặt & Hướng dẫn chạy tái lập

### Cài đặt môi trường
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
```

### Chạy kiểm thử tự động
```bash
pytest -v
```

### Chạy trọn bộ phần Thành viên 4 (1 lệnh duy nhất)
```bash
python evaluate.py --all --data "default of credit card clients.xls" --outdir . --group 1
```

### Hoặc chạy từng module riêng lẻ
```bash
# R1 - Thẻ điểm tín dụng (WoE/IV & Scorecard)
python scorecard.py --data "default of credit card clients.xls" --outdir . --group 1

# R2 - Sorting Smoothing Method (Yeh & Lien 2009)
python ssm.py --data "default of credit card clients.xls" --outdir . --group 1

# R3 - Chính sách chi phí (C_FN=5, C_FP=1)
python cost_policy.py --data "default of credit card clients.xls" --outdir . --group 1

# R4 - Reason codes & Fairness
python explain_fair.py --data "default of credit card clients.xls" --outdir . --group 1

# B9 - Đánh giá tổng hợp tập Test (7 mô hình, Bootstrap, 10 lỗi, PSI)
python evaluate.py --data "default of credit card clients.xls" --outdir . --group 1
```

*(Thay `--group 1` bằng mã nhóm `G` hoặc truyền trực tiếp `--seed <2026+G>`.)*

---

## 4. Bảng truy vết sản phẩm (Phụ lục D)

### Bảng số liệu (`tables/`)

| Tệp bảng | Tệp mã nguồn | Hàm sinh kết quả | Nội dung chính |
|---|---|---|---|
| `tables/woe_iv.csv` | `scorecard.py` | `run_r1_scorecard` / `build_woe_table` | Chi tiết từng bin, `%good`, `%bad`, `WoE`, `IV` của các biến (Train) |
| `tables/iv_summary.csv` | `scorecard.py` | `run_r1_scorecard` / `summarize_iv` | Xếp hạng IV, số bin, trạng thái đơn điệu/loại biến |
| `tables/score_table.csv` | `scorecard.py` | `run_r1_scorecard` / `build_score_table` | Bảng quy đổi điểm thành phần từng bin (`PDO=20`, `600@50:1`) |
| `tables/scorecard_coefficients.csv` | `scorecard.py` | `run_r1_scorecard` | Hệ số Logistic WoE và kiểm tra dấu âm kỳ vọng |
| `tables/scorecard_constants.csv` | `scorecard.py` | `run_r1_scorecard` | Các hằng số `PDO`, `Factor`, `Offset`, `Base Points`, AUC Train/Val/Test |
| `tables/test_customers_summary.csv` | `scorecard.py` | `run_r1_scorecard` / `select_three_customers` | 3 khách hàng Test đại diện (rủi ro cao / trung bình / thấp) |
| `tables/test_customers_detail.csv` | `scorecard.py` | `run_r1_scorecard` / `score_customers` | Phân rã điểm từng biến của 3 khách hàng đại diện |
| `tables/r2_ssm.csv` | `ssm.py` | `run_r2_ssm` / `evaluate_pd` | Hệ số `A`, `B`, `R²`, `Brier_PD`, `Brier_smoothed` (Logistic & MLP) |
| `tables/r2_reliability.csv` | `ssm.py` | `run_r2_ssm` / `quantile_reliability` | Tọa độ 10 bin phân vị Reliability diagram |
| `tables/r2_comments.txt` | `ssm.py` | `run_r2_ssm` / `build_comments` | Nhận xét đối chiếu trực tiếp với bài gốc Yeh & Lien (2009) |
| `tables/r3_cost.csv` | `cost_policy.py` | `run_r3_cost_policy` / `evaluate_policy` | Chi phí, FN/FP/TP/TN, Precision/Recall tại $\tau^*$, $\tau_{\text{emp}}$, `none`, `all` |
| `tables/r3_comments.txt` | `cost_policy.py` | `run_r3_cost_policy` / `build_comments` | Phân tích chênh lệch $\tau_{\text{emp}}$ vs. $\tau^*$ gắn với hiệu chỉnh R2 |
| `tables/r4_reasons.csv` | `explain_fair.py` | `run_r4_explain_fair` / `_build_reason_table` | Top-3 reason codes của 5 khách hàng PD cao nhất & tỉ lệ trùng với MLP |
| `tables/r4_fairness.csv` | `explain_fair.py` | `run_r4_explain_fair` / `_evaluate_variant` | So sánh AUC, flag rate, miss rate, FPR, DP diff, EO diff theo `SEX` (trước/sau) |
| `tables/r4_proxy.csv` | `explain_fair.py` | `run_r4_explain_fair` / `proxy_correlations` | Tương quan proxy trên Train (`Pearson r` cho `SEX`/`AGE`, `eta` cho `MARRIAGE`) |
| `tables/r4_discussion.txt` | `explain_fair.py` | `run_r4_explain_fair` / `build_discussion` | Thảo luận định lượng về giải thích mô hình, fairness và proxy |
| `tables/test_summary.csv` | `evaluate.py` | `run_final_eval` | Bảng tổng hợp 7 mô hình trên Test kèm Bootstrap 95% CI |
| `tables/bootstrap_paired.csv` | `evaluate.py` | `run_final_eval` / `paired_bootstrap_auc_diff` | Kiểm định Paired Bootstrap giữa top-2 mô hình (chọn theo `Val AUC`) |
| `tables/errors_10.csv` | `evaluate.py` | `run_final_eval` / `analyze_errors` | Chi tiết 5 FP và 5 FN tự tin nhất của mô hình tốt nhất |
| `tables/error_groups.csv` | `evaluate.py` | `run_final_eval` / `analyze_errors` | Thống kê phân nhóm nguyên nhân lỗi FP/FN |
| `tables/psi.csv` | `evaluate.py` | `run_final_eval` / `_psi_with_bin_count` | Chỉ số PSI (Train vs. Test) cho PD và 5 đặc trưng chính |

### Biểu đồ (`figures/`)

| Tệp hình | Tệp mã nguồn | Hàm sinh hình | Mô tả |
|---|---|---|---|
| `figures/woe_trends.png` | `scorecard.py` | `plot_woe_trends` | Xu hướng đơn điệu WoE theo bin của các biến thẻ điểm |
| `figures/iv_bar.png` | `scorecard.py` | `plot_iv` | Biểu đồ xếp hạng Information Value (IV) |
| `figures/score_distribution.png` | `scorecard.py` | `plot_score_distribution` | Phân phối điểm thẻ trên tập Test theo hai lớp Good/Bad |
| `figures/r2_ssm_logistic.png` | `ssm.py` | `plot_ssm` | Scatter SSM + hồi quy + Reliability diagram cho Logistic |
| `figures/r2_ssm_mlp.png` | `ssm.py` | `plot_ssm` | Scatter SSM + hồi quy + Reliability diagram cho MLP |
| `figures/r3_strategy.png` | `cost_policy.py` | `plot_strategy` | Đường cong chiến lược trên Test & đồ thị chi phí theo $\tau$ trên Val |
| `figures/r4_reasons.png` | `explain_fair.py` | `plot_reasons` | Top-3 biến kéo điểm xuống cho 5 khách hàng PD cao nhất |
| `figures/r4_fairness.png` | `explain_fair.py` | `plot_fairness` | So sánh công bằng trước/sau khi bỏ thuộc tính nhạy cảm theo `SEX` |
| `figures/r4_proxy.png` | `explain_fair.py` | `plot_proxy` | Top-10 biến proxy còn lại với `SEX`, `MARRIAGE`, `AGE` |
| `figures/roc_all.png` | `evaluate.py` | `_plot_roc_all` | Đường cong ROC tổng hợp cả 7 mô hình trên tập Test |
| `figures/bootstrap_diff.png` | `evaluate.py` | `_plot_bootstrap_diff` | Phân phối hiệu AUC Paired Bootstrap và khoảng tin cậy 95% |
