# -*- coding: utf-8 -*-
"""
Kịch bản chạy toàn bộ thực nghiệm của Thành viên 3 (Đề 2 - Học máy nâng cao 004295):
  - Khối B6.1: Phân tích thang đo, Fisher & IV các đặc trưng gốc (trên Train).
  - Khối B6.2: Xây dựng >= 5 đặc trưng mới, kiểm chứng PAY_AMTk/BILL_AMTk+1, Fisher & IV trước/sau.
  - Khối B6.4: Chọn đặc trưng theo 3 họ (Lọc IV, Bọc SFS, Nhúng L1).
  - Khối B6.5: So sánh hiệu năng các tập đặc trưng (đánh giá hiện tượng Hughes).
  - Yêu cầu R1: Phân nhóm WoE/IV >= 8 biến, Logistic trên WoE bằng GD tự viết, Scorecard (PDO=20, 600@50:1),
                chấm minh họa 3 khách hàng Test.
  - Yêu cầu R3: Chính sách can thiệp theo chi phí (CFN=5, CFP=1), so sánh tau*=1/6 với tau_val, vẽ đường chiến lược.
  - Yêu cầu R4.a: 5 khách hàng rủi ro cao nhất tập Test & 3 lý do hàng đầu từ thẻ điểm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

from optim_linear import train_logistic_regression, predict_proba_linear
from mlp import train_mlp, predict_mlp_proba, relu, d_relu
from features_tv3 import (
    TARGET_COL,
    ORIGINAL_FEATURE_SCALES,
    load_clean_splits_df,
    engineer_domain_features,
    verify_payment_alignment,
    rank_features_fisher_iv,
    select_features_three_families,
    evaluate_feature_sets_hughes,
    extract_b7_hand_calc_samples,
)
from scorecard import (
    PDO,
    BASE_POINTS,
    BASE_ODDS,
    FACTOR,
    OFFSET,
    CreditScorecard,
    evaluate_cost_policy,
    find_optimal_tau_on_val,
    explain_top_risk_customers,
    compare_top_risk_scorecard_vs_mlp,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs_tv3"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def run_all_tv3(group_g: int = 1):
    data_file = ROOT / "default of credit card clients.xls"
    if not data_file.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {data_file}")

    print("=" * 80)
    print(f"[*] KHỞI CHẠY THỰC NGHIỆM THÀNH VIÊN 3 - ĐỀ 2 (NHÓM G={group_g:02d}, SEED={2026+group_g})")
    print("=" * 80)

    # 1. Đọc & chia dữ liệu
    df_tr, df_val, df_te, seed = load_clean_splits_df(str(data_file), group_g=group_g)
    orig_cols = list(ORIGINAL_FEATURE_SCALES.keys())

    # 2. Khối B6.2: Kiểm chứng thanh toán & Kỹ nghệ đặc trưng mới
    align_df = verify_payment_alignment(df_tr)
    align_df.to_csv(TAB_DIR / "b62_payment_alignment.csv", index=False, encoding="utf-8-sig")

    df_tr_fe = engineer_domain_features(df_tr)
    df_val_fe = engineer_domain_features(df_val)
    df_te_fe = engineer_domain_features(df_te)

    new_cols = [c for c in df_tr_fe.columns if c not in orig_cols and c != TARGET_COL]
    all_cols = orig_cols + new_cols
    print(f"[+] Đã tạo {len(new_cols)} đặc trưng mới: {new_cols}")

    # 3. Khối B6.1 & B6.2: Bảng Fisher & IV gốc và sau khi thêm đặc trưng mới
    rank_orig = rank_features_fisher_iv(df_tr_fe, orig_cols)
    rank_orig.to_csv(TAB_DIR / "b61_orig_fisher_iv.csv", index=False, encoding="utf-8-sig")

    rank_all = rank_features_fisher_iv(df_tr_fe, all_cols)
    rank_all.to_csv(TAB_DIR / "b62_all_fisher_iv.csv", index=False, encoding="utf-8-sig")

    # Vẽ Hình 3.1: So sánh IV Top 15 biến gốc và mới
    top15 = rank_all.head(15).iloc[::-1]
    plt.figure(figsize=(9, 5.5))
    colors = ["#d95f02" if grp == "Đặc trưng mới" else "#2b5c8f" for grp in top15["Nhóm"]]
    plt.barh(top15["Đặc trưng"], top15["IV"], color=colors, edgecolor="black", linewidth=0.7)
    plt.axvline(0.02, color="gray", linestyle=":", label="Ngưỡng yếu (0,02)")
    plt.axvline(0.10, color="orange", linestyle="--", label="Ngưỡng trung bình (0,10)")
    plt.axvline(0.30, color="red", linestyle="--", label="Ngưỡng mạnh (0,30)")
    plt.xlabel("Information Value (IV) trên tập Train")
    plt.title("Top 15 đặc trưng có IV cao nhất (Cam: Đặc trưng mới, Xanh: Biến gốc)", fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_tv3_01_fisher_iv_top15.png")
    plt.close()

    # 4. Khối B6.4: Chọn lọc đặc trưng theo 3 họ (Lọc, Bọc, Nhúng)
    sel_res = select_features_three_families(df_tr_fe, all_cols, top_k=12, seed=seed)
    sel_res["l1_coefs"].to_csv(TAB_DIR / "b64_l1_embedded_coefs.csv", index=False, encoding="utf-8-sig")
    sel_summary = pd.DataFrame({
        "Họ chọn đặc trưng": ["Lọc (Filter - Top 12 IV)", "Nhúng (Embedded - L1 Lasso)", "Bọc (Wrapper - SFS Forward AUC)"],
        "Số lượng": [len(sel_res["filter_iv_top"]), len(sel_res["embedded_l1"]), len(sel_res["wrapper_sfs"])],
        "Danh sách đặc trưng giữ lại": [
            ", ".join(sel_res["filter_iv_top"]),
            ", ".join(sel_res["embedded_l1"]),
            ", ".join(sel_res["wrapper_sfs"]),
        ],
    })
    sel_summary.to_csv(TAB_DIR / "b64_feature_selection_3_families.csv", index=False, encoding="utf-8-sig")
    print("[+] Hoàn thành chọn đặc trưng 3 họ (Lọc, Nhúng, Bọc).")

    # 5. Khối B6.5: So sánh tập đặc trưng & Hiện tượng Hughes
    hughes_df = evaluate_feature_sets_hughes(
        df_tr_fe, df_val_fe, orig_cols, all_cols, sel_res["filter_iv_top"], seed=seed
    )
    hughes_df.to_csv(TAB_DIR / "b65_hughes_comparison.csv", index=False, encoding="utf-8-sig")
    print("\n--- Bảng B6.5: So sánh tập đặc trưng (Hiện tượng Hughes trên Val) ---")
    print(hughes_df.to_string(index=False))

    # =========================================================================
    # 6. YÊU CẦU R1: WoE/IV & THẺ ĐIỂM TÍN DỤNG (SCORECARD)
    # =========================================================================
    print("\n" + "-" * 70)
    print("[*] YÊU CẦU R1: Huấn luyện Thẻ điểm tín dụng (WoE/IV + Logistic GD tự viết)")
    print("-" * 70)
    sc = CreditScorecard(eta=0.05, epochs=120, alpha=0.005, seed=seed)
    sc.fit(df_tr_fe)

    # Lưu bảng WoE & Điểm thành phần
    sc_tbl = sc.scorecard_table.copy()
    sc_tbl.to_csv(TAB_DIR / "r1_woe_scorecard_table.csv", index=False, encoding="utf-8-sig")

    # Lưu tóm tắt IV từng biến trong Scorecard
    iv_sc_df = sc_tbl.groupby("feature", sort=False).agg(
        So_nhom=("bin", "count"),
        IV=("iv_total", "first"),
        Trong_so_w=("weight_w", "first"),
    ).reset_index().sort_values("IV", ascending=False)
    iv_sc_df.to_csv(TAB_DIR / "r1_scorecard_variables_iv.csv", index=False, encoding="utf-8-sig")

    # Đánh giá Scorecard trên Val & Test (chỉ dùng Test 1 lần sau khi fit xong)
    p_woe_val = sc.predict_proba(df_val_fe)
    p_woe_te = sc.predict_proba(df_te_fe)
    y_val = df_val_fe[TARGET_COL].values
    y_te = df_te_fe[TARGET_COL].values

    # Đối chứng thêm Logistic GD trên đặc trưng chuẩn hóa (gốc + mới) để so R3
    cat_cols = ["SEX", "EDUCATION", "MARRIAGE"]
    df_tr_enc = pd.get_dummies(df_tr_fe[all_cols], columns=cat_cols, drop_first=True, dtype=float)
    df_val_enc = pd.get_dummies(df_val_fe[all_cols], columns=cat_cols, drop_first=True, dtype=float).reindex(columns=df_tr_enc.columns, fill_value=0.0)
    df_te_enc = pd.get_dummies(df_te_fe[all_cols], columns=cat_cols, drop_first=True, dtype=float).reindex(columns=df_tr_enc.columns, fill_value=0.0)

    scaler_fe = StandardScaler()
    X_tr_fe_sc = scaler_fe.fit_transform(df_tr_enc.values)
    X_val_fe_sc = scaler_fe.transform(df_val_enc.values)
    X_te_fe_sc = scaler_fe.transform(df_te_enc.values)

    res_fe = train_logistic_regression(
        X_tr_fe_sc, y_tr := df_tr_fe[TARGET_COL].values, method="mini-batch", lr=0.05, epochs=50, batch_size=256, alpha=0.01, seed=seed
    )
    w_fe, b_fe = res_fe["w"], float(res_fe["b"])
    p_fe_val = predict_proba_linear(X_val_fe_sc, w_fe, b_fe)
    p_fe_te = predict_proba_linear(X_te_fe_sc, w_fe, b_fe)

    print(f"    - Factor = {FACTOR:.4f}, Offset = {OFFSET:.4f}, Base Score = {sc.base_score:.4f}")
    print(f"    - WoE Scorecard Logistic | Val AUC = {roc_auc_score(y_val, p_woe_val):.4f} | Test AUC = {roc_auc_score(y_te, p_woe_te):.4f} | Test Brier = {brier_score_loss(y_te, p_woe_te):.4f}")
    print(f"    - FE Logistic (Z-score)  | Val AUC = {roc_auc_score(y_val, p_fe_val):.4f} | Test AUC = {roc_auc_score(y_te, p_fe_te):.4f} | Test Brier = {brier_score_loss(y_te, p_fe_te):.4f}")

    # Kiểm chứng tổng điểm thành phần khớp model score trên toàn bộ Test
    model_scores_te, comp_scores_te, detail_te = sc.score_customers(df_te_fe)
    max_score_diff = float(np.max(np.abs(model_scores_te - comp_scores_te)))
    print(f"    - Kiểm tra khớp tổng điểm thành phần vs mô hình (max diff): {max_score_diff:.2e}")

    # Chấm minh họa 3 khách hàng tập Test (1 rủi ro thấp, 1 trung bình, 1 rủi ro cao)
    order_te = np.argsort(model_scores_te)
    sample_indices = [int(order_te[10]), int(order_te[len(order_te) // 2]), int(order_te[-10])]
    demo_rows = []
    for label_case, idx in zip(["Rủi ro cao", "Rủi ro trung bình", "Rủi ro thấp"], sample_indices):
        row_d = detail_te.loc[idx]
        rec = {
            "Phân loại minh họa": label_case,
            "Chỉ số mẫu (Test)": idx,
            "Nhãn thực tế": int(y_te[idx]),
            "PD dự báo": round(float(row_d["PD_Pred"]), 4),
            "Base Score": round(float(row_d["Base_Score"]), 2),
        }
        for c in sc.features:
            rec[f"{c} (Nhóm | Điểm)"] = f"{row_d[f'bin_{c}']} | {row_d[f'pts_{c}']:+.2f}"
        rec["Tổng điểm thành phần"] = round(float(row_d["Sum_Components_Score"]), 2)
        rec["Điểm mô hình"] = round(float(row_d["Model_Score"]), 2)
        demo_rows.append(rec)
    demo_df = pd.DataFrame(demo_rows)
    demo_df.to_csv(TAB_DIR / "r1_demo_3_customers_test.csv", index=False, encoding="utf-8-sig")

    # Vẽ Hình 3.2: Đường cong WoE của 4 biến chủ đạo (kiểm tra tính đơn điệu)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    key_vars = ["PAY_0", "UTIL_1", "LIMIT_BAL", "TOTAL_DELAY_MONTHS"]
    for ax, col in zip(axes.ravel(), key_vars):
        tbl_c = sc.woe_tables[col]
        ax.bar(range(len(tbl_c)), tbl_c["woe"], color=["#2ca02c" if v >= 0 else "#d62728" for v in tbl_c["woe"]], edgecolor="black", alpha=0.85)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(tbl_c)))
        ax.set_xticklabels(tbl_c["bin"], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("WoE = ln(%Good / %Bad)")
        ax.set_title(f"{col} (IV = {tbl_c['iv_total'].iloc[0]:.4f})", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.suptitle("Kiểm chứng tính đơn điệu Weight of Evidence (WoE) trên tập Train", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_tv3_02_woe_monotonicity.png")
    plt.close()

    # =========================================================================
    # 7. YÊU CẦU R3: CHÍNH SÁCH CAN THIỆP THEO CHI PHÍ (CFN=5, CFP=1)
    # =========================================================================
    print("\n" + "-" * 70)
    print("[*] YÊU CẦU R3: Chính sách can thiệp theo chi phí (CFN=5, CFP=1)")
    print("-" * 70)
    tau_theory = 1.0 / 6.0

    # Tìm ngưỡng tối ưu thực nghiệm trên tập Validation
    tau_val_woe, curve_val_woe = find_optimal_tau_on_val(y_val, p_woe_val, c_fn=5.0, c_fp=1.0)
    tau_val_fe, curve_val_fe = find_optimal_tau_on_val(y_val, p_fe_val, c_fn=5.0, c_fp=1.0)

    # Báo cáo trên tập Test với cả 2 ngưỡng
    cost_rows = []
    for m_name, p_te_m, tau_opt_v in [
        ("WoE Scorecard Logistic", p_woe_te, tau_val_woe),
        ("FE Logistic (Z-score)", p_fe_te, tau_val_fe),
    ]:
        res_th = evaluate_cost_policy(y_te, p_te_m, c_fn=5.0, c_fp=1.0, tau=tau_theory)
        res_emp = evaluate_cost_policy(y_te, p_te_m, c_fn=5.0, c_fp=1.0, tau=tau_opt_v)
        for tag, r in [(f"Lý thuyết tau* = 1/6 ({tau_theory:.4f})", res_th), (f"Tối ưu thực nghiệm Val (tau = {tau_opt_v:.4f})", res_emp)]:
            cost_rows.append({
                "Mô hình": m_name,
                "Chiến lược ngưỡng": tag,
                "Ngưỡng tau": round(r["tau"], 4),
                "TP": r["TP"],
                "FP (Can thiệp nhầm)": r["FP"],
                "FN (Vỡ nợ bỏ sót)": r["FN"],
                "Tổng chi phí (Test)": int(r["total_cost"]),
                "Chi phí TB / KH": round(r["avg_cost_per_customer"], 4),
                "Tỉ lệ can thiệp (%)": round(r["intervention_rate"] * 100, 2),
                "Tỉ lệ vỡ nợ bỏ sót (%)": round(r["missed_default_rate"] * 100, 2),
            })
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(TAB_DIR / "r3_cost_policy_test_comparison.csv", index=False, encoding="utf-8-sig")
    print(cost_df.to_string(index=False))

    # Vẽ Hình 3.3: Đường chiến lược (Tỉ lệ can thiệp - Tỉ lệ vỡ nợ bỏ sót) & Đường chi phí theo tau
    _, curve_te_woe = find_optimal_tau_on_val(y_te, p_woe_te, c_fn=5.0, c_fp=1.0)
    _, curve_te_fe = find_optimal_tau_on_val(y_te, p_fe_te, c_fn=5.0, c_fp=1.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    # (a) Đường chiến lược: Tỉ lệ can thiệp vs Tỉ lệ vỡ nợ bỏ sót
    axes[0].plot(curve_te_woe["intervention_rate"] * 100, curve_te_woe["missed_default_rate"] * 100, label="WoE Scorecard Logistic", linewidth=2.2, color="#1f77b4")
    axes[0].plot(curve_te_fe["intervention_rate"] * 100, curve_te_fe["missed_default_rate"] * 100, label="FE Logistic (Z-score)", linewidth=2.0, linestyle="--", color="#d62728")
    r_th_w = evaluate_cost_policy(y_te, p_woe_te, tau=tau_theory)
    r_em_w = evaluate_cost_policy(y_te, p_woe_te, tau=tau_val_woe)
    axes[0].scatter([r_th_w["intervention_rate"] * 100], [r_th_w["missed_default_rate"] * 100], color="black", zorder=5, s=60, label=f"tau* = 1/6 (Can thiệp {r_th_w['intervention_rate']*100:.1f}%)")
    axes[0].scatter([r_em_w["intervention_rate"] * 100], [r_em_w["missed_default_rate"] * 100], color="#2ca02c", marker="D", zorder=5, s=60, label=f"tau_val = {tau_val_woe:.2f} (Can thiệp {r_em_w['intervention_rate']*100:.1f}%)")
    axes[0].set_xlabel("Tỉ lệ khách hàng bị can thiệp (%)")
    axes[0].set_ylabel("Tỉ lệ vỡ nợ bị bỏ sót (%)")
    axes[0].set_title("(a) Đường chiến lược can thiệp (Trade-off)", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    # (b) Tổng chi phí theo ngưỡng tau trên Val và Test
    axes[1].plot(curve_val_woe["tau"], curve_val_woe["avg_cost_per_customer"], label="Val: Chi phí TB / KH (WoE)", color="#ff7f0e", linestyle="--", linewidth=1.8)
    axes[1].plot(curve_te_woe["tau"], curve_te_woe["avg_cost_per_customer"], label="Test: Chi phí TB / KH (WoE)", color="#1f77b4", linewidth=2.2)
    axes[1].axvline(tau_theory, color="black", linestyle=":", linewidth=1.5, label=f"Ngưỡng lý thuyết tau* = 1/6 ({tau_theory:.3f})")
    axes[1].axvline(tau_val_woe, color="#2ca02c", linestyle="-.", linewidth=1.5, label=f"Ngưỡng tối ưu Val = {tau_val_woe:.3f}")
    axes[1].set_xlabel("Ngưỡng xác suất can thiệp (tau)")
    axes[1].set_ylabel("Chi phí trung bình trên 1 khách hàng (đơn vị)")
    axes[1].set_title("(b) Biến thiên chi phí theo ngưỡng quyết định", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_tv3_03_cost_strategy_curve.png")
    plt.close()

    # =========================================================================
    # 8. YÊU CẦU R4 (PHẦN A): GIẢI THÍCH TOP 5 RỦI RO & ĐỐI CHIẾU VỚI MLP
    # =========================================================================
    print("\n" + "-" * 70)
    print("[*] YÊU CẦU R4.a: 5 khách hàng rủi ro cao nhất (Scorecard vs MLP grad*input)")
    print("-" * 70)
    top5_summary, top5_reasons = explain_top_risk_customers(sc, df_te_fe, top_n=5)
    top5_summary.to_csv(TAB_DIR / "r4a_top5_high_risk_summary.csv", index=False, encoding="utf-8-sig")
    top5_reasons.to_csv(TAB_DIR / "r4a_top5_reasons_detail.csv", index=False, encoding="utf-8-sig")

    # Huấn luyện MLP trên tập Train (đặc trưng gốc + mới đã chuẩn hóa) để đối chiếu R4.a
    layers_mlp = [X_tr_fe_sc.shape[1], 32, 16, 1]
    mlp_params, _ = train_mlp(
        X_tr_fe_sc, y_tr, layers_mlp, act=relu, d_act=d_relu, method="he", eta=0.05, epochs=30, batch_size=128, lam=0.001, seed=seed
    )
    p_mlp_te = predict_mlp_proba(X_te_fe_sc, mlp_params, act=relu)
    r4a_compare_df = compare_top_risk_scorecard_vs_mlp(
        top5_summary, X_te_fe_sc, df_tr_enc.columns.tolist(), mlp_params, p_mlp_te, act=relu, d_act=d_relu
    )
    r4a_compare_df.to_csv(TAB_DIR / "r4a_scorecard_vs_mlp_top5.csv", index=False, encoding="utf-8-sig")
    print(r4a_compare_df[["Hạng", "Mẫu Test", "Nhãn", "PD Scorecard", "PD MLP", "Top 3 đặc trưng từ MLP (grad × input)"]].to_string(index=False))

    # =========================================================================
    # 9. HỖ TRỢ KHỐI B7 (PHỤ LỤC A): XUẤT BỘ 6 MẪU TÍNH TAY FISHER LỚN NHẤT
    # =========================================================================
    print("\n" + "-" * 70)
    print("[*] HỖ TRỢ KHỐI B7: Bộ 6 mẫu tính tay (2 đặc trưng Fisher lớn nhất)")
    print("-" * 70)
    top2_fisher_cols, b7_samples_df = extract_b7_hand_calc_samples(df_tr, orig_cols, seed=seed)
    b7_samples_df.to_csv(TAB_DIR / "b7_hand_calc_6_samples.csv", index=False, encoding="utf-8-sig")
    print(f"    - 2 đặc trưng có tiêu chí Fisher lớn nhất: {top2_fisher_cols}")
    print(b7_samples_df.to_string(index=False))

    # Lưu metadata tóm tắt
    summary_meta = {
        "group_g": group_g,
        "seed": seed,
        "n_train": len(df_tr_fe),
        "n_val": len(df_val_fe),
        "n_test": len(df_te_fe),
        "n_new_features": len(new_cols),
        "new_features": new_cols,
        "scorecard_factor": round(float(FACTOR), 4),
        "scorecard_offset": round(float(OFFSET), 4),
        "scorecard_base_score": round(float(sc.base_score), 4),
        "max_component_vs_model_diff": max_score_diff,
        "woe_val_auc": round(float(roc_auc_score(y_val, p_woe_val)), 4),
        "woe_test_auc": round(float(roc_auc_score(y_te, p_woe_te)), 4),
        "woe_test_brier": round(float(brier_score_loss(y_te, p_woe_te)), 4),
        "woe_test_logloss": round(float(log_loss(y_te, p_woe_te)), 4),
        "tau_theory": round(float(tau_theory), 4),
        "tau_val_woe": round(float(tau_val_woe), 4),
        "tau_val_fe": round(float(tau_val_fe), 4),
    }
    with open(OUT_DIR / "tv3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_meta, f, ensure_ascii=False, indent=2)

    print("\n[+] ĐÃ HOÀN TẤT TOÀN BỘ THỰC NGHIỆM THÀNH VIÊN 3! Kết quả lưu tại outputs_tv3/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy thực nghiệm Thành viên 3 - Đề 2")
    parser.add_argument("--group", type=int, default=1, help="Mã nhóm G (mặc định G=1 -> SEED=2027)")
    args = parser.parse_args()
    run_all_tv3(group_g=args.group)
