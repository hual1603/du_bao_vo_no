"""
run_all.py - Kịch bản điều phối toàn bộ pipeline Đề 2 (TV1 -> TV2 -> TV3 -> TV4).
Chạy tái lập 100% chỉ bằng một lệnh: python run_all.py --seed 2027
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from data_prep import generate_eda_plots, prepare_data_bundle
from download_data import verify_or_download_data
from features import (
    analyze_engineered_features,
    analyze_original_features,
    build_engineered_matrices,
    evaluate_binary_metrics,
    generate_feature_plots,
    run_b65_feature_set_comparison,
    run_lda_analysis,
    run_pca_analysis,
    select_features_three_families,
    verify_payment_alignment,
)
from mlp import d_relu, grad_check_mlp, init_params, predict_mlp_proba, relu, train_mlp
from optim_linear import check_linear_grad, predict_logistic_proba, train_logistic_regression
from perceptron import check_linear_separability_lp, perceptron_train, pocket_train, predict_perceptron


def _run_teammate_script_if_exists(script_name: str, seed: int) -> dict:
    """Chạy hook mô-đun của TV3 (hand_calc.py) hoặc TV4 (evaluate.py) nếu đã có trong repo."""
    if not os.path.exists(script_name):
        return {"status": "pending_teammate_module", "script": script_name}
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, script_name],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    elapsed = time.perf_counter() - t0
    return {
        "status": "executed" if proc.returncode == 0 else "error",
        "script": script_name,
        "returncode": int(proc.returncode),
        "elapsed_sec": round(elapsed, 3),
        "stdout_tail": proc.stdout[-800:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-800:] if proc.stderr else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Điều phối chạy toàn bộ pipeline Đề 2: Dự báo vỡ nợ & Chấm điểm tín dụng."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2027,
        help="Hạt giống tái lập SEED = 2026 + G (mặc định: 2027 với G=1).",
    )
    parser.add_argument(
        "--group-g",
        type=int,
        default=1,
        help="Mã nhóm G (dùng để ghi nhận; nếu --seed khớp 2026+G).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Thư mục lưu toàn bộ bảng CSV, JSON và biểu đồ PNG.",
    )
    parser.add_argument(
        "--skip-tv23",
        action="store_true",
        help="Bỏ qua bước đối chứng mô-đun TV2/TV3 nếu chỉ muốn chạy lại phần TV1.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    seed = int(args.seed)
    group_g = int(args.group_g)
    out_dir = args.output_dir
    fig_dir = os.path.join(out_dir, "figures")
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    print("=" * 72)
    print(f"CHẠY PIPELINE ĐỀ 2 — NHÓM G={group_g}, SEED={seed}")
    print("=" * 72)

    # 1. Tải & kiểm chứng dữ liệu
    print("\n[Bước 1/5] Tải và kiểm chứng toàn vẹn dữ liệu (download_data.py)...")
    data_meta = verify_or_download_data(
        dest_dir=".",
        force_download=False,
        metadata_path=os.path.join(out_dir, "data_metadata.json"),
    )

    # 2. Tiền xử lý chống rò rỉ & EDA
    print("\n[Bước 2/5] Tiền xử lý, kiểm chứng mã ẩn, chia 60/20/20 & vẽ EDA (data_prep.py)...")
    bundle = prepare_data_bundle(data_meta["filepath"], group_g=group_g, seed=seed)
    eda_figs = generate_eda_plots(bundle, fig_dir=fig_dir)
    bundle["data_dictionary"].to_csv(os.path.join(tab_dir, "tab_data_dictionary.csv"), index=False, encoding="utf-8-sig")
    bundle["split_summary"].to_csv(os.path.join(tab_dir, "tab_split_summary.csv"), index=False, encoding="utf-8-sig")
    bundle["hidden_pay_table"].to_csv(os.path.join(tab_dir, "tab_hidden_pay_codes.csv"), index=False, encoding="utf-8-sig")
    print(f" - Tập Train: {bundle['X_tr'].shape}, Val: {bundle['X_val'].shape}, Test: {bundle['X_te'].shape}")
    print(f" - Đã lưu {len(eda_figs)} biểu đồ EDA vào {fig_dir}")

    # 3. Đặc trưng nghiệp vụ, PCA, LDA & Chọn đặc trưng 3 họ
    print("\n[Bước 3/5] Đặc trưng nghiệp vụ, PCA/LDA NumPy & Chọn đặc trưng 3 họ (features.py)...")
    orig_stats_df = analyze_original_features(bundle["df_tr"], bundle["y_tr"])
    pay_align_df = verify_payment_alignment(bundle["df_tr"])
    eng_bundle = build_engineered_matrices(bundle["df_tr"], bundle["df_val"], bundle["df_te"])
    eng_stats_df = analyze_engineered_features(eng_bundle["df_tr_eng"], bundle["y_tr"], orig_stats_df)

    pca_bundle = run_pca_analysis(bundle["df_tr"], bundle["df_val"], bundle["df_te"])
    lda_bundle = run_lda_analysis(
        eng_bundle["X_tr_eng"],
        bundle["y_tr"],
        eng_bundle["X_val_eng"],
        bundle["y_val"],
        eng_bundle["X_te_eng"],
        eng_bundle["eng_feature_names"],
    )
    sel_bundle = select_features_three_families(
        eng_bundle["X_tr_eng"],
        bundle["y_tr"],
        eng_bundle["eng_feature_names"],
        seed=seed,
        top_k=12,
    )

    orig_stats_df.to_csv(os.path.join(tab_dir, "tab_orig_fisher_iv.csv"), index=False, encoding="utf-8-sig")
    pay_align_df.to_csv(os.path.join(tab_dir, "tab_payment_alignment.csv"), index=False, encoding="utf-8-sig")
    eng_stats_df.to_csv(os.path.join(tab_dir, "tab_new_features_fisher_iv.csv"), index=False, encoding="utf-8-sig")
    pca_bundle["variance_table"].to_csv(os.path.join(tab_dir, "tab_pca_variance.csv"), index=False, encoding="utf-8-sig")
    pca_bundle["bill6_variance_table"].to_csv(os.path.join(tab_dir, "tab_pca_bill6_variance.csv"), index=False, encoding="utf-8-sig")
    pca_bundle["loadings_df"].to_csv(os.path.join(tab_dir, "tab_pca_loadings.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([pca_bundle["verification"]]).to_csv(os.path.join(tab_dir, "tab_pca_verification.csv"), index=False, encoding="utf-8-sig")
    lda_bundle["verification_table"].to_csv(os.path.join(tab_dir, "tab_lda_verification.csv"), index=False, encoding="utf-8-sig")
    lda_bundle["weights_df"].to_csv(os.path.join(tab_dir, "tab_lda_weights.csv"), index=False, encoding="utf-8-sig")
    sel_bundle["summary_df"].to_csv(os.path.join(tab_dir, "tab_feature_selection.csv"), index=False, encoding="utf-8-sig")
    sel_bundle["l1_path_df"].to_csv(os.path.join(tab_dir, "tab_l1_path.csv"), index=False, encoding="utf-8-sig")

    print(f" - PCA vs sklearn: max_eigval_abs_err = {pca_bundle['verification']['max_eigval_abs_err']:.2e} (<= 1e-6)")
    print(f" - PCA k90 = {pca_bundle['verification']['k_90']}, k95 = {pca_bundle['verification']['k_95']} (trên 12 biến BILL+PAY)")
    print(f" - LDA Val AUC = {lda_bundle['auc_val']:.4f}, tương quan với sklearn = {lda_bundle['corr_val']:.8f}")
    print(
        f" - Chọn đặc trưng: IV={len(sel_bundle['filter_selected'])}, "
        f"SFS={len(sel_bundle['wrapper_selected'])}, L1={len(sel_bundle['embedded_selected'])}"
    )

    # 4. So sánh B6.5 trên các bộ đặc trưng (chỉ Train & Val)
    print("\n[Bước 4/5] So sánh hiệu năng B6.5 trên các bộ đặc trưng (Train & Val)...")
    b65_df = run_b65_feature_set_comparison(bundle, eng_bundle, pca_bundle, lda_bundle, sel_bundle)
    b65_df.to_csv(os.path.join(tab_dir, "tab_b65_comparison.csv"), index=False, encoding="utf-8-sig")
    feat_figs = generate_feature_plots(
        orig_stats_df,
        eng_stats_df,
        pca_bundle,
        lda_bundle,
        b65_df,
        bundle["y_tr"],
        bundle["y_val"],
        fig_dir=fig_dir,
    )
    print(b65_df[["Bo_Dac_Trung", "Mo_Hinh", "So_Chieu_d", "Train_AUC", "Val_AUC", "AUC_Gap", "Val_KS"]].to_string(index=False))

    # 5. Tích hợp kiểm chứng mô-đun TV2, TV3 & Hook TV4
    tv23_summary = {}
    if not args.skip_tv23:
        print("\n[Bước 5/5] Tích hợp mô-đun TV2 (optim_linear, perceptron), TV3 (mlp) & Hook TV4...")
        X_tr, X_val = bundle["X_tr"], bundle["X_val"]
        y_tr, y_val = bundle["y_tr"], bundle["y_val"]

        # Kiểm chứng gradient Logistic
        w0 = np.zeros(X_tr.shape[1])
        grad_err_log = float(check_linear_grad(X_tr[:64], y_tr[:64], w0, 0.0))
        assert grad_err_log <= 1e-6, f"Sai số gradient Logistic vượt 1e-6: {grad_err_log}"

        opt_results = []
        for opt in ("batch", "sgd", "mini-batch", "momentum"):
            ep = 15 if opt == "sgd" else 40
            w_o, b_o, hist_o = train_logistic_regression(X_tr, y_tr, optimizer=opt, eta=0.05, epochs=ep, seed=seed)
            m_val = evaluate_binary_metrics(y_val, predict_logistic_proba(X_val, w_o, b_o))
            opt_results.append(
                {
                    "optimizer": opt,
                    "epochs": ep,
                    "final_train_loss": round(float(hist_o[-1]), 4),
                    "val_auc": round(m_val["roc_auc"], 4),
                    "val_ks": round(m_val["ks"], 4),
                }
            )

        # Kiểm tra LP & Pocket trên Perceptron
        y_tr_pm = np.where(y_tr == 1, 1, -1)
        y_val_pm = np.where(y_val == 1, 1, -1)
        is_sep, lp_msg = check_linear_separability_lp(X_tr[:1000], y_tr_pm[:1000])
        _, _, n_upd_pla, ep_pla = perceptron_train(X_tr[:2000], y_tr_pm[:2000], eta=1.0, max_epoch=5, shuffle=True, seed=seed)
        w_pkt, b_pkt, min_err_tr = pocket_train(X_tr, y_tr_pm, eta=1.0, n_epoch=8, seed=seed)
        pred_val_pkt = predict_perceptron(X_val, w_pkt, b_pkt)
        pkt_val_acc = float(np.mean(pred_val_pkt == y_val_pm))

        # Kiểm tra gradient & huấn luyện MLP 2 tầng ẩn
        layers_mlp = [X_tr.shape[1], 32, 16, 1]
        grad_err_mlp = float(grad_check_mlp(X_tr[:30], y_tr[:30], init_params(layers_mlp, "he", seed=seed), relu, d_relu))
        assert grad_err_mlp <= 1e-6, f"Sai số gradient MLP vượt 1e-6: {grad_err_mlp}"
        mlp_params, mlp_hist = train_mlp(
            X_tr, y_tr, layers_mlp, act=relu, d_act=d_relu, method="he", eta=0.05, epochs=35, batch_size=64, lam=0.001, seed=seed
        )
        m_val_mlp = evaluate_binary_metrics(y_val, predict_mlp_proba(X_val, mlp_params, act=relu))

        tv23_summary = {
            "logistic_grad_check_rel_err": grad_err_log,
            "logistic_optimizers": opt_results,
            "lp_separable_sub1000": bool(is_sep),
            "lp_message": lp_msg,
            "pla_sub2000_updates_5ep": int(n_upd_pla),
            "pocket_min_train_errors_8ep": int(min_err_tr),
            "pocket_val_accuracy": round(pkt_val_acc, 4),
            "mlp_grad_check_rel_err": grad_err_mlp,
            "mlp_final_train_bce": round(float(mlp_hist[-1]), 4),
            "mlp_val_auc": round(m_val_mlp["roc_auc"], 4),
            "mlp_val_ks": round(m_val_mlp["ks"], 4),
        }
        print(f" - Logistic grad check = {grad_err_log:.2e} | MLP grad check = {grad_err_mlp:.2e}")
        print(f" - LP khả tách (1000 mẫu): {is_sep} | Pocket Val Acc = {pkt_val_acc:.4f} | MLP Val AUC = {m_val_mlp['roc_auc']:.4f}")

    # Hook cho TV3 (hand_calc.py) & TV4 (evaluate.py)
    hand_calc_status = _run_teammate_script_if_exists("hand_calc.py", seed)
    evaluate_status = _run_teammate_script_if_exists("evaluate.py", seed)

    elapsed_total = time.perf_counter() - t_start
    run_summary = {
        "seed": seed,
        "group_g": group_g,
        "elapsed_sec": round(elapsed_total, 2),
        "data_metadata": data_meta,
        "cleaning_stats": bundle["cleaning_stats"],
        "pca_verification": pca_bundle["verification"],
        "lda_auc_val": round(lda_bundle["auc_val"], 6),
        "lda_corr_val_vs_sklearn": round(lda_bundle["corr_val"], 8),
        "feature_selection": {
            "filter_iv": sel_bundle["filter_selected"],
            "wrapper_sfs": sel_bundle["wrapper_selected"],
            "embedded_l1": sel_bundle["embedded_selected"],
        },
        "figures": eda_figs + feat_figs,
        "tv23_integration": tv23_summary,
        "teammate_hooks": {
            "hand_calc.py": hand_calc_status,
            "evaluate.py": evaluate_status,
        },
    }

    summary_path = os.path.join(out_dir, "run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print(f"HOÀN TẤT TOÀN BỘ PIPELINE TRONG {elapsed_total:.2f} GIÂY!")
    print(f"Tóm tắt JSON: {summary_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
