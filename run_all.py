"""
run_all.py - Kịch bản điều phối chạy toàn bộ dự án Đề 2 (B1 -> B6 -> B3 -> B4 -> B5 -> B7 -> B8/B9).
Nhóm mặc định: G = 10 -> SEED = 2026 + 10 = 2036.

Cách chạy tái lập 100% bằng một lệnh duy nhất:
    python run_all.py --group 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from data_prep import DEFAULT_GROUP_G, run_b1_eda
from download_data import verify_or_download_data
from evaluate import run_all_tv4
from features import run_b6_pipeline
from hand_calc import run_b7_hand_calc
from mlp import run_b5_experiments
from optim_linear import run_b3_experiments
from perceptron import run_b4_experiments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Điều phối chạy toàn bộ pipeline Đề 2 (B1–B9) bằng một lệnh duy nhất."
    )
    parser.add_argument(
        "--group",
        type=int,
        default=DEFAULT_GROUP_G,
        help="Mã nhóm G (mặc định G=10 -> SEED=2036).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Hạt giống SEED trực tiếp (nếu truyền sẽ ưu tiên; mặc định 2026 + G).",
    )
    parser.add_argument(
        "--data",
        default="default of credit card clients.xls",
        help="Đường dẫn tệp dữ liệu UCI ID 350.",
    )
    parser.add_argument(
        "--outdir",
        default=".",
        help="Thư mục gốc lưu tables/ và figures/ (mặc định: .).",
    )
    parser.add_argument(
        "--boot",
        type=int,
        default=1000,
        help="Số lần bootstrap CI 95% trên tập Test (mặc định: 1000).",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    group_g = int(args.group)
    seed = int(args.seed) if args.seed is not None else (2026 + group_g)
    outdir = args.outdir
    tab_dir = os.path.join(outdir, "tables")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(tab_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    print("=" * 76)
    print(f"CHẠY TOÀN BỘ PIPELINE ĐỀ 2 — NHÓM G = {group_g}, SEED = {seed}")
    print("=" * 76)

    # 1. Tải & kiểm chứng dữ liệu UCI ID 350
    print("\n[1/8] Tải & kiểm chứng SHA-256 dữ liệu (download_data.py)...")
    data_meta = verify_or_download_data(
        dest_dir=".",
        force_download=False,
        metadata_path=os.path.join(tab_dir, "data_metadata.json"),
    )
    data_path = args.data if os.path.exists(args.data) else data_meta["filepath"]

    # 2. Khối B1: Làm sạch, kiểm chứng mã ẩn, chia 60/20/20, EDA
    print("\n[2/8] Khối B1 — Tiền xử lý chống rò rỉ & 5 biểu đồ EDA (data_prep.py)...")
    bundle = run_b1_eda(data_path=data_path, outdir=outdir, group_g=group_g, seed=seed)
    print(f" - Train: {bundle['X_tr'].shape}, Val: {bundle['X_val'].shape}, Test: {bundle['X_te'].shape}")

    # 3. Khối B6: Đặc trưng mới, PCA (3 khối), LDA, chọn đặc trưng 3 họ, B6.5 (3 seeds)
    print("\n[3/8] Khối B6 — Đặc trưng nghiệp vụ, PCA/LDA NumPy & B6.5 (features.py)...")
    b6_res = run_b6_pipeline(bundle, outdir=outdir)
    print(
        f" - PCA 12 err={b6_res['pca_verification']['max_eigval_abs_err']:.2e} | "
        f"BILL_AMT PC1={b6_res['pca_verification']['bill6_pc1_var_pct']:.2f}% | "
        f"LDA Val AUC={b6_res['lda_auc_val']:.4f}"
    )

    # 4. Khối B3: Tối ưu Gradient Descent (Logistic)
    print("\n[4/8] Khối B3 — Batch/SGD/Mini-batch/Momentum, LR/Scaling & Sklearn (optim_linear.py)...")
    b3_res = run_b3_experiments(data_path=data_path, outdir=outdir, group_g=group_g, seed=seed)
    print(
        f" - Grad err={b3_res['grad_rel_err']:.2e} | "
        f"LogLoss diff vs sklearn={b3_res['logloss_diff_vs_sklearn']:.2e} | "
        f"AUC diff={b3_res['auc_diff_vs_sklearn']:.2e}"
    )

    # 5. Khối B4: Perceptron & Pocket + LP + 2D boundaries
    print("\n[5/8] Khối B4 — LP, PLA/Pocket (5 seeds), bất biến lr & vùng 2D (perceptron.py)...")
    b4_res = run_b4_experiments(data_path=data_path, outdir=outdir, group_g=group_g, seed=seed)
    print(f" - LP khả tách tuyến tính (2000 mẫu): {b4_res['lp_separable']}")

    # 6. Khối B5: MLP NumPy, grad check, kiến trúc/khởi tạo, tối ưu/regularization, sklearn
    print("\n[6/8] Khối B5 — Thực nghiệm MLP & kiểm tra gradient (mlp.py)...")
    b5_res = run_b5_experiments(group_g=group_g, outdir=outdir)
    print(
        f" - Đối chứng MLPClassifier: Custom Val AUC={b5_res['b55_sklearn_compare']['custom']['ROC-AUC']:.4f} "
        f"vs Sklearn={b5_res['b55_sklearn_compare']['sklearn']['ROC-AUC']:.4f}"
    )

    # 7. Khối B7: Tính tay đối chiếu 6 mẫu (B7.1–B7.3)
    print("\n[7/8] Khối B7 — Đối chiếu 6 mẫu tính tay Phụ lục A (hand_calc.py)...")
    run_b7_hand_calc(data_path=data_path, outdir=outdir, group_g=group_g, seed=seed)

    # 8. Khối B8 (R1–R4) & Khối B9 (đánh giá Test 1 lần duy nhất)
    print("\n[8/8] Khối B8 & B9 — R1–R4 & Đánh giá Test 1 lần (evaluate.py)...")
    run_all_tv4(
        data_path=data_path,
        outdir=outdir,
        group_g=group_g,
        seed=seed,
        n_boot=int(args.boot),
        verbose=True,
    )

    elapsed_total = time.perf_counter() - t_start
    run_summary = {
        "group_g": group_g,
        "seed": seed,
        "elapsed_sec": round(elapsed_total, 2),
        "data_metadata": data_meta,
        "cleaning_stats": bundle["cleaning_stats"],
        "b3_verification": {
            "grad_rel_err": b3_res["grad_rel_err"],
            "logloss_diff_vs_sklearn": b3_res["logloss_diff_vs_sklearn"],
            "auc_diff_vs_sklearn": b3_res["auc_diff_vs_sklearn"],
            "cond_scaled": round(b3_res["cond_scaled"], 2),
            "cond_raw": b3_res["cond_raw"],
        },
        "b4_lp_separable": b4_res["lp_separable"],
        "b5_sklearn_compare": b5_res["b55_sklearn_compare"],
        "b6_pca_verification": b6_res["pca_verification"],
        "b6_lda_auc_val": round(b6_res["lda_auc_val"], 6),
        "b6_lda_corr_val": round(b6_res["lda_corr_val"], 8),
        "b6_feature_selection": b6_res["feature_selection"],
    }
    summary_path = os.path.join(tab_dir, "run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 76)
    print(f"HOÀN TẤT TOÀN BỘ PIPELINE ĐỀ 2 (G={group_g}, SEED={seed}) TRONG {elapsed_total:.2f} GIÂY!")
    print(f"Tóm tắt: {summary_path}")
    print("=" * 76)


if __name__ == "__main__":
    main()
