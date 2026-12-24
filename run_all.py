

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import warnings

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
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="In chi tiết toàn bộ bảng và log của từng mô-đun con.",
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


    # 1. Tải & kiểm chứng dữ liệu UCI ID 350
    data_meta = verify_or_download_data(
        dest_dir=".",
        force_download=False,
        metadata_path=os.path.join(tab_dir, "data_metadata.json"),
    )
    data_path = args.data if os.path.exists(args.data) else data_meta["filepath"]

    # 2. Khối B1: Làm sạch, kiểm chứng mã ẩn, chia 60/20/20, EDA
    bundle = run_b1_eda(data_path=data_path, outdir=outdir, group_g=group_g, seed=seed)

    # 3. Khối B6: Đặc trưng mới, PCA (3 khối), LDA, chọn đặc trưng 3 họ, B6.5 (3 seeds)
    b6_res = run_b6_pipeline(bundle, outdir=outdir)
    print(
        f" - PCA 12 err={b6_res['pca_verification']['max_eigval_abs_err']:.2e} | "
        f"BILL_AMT PC1={b6_res['pca_verification']['bill6_pc1_var_pct']:.2f}% | "
        f"LDA Val AUC={b6_res['lda_auc_val']:.4f}"
    )

    # 4. Khối B3: Tối ưu Gradient Descent (Logistic)
    b3_res = run_b3_experiments(data_path=data_path, outdir=outdir, group_g=group_g, seed=seed)
    print(
        f" - Grad err={b3_res['grad_rel_err']:.2e} | "
        f"LogLoss diff vs sklearn={b3_res['logloss_diff_vs_sklearn']:.2e} | "
        f"AUC diff={b3_res['auc_diff_vs_sklearn']:.2e}"
    )

    # 5. Khối B4: Perceptron & Pocket + LP + 2D boundaries
    b4_res = run_b4_experiments(data_path=data_path, outdir=outdir, group_g=group_g, seed=seed)
    print(f" - LP khả tách tuyến tính (2000 mẫu): {b4_res['lp_separable']}")

    # 6. Khối B5: MLP NumPy, grad check, kiến trúc/khởi tạo, tối ưu/regularization, sklearn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if args.verbose:
            b5_res = run_b5_experiments(group_g=group_g, outdir=outdir)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                b5_res = run_b5_experiments(group_g=group_g, outdir=outdir)
    print(
        f" - Đối chứng MLPClassifier: Custom Val AUC={b5_res['b55_sklearn_compare']['custom']['ROC-AUC']:.4f} "
        f"vs Sklearn={b5_res['b55_sklearn_compare']['sklearn']['ROC-AUC']:.4f}"
    )

    # 7. Khối B7: Tính tay đối chiếu 6 mẫu (B7.1–B7.3)
    b7_res = run_b7_hand_calc(
        data_path=data_path,
        outdir=outdir,
        group_g=group_g,
        seed=seed,
        save_txt=False,
        verbose=args.verbose,
    )
    print(
        f" - 6 mẫu SEED={seed}: top2={b7_res['bundle']['top2_names']} | "
        f"B7.2 FD err={b7_res['b72']['err_W1_11']:.2e}"
    )

    # 8. Khối B8 (R1–R4) & Khối B9 (đánh giá Test 1 lần duy nhất)
    if args.verbose:
        tv4_res = run_all_tv4(
            data_path=data_path,
            outdir=outdir,
            group_g=group_g,
            seed=seed,
            n_boot=int(args.boot),
            verbose=True,
            save_txt=False,
        )
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            tv4_res = run_all_tv4(
                data_path=data_path,
                outdir=outdir,
                group_g=group_g,
                seed=seed,
                n_boot=int(args.boot),
                verbose=False,
                save_txt=False,
            )
    r2_df = tv4_res["r2"]["summary"]
    mlp_r2 = float(r2_df.loc[r2_df["model"] == "MLP", "R2"].iloc[0])
    test_df = tv4_res["final"]["summary"]
    mlp_test_auc = float(test_df.loc[test_df["model"] == "MLP", "auc"].iloc[0])
    print(f" - Hoàn tất R1–R4 & Test: MLP R2(SSM)={mlp_r2:.4f} | MLP Test AUC={mlp_test_auc:.4f}")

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

    print(f"Tóm tắt: {summary_path}")



if __name__ == "__main__":
    main()
