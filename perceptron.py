import numpy as np
from scipy.optimize import linprog


def to_pm1(y):
    """Chuyển nhãn nhị phân {0, 1} sang {-1, +1} theo slide Chương 2."""
    y_arr = np.asarray(y)
    return np.where(y_arr <= 0, -1, 1)


def count_misclassified(X, y_pm1, w, b):
    margins = y_pm1 * (X @ w + b)
    return int(np.sum(margins <= 0))


def perceptron_train(X, y, max_epochs=100, lr=1.0, shuffle=False, seed=2036):
    """
    B4.1 & B4.3: Thuật toán Perceptron chuẩn (PLA) theo slide Chương 2:
    - Khởi tạo w = 0, b = 0
    - Cập nhật khi y_i (w^T x_i + b) <= 0: w <- w + lr * y_i * x_i, b <- b + lr * y_i
    - Lưu lịch sử số lỗi sau mỗi epoch để vẽ đồ thị.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    y_pm1 = to_pm1(y)

    w = np.zeros(n_features, dtype=float)
    b = 0.0
    error_history = []
    n_upd = 0
    converged = False

    for ep in range(max_epochs):
        indices = rng.permutation(n_samples) if shuffle else np.arange(n_samples)
        updates_in_epoch = 0
        for i in indices:
            if y_pm1[i] * (np.dot(w, X[i]) + b) <= 0:
                w = w + lr * y_pm1[i] * X[i]
                b = b + lr * y_pm1[i]
                updates_in_epoch += 1
                n_upd += 1

        err_count = count_misclassified(X, y_pm1, w, b)
        error_history.append(err_count)
        if updates_in_epoch == 0:
            converged = True
            break

    return {
        "w": w,
        "b": b,
        "error_history": np.array(error_history),
        "n_upd": n_upd,
        "converged": converged,
        "epochs_run": len(error_history),
    }


def pocket_train(X, y, max_epochs=100, lr=1.0, shuffle=True, seed=2036):
    """
    B4.1 & B4.3: Thuật toán Pocket theo slide Chương 2:
    - Lưu giữ (w_best, b_best) có số lỗi huấn luyện nhỏ nhất.
    - Theo dõi cả lỗi hiện tại và lỗi tốt nhất trong túi sau mỗi epoch.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    y_pm1 = to_pm1(y)

    w = np.zeros(n_features, dtype=float)
    b = 0.0
    w_best = w.copy()
    b_best = b
    best_err = count_misclassified(X, y_pm1, w, b)

    current_error_history = []
    pocket_error_history = []

    for ep in range(max_epochs):
        indices = rng.permutation(n_samples) if shuffle else np.arange(n_samples)
        for i in indices:
            if y_pm1[i] * (np.dot(w, X[i]) + b) <= 0:
                w = w + lr * y_pm1[i] * X[i]
                b = b + lr * y_pm1[i]
                cur_err = count_misclassified(X, y_pm1, w, b)
                if cur_err < best_err:
                    best_err = cur_err
                    w_best = w.copy()
                    b_best = b

        current_error_history.append(count_misclassified(X, y_pm1, w, b))
        pocket_error_history.append(best_err)
        if best_err == 0:
            break

    return {
        "w": w_best,
        "b": b_best,
        "best_err": best_err,
        "current_error_history": np.array(current_error_history),
        "pocket_error_history": np.array(pocket_error_history),
        "epochs_run": len(pocket_error_history),
    }


def predict_perceptron(X, w, b, return_01=True):
    """Dự đoán nhãn từ siêu phẳng w^T x + b."""
    scores = X @ w + b
    if return_01:
        return (scores > 0).astype(int)
    return np.where(scores > 0, 1, -1)


def check_linear_separability_lp(X, y, max_samples=5000, seed=2036):
    """
    B4.2: Kiểm tra tính khả tách tuyến tính bằng quy hoạch tuyến tính khả thi:
    Tìm (w, b) sao cho y_i (w^T x_i + b) >= 1 với mọi i.
    """
    n_samples, n_features = X.shape
    if n_samples > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_samples, size=max_samples, replace=False)
        X = X[idx]
        y = np.asarray(y)[idx]
        n_samples = max_samples

    y_pm1 = to_pm1(y).reshape(-1, 1)
    A_ub = -np.hstack([y_pm1 * X, y_pm1])
    b_ub = -np.ones(n_samples)
    c = np.zeros(n_features + 1)
    bounds = [(None, None)] * (n_features + 1)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    return {
        "is_linearly_separable": bool(res.success),
        "status": res.status,
        "message": res.message,
    }


def run_b4_experiments(
    data_path="default of credit card clients.xls",
    outdir=".",
    group_g=10,
    seed=None,
):
    """Chạy trọn bộ thực nghiệm Khối B4 (B4.1–B4.4) và xuất bảng/biểu đồ."""
    import os
    import sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.metrics import accuracy_score, roc_auc_score
    from data_prep import prepare_data_bundle
    from optim_linear import predict_proba_linear, train_logistic_regression
    from mlp import d_relu, predict_mlp_proba, relu, train_mlp

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    tab_dir = os.path.join(outdir, "tables")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(tab_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    bundle = prepare_data_bundle(data_path, group_g=group_g, seed=seed)
    used_seed = int(bundle["seed"])
    X_tr, X_val = bundle["X_tr"], bundle["X_val"]
    X_tr_raw, X_val_raw = bundle["X_tr_raw_enc"], bundle["X_val_raw_enc"]
    y_tr, y_val = bundle["y_tr"], bundle["y_val"]
    y_tr_pm1 = to_pm1(y_tr)
    y_val_pm1 = to_pm1(y_val)

    # --- B4.2: Kiểm tra khả tách tuyến tính bằng LP ---
    lp_res = check_linear_separability_lp(X_tr, y_tr, max_samples=2000, seed=used_seed)
    pd.DataFrame([{
        "So_Mau_Kiem_Tra": 2000,
        "Kha_Tach_Tuyen_Tinh": lp_res["is_linearly_separable"],
        "Trang_Thai_HiGHS": lp_res["status"],
        "Thong_Diep": lp_res["message"],
    }]).to_csv(os.path.join(tab_dir, "b4_lp_separability.csv"), index=False, encoding="utf-8-sig")

    # --- B4.3: 5 hạt giống PLA & Pocket (có & không chuẩn hóa) + kiểm chứng bất biến theo lr ---
    seeds5 = [used_seed + i for i in range(5)]
    n_ep = 15
    pla_curves_s, pkt_curves_s, pkt_cur_s = [], [], []
    pla_raw_errs, pkt_raw_errs = [], []
    pla_s_val_acc, pkt_s_val_acc, pkt_s_val_auc = [], [], []
    pla_r_val_acc, pkt_r_val_acc = [], []

    for s in seeds5:
        r_pla_s = perceptron_train(X_tr, y_tr, max_epochs=n_ep, lr=1.0, shuffle=True, seed=s)
        r_pkt_s = pocket_train(X_tr, y_tr, max_epochs=n_ep, lr=1.0, shuffle=True, seed=s)
        pla_curves_s.append(r_pla_s["error_history"])
        pkt_curves_s.append(r_pkt_s["pocket_error_history"])
        pkt_cur_s.append(r_pkt_s["current_error_history"])
        pla_s_val_acc.append(accuracy_score(y_val, predict_perceptron(X_val, r_pla_s["w"], r_pla_s["b"], return_01=True)))
        pkt_s_val_acc.append(accuracy_score(y_val, predict_perceptron(X_val, r_pkt_s["w"], r_pkt_s["b"], return_01=True)))
        pkt_s_val_auc.append(roc_auc_score(y_val, X_val @ r_pkt_s["w"] + r_pkt_s["b"]))

        r_pla_r = perceptron_train(X_tr_raw, y_tr, max_epochs=n_ep, lr=1.0, shuffle=True, seed=s)
        r_pkt_r = pocket_train(X_tr_raw, y_tr, max_epochs=n_ep, lr=1.0, shuffle=True, seed=s)
        pla_raw_errs.append(r_pla_r["error_history"][-1])
        pkt_raw_errs.append(r_pkt_r["pocket_error_history"][-1])
        pla_r_val_acc.append(accuracy_score(y_val, predict_perceptron(X_val_raw, r_pla_r["w"], r_pla_r["b"], return_01=True)))
        pkt_r_val_acc.append(accuracy_score(y_val, predict_perceptron(X_val_raw, r_pkt_r["w"], r_pkt_r["b"], return_01=True)))

    pla_mat = np.vstack(pla_curves_s)
    pkt_mat = np.vstack(pkt_curves_s)

    summary_5 = pd.DataFrame([
        {
            "Thuat_Toan": "PLA (z-score)",
            "So_Loi_Train_TB": round(float(np.mean(pla_mat[:, -1])), 2),
            "So_Loi_Train_Std": round(float(np.std(pla_mat[:, -1])), 2),
            "Val_Acc_TB": round(float(np.mean(pla_s_val_acc)), 4),
            "Val_Acc_Std": round(float(np.std(pla_s_val_acc)), 4),
        },
        {
            "Thuat_Toan": "Pocket (z-score)",
            "So_Loi_Train_TB": round(float(np.mean(pkt_mat[:, -1])), 2),
            "So_Loi_Train_Std": round(float(np.std(pkt_mat[:, -1])), 2),
            "Val_Acc_TB": round(float(np.mean(pkt_s_val_acc)), 4),
            "Val_Acc_Std": round(float(np.std(pkt_s_val_acc)), 4),
        },
        {
            "Thuat_Toan": "PLA (chưa chuẩn hóa)",
            "So_Loi_Train_TB": round(float(np.mean(pla_raw_errs)), 2),
            "So_Loi_Train_Std": round(float(np.std(pla_raw_errs)), 2),
            "Val_Acc_TB": round(float(np.mean(pla_r_val_acc)), 4),
            "Val_Acc_Std": round(float(np.std(pla_r_val_acc)), 4),
        },
        {
            "Thuat_Toan": "Pocket (chưa chuẩn hóa)",
            "So_Loi_Train_TB": round(float(np.mean(pkt_raw_errs)), 2),
            "So_Loi_Train_Std": round(float(np.std(pkt_raw_errs)), 2),
            "Val_Acc_TB": round(float(np.mean(pkt_r_val_acc)), 4),
            "Val_Acc_Std": round(float(np.std(pkt_r_val_acc)), 4),
        },
    ])
    summary_5.to_csv(os.path.join(tab_dir, "b4_pla_pocket_5seeds.csv"), index=False, encoding="utf-8-sig")

    # Kiểm chứng tính bất biến của PLA theo lr khi w0 = 0
    inv_rows = []
    ref_hist = None
    for lr_v in (0.1, 1.0, 10.0):
        r_inv = perceptron_train(X_tr[:3000], y_tr[:3000], max_epochs=5, lr=lr_v, shuffle=False, seed=used_seed)
        if ref_hist is None:
            ref_hist = r_inv["error_history"]
        identical = bool(np.array_equal(r_inv["error_history"], ref_hist))
        inv_rows.append({
            "lr": lr_v,
            "So_Lan_Cap_Nhat": int(r_inv["n_upd"]),
            "Loi_Epoch_5": int(r_inv["error_history"][-1]),
            "Giong_Het_lr_0_1": identical,
            "Norm_w": round(float(np.linalg.norm(r_inv["w"])), 4),
        })
    pd.DataFrame(inv_rows).to_csv(os.path.join(tab_dir, "b4_lr_invariance.csv"), index=False, encoding="utf-8-sig")

    # Vẽ hình đường cong số lỗi theo epoch (5 seeds)
    ep_x = np.arange(1, n_ep + 1)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.plot(ep_x, pla_mat.mean(axis=0), color="#E76F51", marker="o", linewidth=1.9, label="PLA (mean ± std, 5 seeds)")
    ax.fill_between(ep_x, pla_mat.mean(axis=0) - pla_mat.std(axis=0), pla_mat.mean(axis=0) + pla_mat.std(axis=0), color="#E76F51", alpha=0.2)
    ax.plot(ep_x, pkt_mat.mean(axis=0), color="#1D3557", marker="s", linewidth=2.0, label="Pocket tốt nhất (mean ± std, 5 seeds)")
    ax.fill_between(ep_x, pkt_mat.mean(axis=0) - pkt_mat.std(axis=0), pkt_mat.mean(axis=0) + pkt_mat.std(axis=0), color="#1D3557", alpha=0.18)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Số mẫu phân lớp sai trên tập Train (n=18.000)")
    ax.set_title(f"B4.3: Số lỗi theo epoch của PLA và Pocket qua 5 hạt giống (G={group_g}, SEED={used_seed})", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.8)
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig_err = os.path.join(fig_dir, "b4_pla_pocket_errors.png")
    fig.savefig(fig_err, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- B4.4: So sánh trên Val & Vùng quyết định 2D (PC1, PC2) ---
    r_pla_1 = perceptron_train(X_tr, y_tr, max_epochs=n_ep, lr=1.0, shuffle=True, seed=used_seed)
    r_pkt_1 = pocket_train(X_tr, y_tr, max_epochs=n_ep, lr=1.0, shuffle=True, seed=used_seed)
    r_log_1 = train_logistic_regression(X_tr, y_tr, method="momentum", lr=0.1, alpha=0.01, epochs=300, seed=used_seed)
    mlp_p, _ = train_mlp(X_tr, y_tr, [X_tr.shape[1], 32, 16, 1], act=relu, d_act=d_relu, method="he", eta=0.05, epochs=30, batch_size=64, lam=0.001, seed=used_seed)

    comp_df = pd.DataFrame([
        {"Mo_Hinh": "PLA", "Val_Acc": round(float(accuracy_score(y_val, predict_perceptron(X_val, r_pla_1["w"], r_pla_1["b"]))), 4), "Val_AUC": round(float(roc_auc_score(y_val, X_val @ r_pla_1["w"] + r_pla_1["b"])), 4)},
        {"Mo_Hinh": "Pocket", "Val_Acc": round(float(accuracy_score(y_val, predict_perceptron(X_val, r_pkt_1["w"], r_pkt_1["b"]))), 4), "Val_AUC": round(float(roc_auc_score(y_val, X_val @ r_pkt_1["w"] + r_pkt_1["b"])), 4)},
        {"Mo_Hinh": "Logistic Regression", "Val_Acc": round(float(accuracy_score(y_val, (predict_proba_linear(X_val, r_log_1["w"], r_log_1["b"]) >= 0.5).astype(int))), 4), "Val_AUC": round(float(roc_auc_score(y_val, predict_proba_linear(X_val, r_log_1["w"], r_log_1["b"]))), 4)},
        {"Mo_Hinh": "MLP [32, 16]", "Val_Acc": round(float(accuracy_score(y_val, (predict_mlp_proba(X_val, mlp_p, act=relu) >= 0.5).astype(int))), 4), "Val_AUC": round(float(roc_auc_score(y_val, predict_mlp_proba(X_val, mlp_p, act=relu))), 4)},
    ])
    comp_df.to_csv(os.path.join(tab_dir, "b4_model_comparison.csv"), index=False, encoding="utf-8-sig")

    # Vẽ vùng quyết định 2D trên 2 thành phần chính (PC1, PC2) fit trên Train
    pca2 = PCA(n_components=2).fit(X_tr)
    Z_tr2 = pca2.transform(X_tr)
    Z_val2 = pca2.transform(X_val)

    pkt2 = pocket_train(Z_tr2[:5000], y_tr[:5000], max_epochs=10, lr=1.0, shuffle=True, seed=used_seed)
    log2 = train_logistic_regression(Z_tr2, y_tr, method="momentum", lr=0.1, alpha=0.01, epochs=200, seed=used_seed)
    mlp2, _ = train_mlp(Z_tr2, y_tr, [2, 16, 8, 1], act=relu, d_act=d_relu, method="he", eta=0.05, epochs=25, batch_size=64, lam=0.001, seed=used_seed)

    x_min, x_max = np.percentile(Z_val2[:, 0], [1, 99])
    y_min, y_max = np.percentile(Z_val2[:, 1], [1, 99])
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
    grid = np.c_[xx.ravel(), yy.ravel()]

    z_pkt = (grid @ pkt2["w"] + pkt2["b"]).reshape(xx.shape)
    z_log = predict_proba_linear(grid, log2["w"], log2["b"]).reshape(xx.shape)
    z_mlp = predict_mlp_proba(grid, mlp2, act=relu).reshape(xx.shape)

    # Lấy mẫu con Validation để biểu đồ điểm rõ ràng
    rng_p = np.random.default_rng(used_seed)
    sub_p = rng_p.choice(len(y_val), size=min(1200, len(y_val)), replace=False)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))
    specs = [
        (axes[0], z_pkt, 0.0, "(a) Pocket Perceptron (biên tuyến tính)"),
        (axes[1], z_log, 0.5, "(b) Logistic Regression (PD = 0.5)"),
        (axes[2], z_mlp, 0.5, "(c) MLP [16, 8] (biên phi tuyến)"),
    ]
    for ax, zz, level, title in specs:
        ax.contourf(xx, yy, (zz >= level).astype(float), levels=[-0.5, 0.5, 1.5], colors=["#D6EAF8", "#FADBD8"], alpha=0.65)
        ax.contour(xx, yy, zz, levels=[level], colors=["#1B2631"], linewidths=1.5)
        m0 = y_val[sub_p] == 0
        m1 = y_val[sub_p] == 1
        ax.scatter(Z_val2[sub_p[m0], 0], Z_val2[sub_p[m0], 1], s=8, c="#2E86AB", alpha=0.45, label="Không vỡ nợ")
        ax.scatter(Z_val2[sub_p[m1], 0], Z_val2[sub_p[m1], 1], s=10, c="#D64045", alpha=0.65, label="Vỡ nợ")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig_bound = os.path.join(fig_dir, "b4_decision_boundaries_2d.png")
    fig.savefig(fig_bound, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "lp_separable": bool(lp_res["is_linearly_separable"]),
        "summary_5seeds": summary_5,
        "comparison": comp_df,
        "figures": [fig_err, fig_bound],
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Khối B4 — Thực nghiệm Perceptron & Pocket")
    parser.add_argument("--data", default="default of credit card clients.xls")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    out = run_b4_experiments(data_path=args.data, outdir=args.outdir, group_g=args.group, seed=args.seed)
    print(f"Hoàn tất B4: LP khả tách = {out['lp_separable']}")
    print(out["comparison"].to_string(index=False))