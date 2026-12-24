import numpy as np
from sklearn.linear_model import LogisticRegression


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(X, y, w, b, alpha=0.0):
    """Mất mát Binary Cross-Entropy có kèm chính quy hóa L2 (không phạt bias b)."""
    z = X @ w + b
    p = sigmoid(z)
    eps = 1e-12
    p = np.clip(p, eps, 1.0 - eps)
    data_loss = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    reg_loss = 0.5 * alpha * np.sum(w ** 2)
    return float(data_loss + reg_loss)


def compute_gradients(X, y, w, b, alpha=0.0):
    """Tính đạo hàm giải tích dw và db theo slide Chương 2."""
    n = X.shape[0]
    p = sigmoid(X @ w + b)
    err = p - y
    dw = (X.T @ err) / n + alpha * w
    db = float(np.mean(err))
    return dw, db


def check_linear_grad(X, y, w, b, alpha=0.0, eps=1e-6):
    """B3.1: Kiểm tra đạo hàm bằng sai phân hữu hạn hai phía cho cả w và b."""
    dw_ana, db_ana = compute_gradients(X, y, w, b, alpha=alpha)

    dw_num = np.zeros_like(w, dtype=float)
    for j in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()
        w_plus[j] += eps
        w_minus[j] -= eps
        loss_plus = bce_loss(X, y, w_plus, b, alpha=alpha)
        loss_minus = bce_loss(X, y, w_minus, b, alpha=alpha)
        dw_num[j] = (loss_plus - loss_minus) / (2.0 * eps)

    db_num = (
        bce_loss(X, y, w, b + eps, alpha=alpha)
        - bce_loss(X, y, w, b - eps, alpha=alpha)
    ) / (2.0 * eps)

    diff_w = np.linalg.norm(dw_ana - dw_num) / max(
        1e-12, np.linalg.norm(dw_ana) + np.linalg.norm(dw_num)
    )
    diff_b = abs(db_ana - db_num) / max(1e-12, abs(db_ana) + abs(db_num))
    return float(max(diff_w, diff_b))


def train_logistic_regression(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    method="batch",
    lr=0.01,
    alpha=0.0,
    epochs=100,
    batch_size=64,
    beta=0.9,
    w_init=None,
    b_init=0.0,
    record_every_update=False,
    seed=2036,
):
    """
    B3.1 - B3.4: Huấn luyện Hồi quy Logistic với 4 biến thể tối ưu:
    - 'batch': Batch Gradient Descent
    - 'sgd': Stochastic Gradient Descent
    - 'mini-batch': Mini-batch Gradient Descent
    - 'momentum': Momentum Gradient Descent (v_t = beta * v_{t-1} + lr * grad)
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = X_train.shape

    w = np.zeros(n_features, dtype=float) if w_init is None else w_init.astype(float).copy()
    b = float(b_init)

    vw = np.zeros_like(w)
    vb = 0.0

    loss_history = []
    val_loss_history = []
    update_steps = []
    update_loss_history = []
    step_count = 0

    for ep in range(epochs):
        if method == "batch":
            dw, db = compute_gradients(X_train, y_train, w, b, alpha=alpha)
            w -= lr * dw
            b -= lr * db
            step_count += 1
            if record_every_update:
                update_steps.append(step_count)
                update_loss_history.append(bce_loss(X_train, y_train, w, b, alpha=alpha))

        elif method == "momentum":
            dw, db = compute_gradients(X_train, y_train, w, b, alpha=alpha)
            vw = beta * vw + lr * dw
            vb = beta * vb + lr * db
            w -= vw
            b -= vb
            step_count += 1
            if record_every_update:
                update_steps.append(step_count)
                update_loss_history.append(bce_loss(X_train, y_train, w, b, alpha=alpha))

        elif method == "sgd":
            idx = rng.permutation(n_samples)
            for i in idx:
                xi = X_train[i : i + 1]
                yi = y_train[i : i + 1]
                dw, db = compute_gradients(xi, yi, w, b, alpha=alpha)
                w -= lr * dw
                b -= lr * db
                step_count += 1
                if record_every_update:
                    update_steps.append(step_count)
                    update_loss_history.append(bce_loss(X_train, y_train, w, b, alpha=alpha))

        elif method == "mini-batch":
            idx = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch_idx = idx[start : start + batch_size]
                xb = X_train[batch_idx]
                yb = y_train[batch_idx]
                dw, db = compute_gradients(xb, yb, w, b, alpha=alpha)
                w -= lr * dw
                b -= lr * db
                step_count += 1
                if record_every_update:
                    update_steps.append(step_count)
                    update_loss_history.append(bce_loss(X_train, y_train, w, b, alpha=alpha))
        else:
            raise ValueError(f"Unsupported method: {method}")

        loss_history.append(bce_loss(X_train, y_train, w, b, alpha=alpha))
        if X_val is not None and y_val is not None:
            val_loss_history.append(bce_loss(X_val, y_val, w, b, alpha=alpha))

    return {
        "w": w,
        "b": b,
        "loss_history": np.array(loss_history),
        "val_loss_history": np.array(val_loss_history),
        "update_steps": np.array(update_steps),
        "update_loss_history": np.array(update_loss_history),
        "total_updates": step_count,
    }


def predict_proba_linear(X, w, b):
    return sigmoid(X @ w + b)


def compare_with_sklearn(X_train, y_train, X_val, y_val, alpha=0.01, max_iter=2000):
    """
    B3.4b: Đối chứng kết quả tự cài đặt (L2) với scikit-learn LogisticRegression.
    Quy đổi hệ số: sklearn tối ưu C * sum(loss_i) + 0.5 * ||w||^2 => C = 1 / (N * alpha).
    """
    n_samples = X_train.shape[0]
    C = 1.0 / (n_samples * alpha) if alpha > 0 else 1e12

    res_custom = train_logistic_regression(
        X_train, y_train, X_val, y_val,
        method="momentum", lr=0.1, alpha=alpha, epochs=max_iter
    )
    p_val_custom = predict_proba_linear(X_val, res_custom["w"], res_custom["b"])
    loss_val_custom = bce_loss(X_val, y_val, res_custom["w"], res_custom["b"], alpha=0.0)

    clf = LogisticRegression(C=C, fit_intercept=True, solver="lbfgs", max_iter=max_iter)
    clf.fit(X_train, y_train)
    p_val_sk = clf.predict_proba(X_val)[:, 1]
    loss_val_sk = bce_loss(X_val, y_val, clf.coef_.ravel(), float(clf.intercept_[0]), alpha=0.0)

    return {
        "custom_val_logloss": loss_val_custom,
        "sklearn_val_logloss": loss_val_sk,
        "logloss_diff": abs(loss_val_custom - loss_val_sk),
        "max_prob_diff": float(np.max(np.abs(p_val_custom - p_val_sk))),
        "w_custom": res_custom["w"],
        "b_custom": res_custom["b"],
        "w_sklearn": clf.coef_.ravel(),
        "b_sklearn": float(clf.intercept_[0]),
    }


def run_b3_experiments(
    data_path="default of credit card clients.xls",
    outdir=".",
    group_g=10,
    seed=None,
):
    """Chạy trọn bộ thực nghiệm Khối B3 (B3.1–B3.4) và xuất bảng/biểu đồ."""
    import os
    import sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from data_prep import prepare_data_bundle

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
    d = X_tr.shape[1]
    alpha = 0.01

    # --- B3.4: Kiểm tra gradient & đối chiếu scikit-learn ---
    rng = np.random.default_rng(used_seed)
    w_gc = rng.normal(0.0, 0.05, size=d)
    grad_rel_err = check_linear_grad(X_tr[:64], y_tr[:64], w_gc, 0.1, alpha=alpha, eps=1e-6)
    sk_cmp = compare_with_sklearn(X_tr, y_tr, X_val, y_val, alpha=alpha, max_iter=1500)
    auc_custom = float(roc_auc_score(y_val, predict_proba_linear(X_val, sk_cmp["w_custom"], sk_cmp["b_custom"])))
    auc_sk = float(roc_auc_score(y_val, predict_proba_linear(X_val, sk_cmp["w_sklearn"], sk_cmp["b_sklearn"])))
    auc_diff = abs(auc_custom - auc_sk)

    assert grad_rel_err <= 1e-6, f"Sai số gradient Logistic vượt 1e-6: {grad_rel_err}"
    assert sk_cmp["logloss_diff"] <= 0.005, f"Lệch log-loss vs sklearn > 0.005: {sk_cmp['logloss_diff']}"
    assert auc_diff <= 0.005, f"Lệch AUC vs sklearn > 0.005: {auc_diff}"

    ver_df = pd.DataFrame([
        {"Kiem_Chung": "Grad_check_rel_err (alpha=0.01, eps=1e-6)", "Gia_Tri": grad_rel_err, "Nguong": 1e-6, "Dat": grad_rel_err <= 1e-6},
        {"Kiem_Chung": "Val_LogLoss_NumPy", "Gia_Tri": sk_cmp["custom_val_logloss"], "Nguong": np.nan, "Dat": True},
        {"Kiem_Chung": "Val_LogLoss_Sklearn", "Gia_Tri": sk_cmp["sklearn_val_logloss"], "Nguong": np.nan, "Dat": True},
        {"Kiem_Chung": "Chenh_Lech_LogLoss_vs_Sklearn", "Gia_Tri": sk_cmp["logloss_diff"], "Nguong": 0.005, "Dat": sk_cmp["logloss_diff"] <= 0.005},
        {"Kiem_Chung": "Val_AUC_NumPy", "Gia_Tri": auc_custom, "Nguong": np.nan, "Dat": True},
        {"Kiem_Chung": "Val_AUC_Sklearn", "Gia_Tri": auc_sk, "Nguong": np.nan, "Dat": True},
        {"Kiem_Chung": "Chenh_Lech_AUC_vs_Sklearn", "Gia_Tri": auc_diff, "Nguong": 0.005, "Dat": auc_diff <= 0.005},
    ])
    ver_df.to_csv(os.path.join(tab_dir, "b3_verification.csv"), index=False, encoding="utf-8-sig")

    # --- B3.1 & B3.2: So sánh 4 bộ tối ưu cùng khởi tạo w=0, b=0, cùng lr=0.05 theo số lần cập nhật ---
    lr_cmp = 0.05
    w0 = np.zeros(d, dtype=float)
    target_loss = 0.49
    opt_specs = [
        ("batch", 200, "Batch GD"),
        ("momentum", 200, "Momentum (β=0.9)"),
        ("mini-batch", 2, "Mini-batch (bs=64)"),
        ("sgd", 1, "SGD (bs=1)"),
    ]
    opt_rows = []
    fig, ax = plt.subplots(figsize=(9.6, 4.7))
    colors = {"batch": "#1D3557", "momentum": "#D64045", "mini-batch": "#2A9D8F", "sgd": "#E9C46A"}
    for m_name, ep, label in opt_specs:
        if m_name == "sgd":
            # Lấy mẫu mỗi 50 bước cập nhật để không quá tốn thời gian khi vẽ đường theo update
            rng_s = np.random.default_rng(used_seed)
            w_s = w0.copy()
            b_s = 0.0
            steps_s, losses_s = [], []
            idx_s = rng_s.permutation(len(y_tr))
            step = 0
            for i in idx_s[:2500]:
                dw, db = compute_gradients(X_tr[i:i+1], y_tr[i:i+1], w_s, b_s, alpha=alpha)
                w_s -= lr_cmp * dw
                b_s -= lr_cmp * db
                step += 1
                if step == 1 or step % 25 == 0:
                    steps_s.append(step)
                    losses_s.append(bce_loss(X_tr, y_tr, w_s, b_s, alpha=alpha))
            steps_arr = np.array(steps_s)
            losses_arr = np.array(losses_s)
            w_f, b_f = w_s, b_s
            total_u = step
        else:
            res = train_logistic_regression(
                X_tr, y_tr, X_val, y_val, method=m_name, lr=lr_cmp, alpha=alpha,
                epochs=ep, batch_size=64, beta=0.9, w_init=w0, b_init=0.0,
                record_every_update=True, seed=used_seed,
            )
            steps_arr = res["update_steps"]
            losses_arr = res["update_loss_history"]
            w_f, b_f = res["w"], res["b"]
            total_u = int(res["total_updates"])

        reach = steps_arr[losses_arr <= target_loss]
        steps_to_target = int(reach[0]) if len(reach) > 0 else -1
        val_auc = float(roc_auc_score(y_val, predict_proba_linear(X_val, w_f, b_f)))
        val_ll = float(bce_loss(X_val, y_val, w_f, b_f, alpha=0.0))
        opt_rows.append({
            "Bo_Toi_Uu": label,
            "lr": lr_cmp,
            "So_Buoc_Cap_Nhat": total_u,
            "Buoc_Dat_Loss_0_49": steps_to_target if steps_to_target > 0 else "Chưa đạt",
            "Train_Loss_Cuoi": round(float(losses_arr[-1]), 5),
            "Val_LogLoss": round(val_ll, 5),
            "Val_AUC": round(val_auc, 4),
        })
        ax.plot(steps_arr, losses_arr, color=colors[m_name], linewidth=1.8, label=label)

    ax.axhline(target_loss, color="#6C757D", linestyle="--", linewidth=1.0, label=f"Mốc tham chiếu J={target_loss:.2f}")
    ax.set_xlim(0, 600)
    ax.set_xlabel("Số lần cập nhật tham số (updates)")
    ax.set_ylabel("Hàm mất mát Train (BCE + L2)")
    ax.set_title(f"B3.2: Hội tụ 4 bộ tối ưu cùng w₀=0, η={lr_cmp} (G={group_g}, SEED={used_seed})", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.8)
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig_opt = os.path.join(fig_dir, "b3_optimizers_convergence.png")
    fig.savefig(fig_opt, dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(opt_rows).to_csv(os.path.join(tab_dir, "b3_optimizers.csv"), index=False, encoding="utf-8-sig")

    # --- B3.3: 4 tốc độ học thang log & ảnh hưởng chuẩn hóa z-score + số điều kiện Hessian ---
    H_scaled = (0.25 / len(y_tr)) * (X_tr.T @ X_tr) + alpha * np.eye(d)
    H_raw = (0.25 / len(y_tr)) * (X_tr_raw.T @ X_tr_raw) + alpha * np.eye(d)
    cond_scaled = float(np.linalg.cond(H_scaled))
    cond_raw = float(np.linalg.cond(H_raw))

    lr_grid = [1e-3, 1e-2, 1e-1, 1.0]
    lr_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for lr_v in lr_grid:
        res_s = train_logistic_regression(
            X_tr, y_tr, X_val, y_val, method="batch", lr=lr_v, alpha=alpha, epochs=120, seed=used_seed
        )
        res_r = train_logistic_regression(
            X_tr_raw, y_tr, X_val_raw, y_val, method="batch", lr=lr_v, alpha=alpha, epochs=120, seed=used_seed
        )
        axes[0].plot(np.arange(1, 121), res_s["loss_history"], linewidth=1.8, label=f"η = {lr_v:g}")
        axes[1].plot(np.arange(1, 121), res_r["loss_history"], linewidth=1.8, label=f"η = {lr_v:g}")
        lr_rows.append({
            "lr": lr_v,
            "Chuan_Hoa": "Đã chuẩn hóa z-score",
            "So_Dieu_Kien_Hessian": round(cond_scaled, 2),
            "Train_Loss_Ep120": round(float(res_s["loss_history"][-1]), 5),
            "Val_AUC_Ep120": round(float(roc_auc_score(y_val, predict_proba_linear(X_val, res_s["w"], res_s["b"]))), 4),
        })
        lr_rows.append({
            "lr": lr_v,
            "Chuan_Hoa": "Chưa chuẩn hóa (raw)",
            "So_Dieu_Kien_Hessian": round(cond_raw, 2),
            "Train_Loss_Ep120": round(float(res_r["loss_history"][-1]), 5),
            "Val_AUC_Ep120": round(float(roc_auc_score(y_val, predict_proba_linear(X_val_raw, res_r["w"], res_r["b"]))), 4),
        })

    axes[0].set_title(f"(a) Có z-score — κ(H) ≈ {cond_scaled:,.1f}", fontsize=10.3, fontweight="bold")
    axes[0].set_xlabel("Epoch (Batch GD)")
    axes[0].set_ylabel("Hàm mất mát Train (BCE + L2)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.35)
    axes[1].set_title(f"(b) Chưa chuẩn hóa — κ(H) ≈ {cond_raw:.2e}", fontsize=10.3, fontweight="bold")
    axes[1].set_xlabel("Epoch (Batch GD)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.35)
    fig.tight_layout()
    fig_lr = os.path.join(fig_dir, "b3_lr_and_scaling.png")
    fig.savefig(fig_lr, dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(lr_rows).to_csv(os.path.join(tab_dir, "b3_lr_scaling.csv"), index=False, encoding="utf-8-sig")

    return {
        "grad_rel_err": grad_rel_err,
        "logloss_diff_vs_sklearn": sk_cmp["logloss_diff"],
        "auc_diff_vs_sklearn": auc_diff,
        "cond_scaled": cond_scaled,
        "cond_raw": cond_raw,
        "figures": [fig_opt, fig_lr],
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Khối B3 — Thực nghiệm tối ưu Gradient Descent (Logistic)")
    parser.add_argument("--data", default="default of credit card clients.xls")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    out = run_b3_experiments(data_path=args.data, outdir=args.outdir, group_g=args.group, seed=args.seed)
    print(f"Hoàn tất B3: grad_err={out['grad_rel_err']:.2e}, logloss_diff={out['logloss_diff_vs_sklearn']:.2e}, auc_diff={out['auc_diff_vs_sklearn']:.2e}")