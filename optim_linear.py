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
    seed=2026,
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