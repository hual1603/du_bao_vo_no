import numpy as np
from scipy.optimize import linprog


def to_pm1(y):
    """Chuyển nhãn nhị phân {0, 1} sang {-1, +1} theo slide Chương 2."""
    y_arr = np.asarray(y)
    return np.where(y_arr <= 0, -1, 1)


def count_misclassified(X, y_pm1, w, b):
    margins = y_pm1 * (X @ w + b)
    return int(np.sum(margins <= 0))


def perceptron_train(X, y, max_epochs=100, lr=1.0, shuffle=False, seed=2026):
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


def pocket_train(X, y, max_epochs=100, lr=1.0, shuffle=True, seed=2026):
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


def check_linear_separability_lp(X, y, max_samples=5000, seed=2026):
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