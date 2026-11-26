import numpy as np

def sigmoid(z):
    """Sigmoid ổn định số tránh tràn số exp (Slide 41 Chương 1, Slide 21 Chương 3)"""
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

def bce_loss(y, p, eps=1e-12):
    """Mất mát Binary Cross-Entropy (Slide 18, 21 Chương 3)"""
    p = np.clip(p, eps, 1.0 - eps)
    return -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

def train_logistic_regression(X, y, optimizer="mini-batch", eta=0.05, epochs=50, 
                              batch_size=64, gamma=0.9, alpha=0.01, seed=2026):
    """
    Huấn luyện Hồi quy Logistic bằng NumPy chuẩn Slide Chương 1.
    - Optimizer: 'batch', 'mini-batch', 'sgd', 'momentum' (Slide 07, 29, 33, 41)
    - alpha: Hệ số chính quy hóa L2 (weight decay)
    - gamma: Hệ số quán tính momentum (mặc định 0.9)
    """
    rng = np.random.default_rng(seed)
    N, d = X.shape
    w = rng.normal(0, 0.01, size=d)
    b = 0.0
    v_w = np.zeros_like(w)
    v_b = 0.0
    loss_history = []

    for epoch in range(epochs):
        idx = rng.permutation(N)  # Xáo trộn dữ liệu đầu mỗi epoch (Slide 29, 43 Chương 1)

        if optimizer == "batch":
            # Batch GD: duyệt toàn bộ N mẫu mỗi bước (Slide 29, 41 Chương 1)
            y_hat = sigmoid(X @ w + b)
            dw = (1.0 / N) * X.T @ (y_hat - y) + alpha * w
            db = np.mean(y_hat - y)
            w -= eta * dw
            b -= eta * db

        elif optimizer == "momentum":
            # GD với Momentum của Polyak (Slide 33, 37 Chương 1)
            y_hat = sigmoid(X @ w + b)
            dw = (1.0 / N) * X.T @ (y_hat - y) + alpha * w
            db = np.mean(y_hat - y)
            v_w = gamma * v_w + eta * dw
            v_b = gamma * v_b + eta * db
            w -= v_w
            b -= v_b

        elif optimizer == "sgd":
            # SGD: Cập nhật sau mỗi mẫu đơn lẻ (Slide 41, 43 Chương 1)
            for i in idx:
                xi, yi = X[i], y[i]
                y_hat_i = sigmoid(np.dot(xi, w) + b)
                dw = (y_hat_i - yi) * xi + alpha * w
                db = y_hat_i - yi
                w -= eta * dw
                b -= eta * db

        else:  # 'mini-batch' (mặc định)
            # Mini-batch GD: m mẫu ngẫu nhiên mỗi bước (Slide 29, 41 Chương 1)
            for s in range(0, N, batch_size):
                b_idx = idx[s : s + batch_size]
                X_b, y_b = X[b_idx], y[b_idx]
                bs = len(b_idx)

                y_hat_b = sigmoid(X_b @ w + b)
                dw = (1.0 / bs) * X_b.T @ (y_hat_b - y_b) + alpha * w
                db = np.mean(y_hat_b - y_b)
                w -= eta * dw
                b -= eta * db

        # Theo dõi mất mát qua từng epoch
        current_loss = bce_loss(y, sigmoid(X @ w + b))
        loss_history.append(current_loss)

    return w, b, loss_history

def predict_logistic_proba(X, w, b):
    return sigmoid(X @ w + b)

def check_linear_grad(X_sample, y_sample, w, b, eps=1e-5):
    """Kiểm tra gradient bằng sai phân hữu hạn (Slide 30 Chương 1, sai số <= 1e-6)"""
    N = len(y_sample)
    y_hat = sigmoid(X_sample @ w + b)
    ana_dw = (1.0 / N) * X_sample.T @ (y_hat - y_sample)
    
    num_dw = np.zeros_like(w)
    for j in range(len(w)):
        w_plus = w.copy(); w_plus[j] += eps
        w_minus = w.copy(); w_minus[j] -= eps
        J_plus = bce_loss(y_sample, sigmoid(X_sample @ w_plus + b))
        J_minus = bce_loss(y_sample, sigmoid(X_sample @ w_minus + b))
        num_dw[j] = (J_plus - J_minus) / (2.0 * eps)
        
    rel_error = np.linalg.norm(num_dw - ana_dw) / (np.linalg.norm(num_dw) + np.linalg.norm(ana_dw) + 1e-12)
    return rel_error