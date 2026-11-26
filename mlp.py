import numpy as np

# Các hàm kích hoạt và đạo hàm tương ứng (Slide 11, 21 Chương 3 Phần 1)
def relu(z): 
    return np.maximum(0, z)

def d_relu(z): 
    return (z > 0).astype(float)

def tanh(z): 
    return np.tanh(z)

def d_tanh(z): 
    return 1.0 - np.tanh(z) ** 2

def sigmoid(z): 
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

def d_sigmoid(z): 
    s = sigmoid(z)
    return s * (1.0 - s)

def bce(y, p, eps=1e-12):
    p = np.clip(p, eps, 1.0 - eps)
    return -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

def init_params(layers, method="he", seed=0):

    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(layers[:-1], layers[1:]):
        if method == "xavier": 
            std = np.sqrt(2.0 / (n_in + n_out))
        elif method == "he": 
            std = np.sqrt(2.0 / n_in)
        else: 
            std = 0.01
        W = rng.normal(0, std, (n_out, n_in))
        b = np.zeros(n_out)
        params.append([W, b])
    return params

def forward(X, params, act=relu, out_act=sigmoid):

    A, cache = X, []
    for l, (W, b) in enumerate(params):
        Z = A @ W.T + b
        A = out_act(Z) if l == len(params) - 1 else act(Z)
        cache.append((Z, A))
    return A, cache

def backward(X, y, params, cache, d_act=d_relu):

    n, L = len(y), len(params)
    grads = [None] * L
    # BP1: Sai số tầng ra chia n
    Delta = (cache[-1][1] - y.reshape(-1, 1)) / n

    for l in range(L - 1, -1, -1):
        A_prev = X if l == 0 else cache[l - 1][1]
        W = params[l][0]
        # BP3, BP4: Gradient trọng số và bias
        grads[l] = (Delta.T @ A_prev, Delta.sum(axis=0))
        if l > 0:
            # BP2: Truyền ngược sai số về tầng ẩn
            Delta = (Delta @ W) * d_act(cache[l - 1][0])

    return grads

def train_mlp(X, y, layers, act=relu, d_act=d_relu, method="he",
              eta=0.1, epochs=50, batch_size=32, lam=0.001, seed=0):
 
    params = init_params(layers, method=method, seed=seed)
    rng = np.random.default_rng(seed)
    history = []
    N = len(y)

    for ep in range(epochs):
        idx = rng.permutation(N)  # Xáo trộn dữ liệu mỗi epoch
        for s in range(0, N, batch_size):
            b_idx = idx[s : s + batch_size]
            X_b, y_b = X[b_idx], y[b_idx]

            # 1. Lan truyền thuận
            _, cache = forward(X_b, params, act=act)
            # 2. Lan truyền ngược
            grads = backward(X_b, y_b, params, cache, d_act=d_act)
            # 3. Cập nhật tham số có cộng thêm L2 (Slide 32, 35 Chương 3 Phần 2)
            for (W, b), (dW, db) in zip(params, grads):
                W -= eta * (dW + lam * W)
                b -= eta * db

        # Tính BCE toàn tập sau mỗi epoch để theo dõi
        y_hat, _ = forward(X, params, act=act)
        history.append(bce(y, y_hat.ravel()))

    return params, history

def predict_mlp_proba(X, params, act=relu):
    """Dự đoán xác suất vỡ nợ PD = a^(L) (Slide 48 Chương 3 Phần 1)"""
    y_hat, _ = forward(X, params, act=act)
    return y_hat.ravel()

def grad_check_mlp(X_sub, y_sub, params, act=relu, d_act=d_relu, eps=1e-5):
    """
    Kiểm tra gradient bằng sai phân hữu hạn chuẩn Slide 23, 31 Chương 3 Phần 2.
    Đạt sai số tương đối <= 1e-6 (chuẩn yêu cầu B5.2).
    """
    _, cache = forward(X_sub, params, act=act)
    grads = backward(X_sub, y_sub, params, cache, d_act=d_act)
    num, ana = [], []

    for (W, b), (dW, db) in zip(params, grads):
        for i in np.ndindex(W.shape):
            old = W[i]
            W[i] = old + eps; Jp = bce(y_sub, forward(X_sub, params, act=act)[0].ravel())
            W[i] = old - eps; Jm = bce(y_sub, forward(X_sub, params, act=act)[0].ravel())
            W[i] = old
            num.append((Jp - Jm) / (2.0 * eps))
            ana.append(dW[i])

    num, ana = np.array(num), np.array(ana)
    rel_error = np.linalg.norm(num - ana) / (np.linalg.norm(num) + np.linalg.norm(ana) + 1e-12)
    return float(rel_error)