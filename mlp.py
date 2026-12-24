# -*- coding: utf-8 -*-
"""
Thành viên 3 — Khối B5: Mạng Neural nhiều lớp (MLP) và thuật toán lan truyền ngược (BP1–BP4)
tự cài đặt hoàn toàn bằng NumPy (không dùng autograd).

Hỗ trợ đầy đủ:
  - B5.1: Lan truyền thuận dạng lô (ma trận), lan truyền ngược BP1–BP4,
          các hàm kích hoạt ẩn (sigmoid, tanh, ReLU), tầng ra sigmoid + BCE.
  - B5.2: Kiểm tra gradient bằng sai phân hữu hạn cho toàn bộ tham số (W và b)
          trên >= 2 kiến trúc (gồm mạng >= 2 tầng ẩn), sai số tương đối <= 1e-6 (float64).
  - B5.3: Thực nghiệm kiến trúc (3 cấu hình), khởi tạo (zero/constant vs Xavier/He),
          và >= 2 hàm kích hoạt ẩn.
  - B5.4: Tối ưu SGD mini-batch vs Momentum, chính quy hóa L2, dừng sớm (Early Stopping),
          đường cong học huấn luyện – kiểm định.
  - B5.5: Đối chứng với scikit-learn MLPClassifier cùng kiến trúc và siêu tham số.

Chạy độc lập toàn bộ thí nghiệm B5:
    python mlp.py --group 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Any

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# =============================================================================
# 1. CÁC HÀM KÍCH HOẠT, ĐẠO HÀM VÀ HÀM MẤT MÁT (B5.1)
# =============================================================================

def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def d_relu(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(np.float64)


def tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def d_tanh(z: np.ndarray) -> np.ndarray:
    t = np.tanh(z)
    return 1.0 - t * t


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -500.0, 500.0)
    return np.where(
        z_clip >= 0.0,
        1.0 / (1.0 + np.exp(-z_clip)),
        np.exp(z_clip) / (1.0 + np.exp(z_clip)),
    )


def d_sigmoid(z: np.ndarray) -> np.ndarray:
    s = sigmoid(z)
    return s * (1.0 - s)


def bce(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))


def bce_l2(
    y: np.ndarray,
    p: np.ndarray,
    params: List[List[np.ndarray]],
    lam: float = 0.0,
    eps: float = 1e-12,
) -> float:
    """Hàm mất mát BCE có chính quy hóa L2: J = BCE(y, p) + (lam / 2) * sum ||W||_F^2."""
    loss = bce(y, p, eps=eps)
    if lam > 0.0:
        reg = 0.5 * lam * sum(float(np.sum(W * W)) for W, _ in params)
        loss += reg
    return float(loss)


# =============================================================================
# 2. KHỞI TẠO THAM SỐ, LAN TRUYỀN THUẬN VÀ LAN TRUYỀN NGƯỢC (BP1–BP4)
# =============================================================================

def init_params(
    layers: List[int],
    method: str = "he",
    seed: int = 0,
    const_val: float = 0.1,
) -> List[List[np.ndarray]]:
    """
    Khởi tạo trọng số W^(l) kích thước (n_out, n_in) và bias b^(l) kích thước (n_out,) ở float64.
    Hỗ trợ: 'he', 'xavier', 'zero', 'constant', 'small'.
    """
    rng = np.random.default_rng(seed)
    params: List[List[np.ndarray]] = []
    for n_in, n_out in zip(layers[:-1], layers[1:]):
        if method == "zero":
            W = np.zeros((n_out, n_in), dtype=np.float64)
            b = np.zeros(n_out, dtype=np.float64)
        elif method == "constant":
            W = np.full((n_out, n_in), float(const_val), dtype=np.float64)
            b = np.full(n_out, float(const_val), dtype=np.float64)
        elif method == "xavier":
            std = np.sqrt(2.0 / (n_in + n_out))
            W = rng.normal(0.0, std, (n_out, n_in)).astype(np.float64)
            b = np.zeros(n_out, dtype=np.float64)
        elif method == "he":
            std = np.sqrt(2.0 / n_in)
            W = rng.normal(0.0, std, (n_out, n_in)).astype(np.float64)
            b = np.zeros(n_out, dtype=np.float64)
        else:
            W = rng.normal(0.0, 0.01, (n_out, n_in)).astype(np.float64)
            b = np.zeros(n_out, dtype=np.float64)
        params.append([W, b])
    return params


def forward(
    X: np.ndarray,
    params: List[List[np.ndarray]],
    act: Callable[[np.ndarray], np.ndarray] = relu,
    out_act: Callable[[np.ndarray], np.ndarray] = sigmoid,
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """Lan truyền thuận dạng lô (ma trận): Z^(l) = A^(l-1) W^(l)T + b^(l)."""
    A = np.asarray(X, dtype=np.float64)
    cache: List[Tuple[np.ndarray, np.ndarray]] = []
    L = len(params)
    for l, (W, b) in enumerate(params):
        Z = A @ W.T + b
        A = out_act(Z) if l == L - 1 else act(Z)
        cache.append((Z, A))
    return A, cache


def backward(
    X: np.ndarray,
    y: np.ndarray,
    params: List[List[np.ndarray]],
    cache: List[Tuple[np.ndarray, np.ndarray]],
    d_act: Callable[[np.ndarray], np.ndarray] = d_relu,
    lam: float = 0.0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Lan truyền ngược theo 4 phương trình BP1–BP4 (dạng lô):
      BP1: Delta^(L) = (A^(L) - y) / N          (sigmoid + BCE)
      BP2: Delta^(l) = (Delta^(l+1) W^(l+1)) * f'(Z^(l))
      BP3: dW^(l)    = (Delta^(l))^T A^(l-1) + lam * W^(l)
      BP4: db^(l)    = sum_i Delta_i^(l)
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    n = len(y_arr)
    L = len(params)
    grads: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * L

    # BP1
    Delta = (cache[-1][1] - y_arr) / float(n)

    for l in range(L - 1, -1, -1):
        A_prev = X_arr if l == 0 else cache[l - 1][1]
        W = params[l][0]
        # BP3, BP4 (cộng đạo hàm chính quy hóa L2: lam * W)
        dW = Delta.T @ A_prev + lam * W
        db = np.sum(Delta, axis=0)
        grads[l] = (dW, db)
        if l > 0:
            # BP2
            Delta = (Delta @ W) * d_act(cache[l - 1][0])

    return grads  # type: ignore[return-value]


def copy_params(params: List[List[np.ndarray]]) -> List[List[np.ndarray]]:
    return [[W.copy(), b.copy()] for W, b in params]


# =============================================================================
# 3. HUẤN LUYỆN MLP: MINI-BATCH, MOMENTUM, L2, EARLY STOPPING (B5.1, B5.4)
# =============================================================================

def train_mlp(
    X: np.ndarray,
    y: np.ndarray,
    layers: List[int],
    act: Callable[[np.ndarray], np.ndarray] = relu,
    d_act: Callable[[np.ndarray], np.ndarray] = d_relu,
    method: str = "he",
    eta: float = 0.1,
    epochs: int = 50,
    batch_size: int = 32,
    lam: float = 0.001,
    seed: int = 0,
    optimizer: str = "mini-batch",
    beta: float = 0.9,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    patience: Optional[int] = None,
    return_details: bool = False,
):
    """
    Huấn luyện MLP bằng NumPy thuần:
      - optimizer: 'mini-batch' (SGD mini-batch) hoặc 'momentum' (Polyak momentum).
      - lam: hệ số chính quy hóa L2.
      - X_val, y_val, patience: nếu truyền đủ, kích hoạt dừng sớm (Early Stopping)
        và khôi phục bộ trọng số có val_loss nhỏ nhất.
      - return_details=False (mặc định): trả về (params, history) tương thích ngược với run_all.py.
    """
    X_tr = np.asarray(X, dtype=np.float64)
    y_tr = np.asarray(y, dtype=np.float64)
    params = init_params(layers, method=method, seed=seed)
    velocities = [[np.zeros_like(W), np.zeros_like(b)] for W, b in params]

    rng = np.random.default_rng(seed)
    N = len(y_tr)

    train_history: List[float] = []
    val_history: List[float] = []

    best_val_loss = np.inf
    best_params = copy_params(params)
    best_epoch = 0
    wait = 0
    stopped_epoch = epochs

    for ep in range(1, epochs + 1):
        idx = rng.permutation(N)
        for s in range(0, N, batch_size):
            b_idx = idx[s : s + batch_size]
            X_b, y_b = X_tr[b_idx], y_tr[b_idx]

            _, cache = forward(X_b, params, act=act)
            grads = backward(X_b, y_b, params, cache, d_act=d_act, lam=lam)

            if optimizer == "momentum":
                for (W, b), (dW, db), (vW, vb) in zip(params, grads, velocities):
                    vW[:] = beta * vW + eta * dW
                    vb[:] = beta * vb + eta * db
                    W -= vW
                    b -= vb
            else:
                for (W, b), (dW, db) in zip(params, grads):
                    W -= eta * dW
                    b -= eta * db

        # Ghi nhận đường cong học sau mỗi epoch (BCE không L2 để dễ so sánh trên Val)
        p_tr, _ = forward(X_tr, params, act=act)
        train_history.append(bce(y_tr, p_tr.ravel()))

        if X_val is not None and y_val is not None:
            p_v, _ = forward(X_val, params, act=act)
            v_loss = bce(y_val, p_v.ravel())
            val_history.append(v_loss)

            if v_loss < best_val_loss - 1e-6:
                best_val_loss = v_loss
                best_params = copy_params(params)
                best_epoch = ep
                wait = 0
            else:
                wait += 1
                if patience is not None and wait >= patience:
                    stopped_epoch = ep
                    break

    if X_val is not None and y_val is not None and patience is not None:
        params = best_params

    if return_details:
        return {
            "params": params,
            "train_loss": train_history,
            "val_loss": val_history,
            "best_epoch": best_epoch if val_history else epochs,
            "stopped_epoch": stopped_epoch,
            "best_val_loss": float(best_val_loss) if val_history else float(train_history[-1]),
        }
    return params, train_history


def predict_mlp_proba(
    X: np.ndarray,
    params: List[List[np.ndarray]],
    act: Callable[[np.ndarray], np.ndarray] = relu,
) -> np.ndarray:
    """Dự đoán xác suất vỡ nợ PD = a^(L)."""
    y_hat, _ = forward(X, params, act=act)
    return y_hat.ravel()


# =============================================================================
# 4. KIỂM TRA GRADIENT BẰNG SAI PHÂN HỮU HẠN CHO TOÀN BỘ THAM SỐ (B5.2)
# =============================================================================

def grad_check_mlp(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    params: List[List[np.ndarray]],
    act: Callable[[np.ndarray], np.ndarray] = relu,
    d_act: Callable[[np.ndarray], np.ndarray] = d_relu,
    eps: float = 1e-6,
    lam: float = 0.0,
    return_per_layer: bool = False,
):
    """
    Kiểm tra gradient bằng sai phân hữu hạn trung tâm cho TOÀN BỘ tham số (cả W^(l) và b^(l))
    ở độ chính xác float64.
    - return_per_layer=False: trả về sai số tương đối tổng thể (float) — tương thích ngược.
    - return_per_layer=True: trả về (overall_rel_error, per_layer_records).
    """
    X_arr = np.asarray(X_sub, dtype=np.float64)
    y_arr = np.asarray(y_sub, dtype=np.float64)
    p_copy = copy_params(params)

    _, cache = forward(X_arr, p_copy, act=act)
    grads = backward(X_arr, y_arr, p_copy, cache, d_act=d_act, lam=lam)

    all_num: List[float] = []
    all_ana: List[float] = []
    per_layer: List[Dict[str, Any]] = []

    for l_idx, ((W, b), (dW, db)) in enumerate(zip(p_copy, grads), start=1):
        # Kiểm tra ma trận trọng số W^(l)
        num_W = np.zeros_like(W)
        for idx in np.ndindex(W.shape):
            old = W[idx]
            W[idx] = old + eps
            Jp = bce_l2(y_arr, forward(X_arr, p_copy, act=act)[0].ravel(), p_copy, lam=lam)
            W[idx] = old - eps
            Jm = bce_l2(y_arr, forward(X_arr, p_copy, act=act)[0].ravel(), p_copy, lam=lam)
            W[idx] = old
            num_W[idx] = (Jp - Jm) / (2.0 * eps)

        rel_W = float(
            np.linalg.norm(num_W - dW) / (np.linalg.norm(num_W) + np.linalg.norm(dW) + 1e-15)
        )
        per_layer.append({
            "Tham số": f"W^({l_idx}) {tuple(W.shape)}",
            "Sai số tương đối": rel_W,
            "Sai số tuyệt đối max": float(np.max(np.abs(num_W - dW))),
            "Đạt (<=1e-6)": rel_W <= 1e-6,
        })
        all_num.extend(num_W.ravel().tolist())
        all_ana.extend(dW.ravel().tolist())

        # Kiểm tra véc-tơ độ lệch b^(l)
        num_b = np.zeros_like(b)
        for idx in range(len(b)):
            old = b[idx]
            b[idx] = old + eps
            Jp = bce_l2(y_arr, forward(X_arr, p_copy, act=act)[0].ravel(), p_copy, lam=lam)
            b[idx] = old - eps
            Jm = bce_l2(y_arr, forward(X_arr, p_copy, act=act)[0].ravel(), p_copy, lam=lam)
            b[idx] = old
            num_b[idx] = (Jp - Jm) / (2.0 * eps)

        rel_b = float(
            np.linalg.norm(num_b - db) / (np.linalg.norm(num_b) + np.linalg.norm(db) + 1e-15)
        )
        per_layer.append({
            "Tham số": f"b^({l_idx}) {tuple(b.shape)}",
            "Sai số tương đối": rel_b,
            "Sai số tuyệt đối max": float(np.max(np.abs(num_b - db))),
            "Đạt (<=1e-6)": rel_b <= 1e-6,
        })
        all_num.extend(num_b.ravel().tolist())
        all_ana.extend(db.ravel().tolist())

    num_vec = np.array(all_num, dtype=np.float64)
    ana_vec = np.array(all_ana, dtype=np.float64)
    overall_rel = float(
        np.linalg.norm(num_vec - ana_vec) / (np.linalg.norm(num_vec) + np.linalg.norm(ana_vec) + 1e-15)
    )

    if return_per_layer:
        return overall_rel, per_layer
    return overall_rel


# =============================================================================
# 5. CHẠY TRỌN BỘ THỰC NGHIỆM KHỐI B5 (B5.2 – B5.5) KHI GỌI TRỰC TIẾP
# =============================================================================

def _eval_binary(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import roc_auc_score, brier_score_loss
    auc = float(roc_auc_score(y_true, y_prob))
    return {
        "ROC-AUC": auc,
        "Gini": 2.0 * auc - 1.0,
        "Log-loss": bce(y_true, y_prob),
        "Brier": float(brier_score_loss(y_true, y_prob)),
    }


def run_b5_experiments(group_g: int = 10, outdir: str = ".") -> Dict[str, Any]:
    """Chạy đầy đủ các thực nghiệm B5.2, B5.3, B5.4, B5.5 trên tập Train/Val (không đụng Test)."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from data_prep import load_and_clean_data
    from sklearn.neural_network import MLPClassifier

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    tab_dir = os.path.join(outdir, "tables")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(tab_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    seed = 2026 + group_g
    data_path = Path(__file__).resolve().parent / "default of credit card clients.xls"
    X_tr, X_val, _, y_tr, y_val, _ = load_and_clean_data(str(data_path), group_g=group_g)
    d_in = X_tr.shape[1]

    print("=" * 80)
    print(f"THỰC NGHIỆM KHỐI B5 — MẠNG NEURAL NHIỀU LỚP (NHÓM G={group_g:02d}, SEED={seed})")
    print(f"Kích thước dữ liệu: Train={X_tr.shape}, Val={X_val.shape} (Tập Test được niêm phong)")
    print("=" * 80)

    # --- B5.2: Kiểm tra gradient trên 2 kiến trúc (gồm >= 2 tầng ẩn) ---
    print("\n[B5.2] KIỂM TRA GRADIENT BẰNG SAI PHÂN HỮU HẠN (float64, eps=1e-6, lam=0.001)")
    X_gc, y_gc = X_tr[:20], y_tr[:20]
    gc_configs = [
        ("Kiến trúc 1 tầng ẩn [d, 8, 1] (tanh)", [d_in, 8, 1], tanh, d_tanh, "xavier"),
        ("Kiến trúc 2 tầng ẩn [d, 8, 6, 1] (sigmoid)", [d_in, 8, 6, 1], sigmoid, d_sigmoid, "xavier"),
        ("Kiến trúc 2 tầng ẩn [d, 8, 6, 1] (ReLU)", [d_in, 8, 6, 1], relu, d_relu, "he"),
    ]
    b52_results = {}
    for title, layers, act_fn, d_act_fn, init_m in gc_configs:
        p0 = init_params(layers, method=init_m, seed=seed)
        overall, per_layer = grad_check_mlp(
            X_gc, y_gc, p0, act=act_fn, d_act=d_act_fn, eps=1e-6, lam=0.001, return_per_layer=True
        )
        b52_results[title] = {"overall_rel_error": overall, "per_layer": per_layer}
        print(f"\n  * {title} -> Sai số tổng thể: {overall:.3e} ({'ĐẠT' if overall <= 1e-6 else 'KHÔNG ĐẠT'})")
        for rec in per_layer:
            print(f"      - {rec['Tham số']:<18s}: rel_err = {rec['Sai số tương đối']:.3e} | max_diff = {rec['Sai số tuyệt đối max']:.3e}")

    # --- B5.3: Thực nghiệm kiến trúc, khởi tạo và hàm kích hoạt ẩn ---
    print("\n" + "-" * 80)
    print("[B5.3] THỰC NGHIỆM KIẾN TRÚC, KHỞI TẠO & HÀM KÍCH HOẠT TRÊN TẬP KIỂM ĐỊNH (VAL)")
    print("-" * 80)
    exp_b53 = [
        # 3 kiến trúc độ rộng / độ sâu (ReLU + He)
        ("Kiến trúc nông [d, 16, 1]", [d_in, 16, 1], relu, d_relu, "he", 0.05),
        ("Kiến trúc 2 tầng [d, 32, 16, 1]", [d_in, 32, 16, 1], relu, d_relu, "he", 0.05),
        ("Kiến trúc sâu 3 tầng [d, 64, 32, 16, 1]", [d_in, 64, 32, 16, 1], relu, d_relu, "he", 0.05),
        # Khởi tạo bằng 0 / hằng số vs Xavier / He (cùng kiến trúc [d, 32, 16, 1])
        ("Khởi tạo bằng 0 [d, 32, 16, 1] (ReLU)", [d_in, 32, 16, 1], relu, d_relu, "zero", 0.05),
        ("Khởi tạo hằng số 0.1 [d, 32, 16, 1] (ReLU)", [d_in, 32, 16, 1], relu, d_relu, "constant", 0.05),
        ("Khởi tạo Xavier [d, 32, 16, 1] (tanh)", [d_in, 32, 16, 1], tanh, d_tanh, "xavier", 0.05),
        # Hàm kích hoạt Sigmoid nhiều tầng (minh họa gradient biến mất)
        ("Hàm kích hoạt Sigmoid [d, 32, 16, 1] (Xavier)", [d_in, 32, 16, 1], sigmoid, d_sigmoid, "xavier", 0.05),
        ("Hàm kích hoạt Sigmoid 3 tầng [d, 64, 32, 16, 1]", [d_in, 64, 32, 16, 1], sigmoid, d_sigmoid, "xavier", 0.05),
    ]
    print(f"  {'Cấu hình thí nghiệm':<48s} | {'Val AUC':>8s} | {'Gini':>7s} | {'Val BCE':>8s} | {'Brier':>7s}")
    print("  " + "-" * 88)
    b53_results = []
    for label, layers, act_fn, d_act_fn, init_m, lr in exp_b53:
        res = train_mlp(
            X_tr, y_tr, layers, act=act_fn, d_act=d_act_fn, method=init_m,
            eta=lr, epochs=25, batch_size=128, lam=0.001, seed=seed,
            X_val=X_val, y_val=y_val, return_details=True,
        )
        m = _eval_binary(y_val, predict_mlp_proba(X_val, res["params"], act=act_fn))
        b53_results.append({"Cấu hình": label, **m})
        print(f"  {label:<48s} | {m['ROC-AUC']:8.4f} | {m['Gini']:7.4f} | {m['Log-loss']:8.4f} | {m['Brier']:7.4f}")

    # --- B5.4: Tối ưu (mini-batch vs momentum), L2 và Early Stopping ---
    print("\n" + "-" * 80)
    print("[B5.4] TỐI ƯU HÓA (MINI-BATCH VS MOMENTUM), L2 & DỪNG SỚM TRÊN TẬP VAL")
    print("-" * 80)
    best_arch = [d_in, 32, 16, 1]
    exp_b54 = [
        ("SGD Mini-batch (lam=0, no ES)", "mini-batch", 0.05, 0.0, None),
        ("SGD Mini-batch (lam=0.001, ES pat=6)", "mini-batch", 0.05, 0.001, 6),
        ("Momentum beta=0.9 (lam=0.001, ES pat=6)", "momentum", 0.02, 0.001, 6),
        ("Momentum beta=0.9 (lam=0.01, ES pat=6)", "momentum", 0.02, 0.01, 6),
    ]
    print(f"  {'Cấu hình tối ưu & chính quy hóa':<42s} | {'Best Ep':>7s} | {'Stop Ep':>7s} | {'Val AUC':>8s} | {'Val BCE':>8s}")
    print("  " + "-" * 82)
    best_custom_res = None
    best_custom_auc = -1.0
    b54_results = []
    for label, opt_name, lr, lam_val, pat in exp_b54:
        res = train_mlp(
            X_tr, y_tr, best_arch, act=relu, d_act=d_relu, method="he",
            eta=lr, epochs=40, batch_size=128, lam=lam_val, seed=seed,
            optimizer=opt_name, beta=0.9, X_val=X_val, y_val=y_val,
            patience=pat, return_details=True,
        )
        m = _eval_binary(y_val, predict_mlp_proba(X_val, res["params"], act=relu))
        b54_results.append({"Cấu hình": label, "best_epoch": res["best_epoch"], "stopped_epoch": res["stopped_epoch"], **m})
        print(f"  {label:<42s} | {res['best_epoch']:7d} | {res['stopped_epoch']:7d} | {m['ROC-AUC']:8.4f} | {m['Log-loss']:8.4f}")
        if m["ROC-AUC"] > best_custom_auc:
            best_custom_auc = m["ROC-AUC"]
            best_custom_res = (label, res, m)

    # --- B5.5: Đối chứng với scikit-learn MLPClassifier ---
    print("\n" + "-" * 80)
    print("[B5.5] ĐỐI CHỨNG VỚI THƯ VIỆN SCIKIT-LEARN (MLPClassifier)")
    print("-" * 80)
    sk_mlp = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="sgd",
        learning_rate_init=0.02,
        momentum=0.9,
        alpha=0.001,
        batch_size=128,
        max_iter=40,
        early_stopping=False,
        random_state=seed,
    )
    sk_mlp.fit(X_tr, y_tr)
    p_sk_val = sk_mlp.predict_proba(X_val)[:, 1]
    m_sk = _eval_binary(y_val, p_sk_val)

    best_lbl, _, m_custom = best_custom_res  # type: ignore[misc]
    print(f"  * MLP NumPy tự cài đặt ({best_lbl}):")
    print(f"      Val ROC-AUC = {m_custom['ROC-AUC']:.4f} | Gini = {m_custom['Gini']:.4f} | Log-loss = {m_custom['Log-loss']:.4f} | Brier = {m_custom['Brier']:.4f}")
    print(f"  * MLPClassifier scikit-learn (32, 16, sgd+momentum, alpha=0.001):")
    print(f"      Val ROC-AUC = {m_sk['ROC-AUC']:.4f} | Gini = {m_sk['Gini']:.4f} | Log-loss = {m_sk['Log-loss']:.4f} | Brier = {m_sk['Brier']:.4f}")
    print(f"  -> Chênh lệch Val ROC-AUC: {abs(m_custom['ROC-AUC'] - m_sk['ROC-AUC']):.4f}")
    print("=" * 80)

    # Lưu toàn bộ bảng kết quả B5 ra tables/ và vẽ đường cong học B5.4 ra figures/
    gc_rows = []
    for arch_title, rec_d in b52_results.items():
        for lr_rec in rec_d["per_layer"]:
            gc_rows.append({"Kien_Truc": arch_title, "Sai_So_Tong_The": rec_d["overall_rel_error"], **lr_rec})
    pd.DataFrame(gc_rows).to_csv(os.path.join(tab_dir, "b5_grad_check.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(b53_results).to_csv(os.path.join(tab_dir, "b5_arch_init_act.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(b54_results).to_csv(os.path.join(tab_dir, "b5_optim_reg.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([
        {"Mo_Hinh": f"MLP NumPy ({best_lbl})", **m_custom},
        {"Mo_Hinh": "MLPClassifier (sklearn)", **m_sk},
    ]).to_csv(os.path.join(tab_dir, "b5_sklearn_compare.csv"), index=False, encoding="utf-8-sig")

    # Vẽ learning curve Train vs Val cho cấu hình tốt nhất (B5.4)
    _, best_res_obj, _ = best_custom_res  # type: ignore[misc]
    fig_lc = os.path.join(fig_dir, "b5_learning_curves.png")
    tr_hist = best_res_obj.get("train_loss", best_res_obj.get("history", []))
    val_hist = best_res_obj.get("val_loss", [])
    if len(tr_hist) > 0:
        fig, ax = plt.subplots(figsize=(9.2, 4.4))
        ep_x = np.arange(1, len(tr_hist) + 1)
        ax.plot(ep_x, tr_hist, color="#1D3557", linewidth=2.0, label="Train BCE")
        if len(val_hist) == len(tr_hist):
            ax.plot(ep_x, val_hist, color="#D64045", linewidth=2.0, linestyle="--", label="Validation BCE")
        if "best_epoch" in best_res_obj:
            ax.axvline(best_res_obj["best_epoch"], color="#2A9D8F", linestyle=":", linewidth=1.4, label=f"Best epoch = {best_res_obj['best_epoch']}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary Cross-Entropy Loss")
        ax.set_title(f"B5.4: Đường cong học MLP ({best_lbl}, G={group_g}, SEED={seed})", fontsize=10.2, fontweight="bold")
        ax.legend(fontsize=8.6)
        ax.grid(alpha=0.35)
        fig.tight_layout()
        fig.savefig(fig_lc, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return {
        "b52_grad_check": b52_results,
        "b53_arch_init_act": b53_results,
        "b54_optim_reg": b54_results,
        "b55_sklearn_compare": {"custom": m_custom, "sklearn": m_sk},
        "figures": [fig_lc] if os.path.exists(fig_lc) else [],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy trọn bộ thực nghiệm Khối B5 (MLP tự cài đặt)")
    parser.add_argument("--group", type=int, default=10, help="Mã nhóm G (mặc định G=10 -> SEED=2036)")
    parser.add_argument("--outdir", default=".", help="Thư mục gốc lưu tables/ và figures/")
    args = parser.parse_args()
    run_b5_experiments(group_g=args.group, outdir=args.outdir)
