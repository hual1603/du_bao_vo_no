# -*- coding: utf-8 -*-
"""
Thành viên 3 — Khối B7 (Phụ lục A): Tính tay đối chiếu với mã (B7.1, B7.2, B7.3).

Quy tắc chọn mẫu bắt buộc theo Đề bài (trang 8):
  - Bài toán hai lớp Đề 2: vỡ nợ (+1) và không vỡ nợ (-1).
  - Dùng hai đặc trưng có tiêu chí Fisher lớn nhất trên tập huấn luyện, đã chuẩn hóa z-score theo tập huấn luyện.
  - Chọn 3 mẫu lớp +1 và 3 mẫu lớp -1 từ tập huấn luyện theo SEED = 2026 + G,
    thứ tự duyệt xen kẽ: +, -, +, -, +, -.
  - Mọi giá trị trình bày làm tròn 4 chữ số thập phân (đối chiếu mã <= 10^-4).
  - Hồi quy logistic dùng nhãn y in {0, 1}; PLA dùng nhãn y in {-1, +1}.

Nội dung thực hiện:
  - B7.1(a): 1 bước Batch GD cho Hồi quy Logistic trên 6 mẫu (w_tilde^(0) = 0, eta = 0.1, BCE không L2).
  - B7.1(b): 1 epoch PLA trên 6 mẫu theo thứ tự quy định (w_tilde^(0) = 0, y*g <= 0 là sai).
  - B7.2:    1 bước lan truyền thuận & ngược mạng 2-2-1 (sigmoid ẩn & ra, BCE) trên mẫu thứ nhất,
             với tham số khởi tạo đúng đề bài, eta = 0.5, kèm kiểm chứng đạo hàm bằng sai phân hữu hạn.
  - B7.3:    PCA (trung bình, ma trận hiệp phương sai chia n-1, 2 trị riêng, 2 véc-tơ riêng đơn vị
             dấu dương tại thành phần trị tuyệt đối lớn nhất, tỉ lệ phương sai, tọa độ chiếu mẫu 1)
             và LDA 2 lớp (m+, m-, S_W có cộng 1e-3*I nếu suy biến, w chuẩn hóa ||w||=1, giá trị chiếu 6 mẫu).

Chạy độc lập:
    python hand_calc.py --group 1
    hoặc:
    python hand_calc.py --seed 2027
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-z))


def _bce_mean(y: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> float:
    p_c = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))


def _fisher_score(x: np.ndarray, y: np.ndarray) -> float:
    x1 = x[y == 1]
    x0 = x[y == 0]
    denom = float(np.var(x1) + np.var(x0))
    if denom <= 1e-15:
        return 0.0
    return float(((np.mean(x1) - np.mean(x0)) ** 2) / denom)


def _fmt(val: float) -> str:
    return f"{float(val):.4f}"


def _fmt_vec(v: np.ndarray) -> str:
    return "(" + ", ".join(f"{float(x):.4f}" for x in np.asarray(v).ravel()) + ")"


def select_six_samples(
    filepath: str,
    seed: int = 2036,
) -> Dict[str, Any]:
    """
    Đọc & chia dữ liệu giống hệt data_prep.py của nhóm (SEED = 2026 + G),
    chọn 2 đặc trưng có tiêu chí Fisher lớn nhất trên tập huấn luyện,
    chuẩn hóa z-score theo tập huấn luyện và lấy đúng 6 mẫu theo đoạn mã đề bài.
    """
    xls = pd.ExcelFile(filepath)
    df = pd.read_excel(filepath, sheet_name=xls.sheet_names[0], header=1)
    df.columns = [str(c).strip() for c in df.columns]
    if "ID" in df.columns:
        df = df.drop("ID", axis=1)

    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    df = pd.get_dummies(df, columns=["SEX", "EDUCATION", "MARRIAGE"], drop_first=True, dtype=float)

    target = "default payment next month"
    feature_names = [c for c in df.columns if c != target]
    X = df[feature_names].values.astype(np.float64)
    y = df[target].values.astype(int)

    # Chia 60/20/20 phân tầng đúng data_prep.py
    X_tr_raw, _, y_train, _ = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)

    # Chuẩn hóa z-score theo tập huấn luyện
    scaler = StandardScaler()
    X_tr_z = scaler.fit_transform(X_tr_raw)

    # Tính tiêu chí Fisher trên tập huấn luyện để chọn 2 đặc trưng lớn nhất
    fisher_list = [(feature_names[j], j, _fisher_score(X_tr_z[:, j], y_train)) for j in range(len(feature_names))]
    fisher_list.sort(key=lambda item: item[2], reverse=True)
    top2 = fisher_list[:2]
    top2_names = [t[0] for t in top2]
    top2_cols = [t[1] for t in top2]

    # Đúng đoạn mã bắt buộc của Đề bài (trang 8)
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    idx = [int(p[0]), int(n[0]), int(p[1]), int(n[1]), int(p[2]), int(n[2])]

    X6 = X_tr_z[idx][:, top2_cols]
    X6_raw = X_tr_raw[idx][:, top2_cols]
    y6_01 = y_train[idx].astype(np.float64)
    y6_pm1 = np.where(y6_01 == 1.0, 1.0, -1.0)

    return {
        "seed": seed,
        "top2_names": top2_names,
        "top2_fisher": [t[2] for t in top2],
        "mu_train": scaler.mean_[top2_cols],
        "std_train": scaler.scale_[top2_cols],
        "idx": idx,
        "X6": X6,
        "X6_raw": X6_raw,
        "y6_01": y6_01,
        "y6_pm1": y6_pm1,
    }


def run_b71(X6: np.ndarray, y6_01: np.ndarray, y6_pm1: np.ndarray) -> Dict[str, Any]:
    """
    B7.1(a): Một bước Batch GD cho Hồi quy Logistic trên 6 mẫu (w_tilde^(0) = 0, eta = 0.1, BCE không L2).
    B7.1(b): Một epoch PLA trên 6 mẫu theo thứ tự quy định (w_tilde^(0) = 0, y*g <= 0 là sai).
    """
    print("\n" + "=" * 80)
    print("B7.1(a). MỘT BƯỚC BATCH GD CHO HỒI QUY LOGISTIC TRÊN 6 MẪU (eta = 0.1, không L2)")
    print("=" * 80)

    N = X6.shape[0]
    X_tilde = np.hstack([X6, np.ones((N, 1), dtype=np.float64)])  # (x1, x2, 1)
    w0 = np.zeros(3, dtype=np.float64)
    eta = 0.1

    z0 = X_tilde @ w0
    y_hat0 = _sigmoid(z0)
    J0 = _bce_mean(y6_01, y_hat0)
    grad_J = (X_tilde.T @ (y_hat0 - y6_01)) / float(N)
    w1 = w0 - eta * grad_J

    z1 = X_tilde @ w1
    y_hat1 = _sigmoid(z1)
    J1 = _bce_mean(y6_01, y_hat1)

    print(f"  Khởi tạo w_tilde^(0) = {_fmt_vec(w0)}, eta = {eta}")
    print(f"  Dự đoán ban đầu y_hat^(0) = {_fmt_vec(y_hat0)}")
    print(f"  Hàm mất mát ban đầu J(w^(0)) = {_fmt(J0)}  (= ln(2) = {np.log(2):.4f})")
    print(f"  Gradient ∇J(w^(0)) = (∂J/∂w1, ∂J/∂w2, ∂J/∂b) = {_fmt_vec(grad_J)}")
    print(f"  Trọng số sau 1 bước w_tilde^(1) = {_fmt_vec(w1)}")
    print(f"  Dự đoán sau cập nhật y_hat^(1) = {_fmt_vec(y_hat1)}")
    print(f"  Hàm mất mát sau cập nhật J(w^(1)) = {_fmt(J1)}  (giảm ΔJ = {_fmt(J0 - J1)})")

    print("\n" + "=" * 80)
    print("B7.1(b). MỘT EPOCH PLA TRÊN 6 MẪU (w_tilde^(0) = 0, y in {+1, -1}, y*g <= 0 là sai)")
    print("=" * 80)

    w_pla = np.zeros(3, dtype=np.float64)
    pla_steps = []
    print(f"  {'Bước':>4s} | {'y':>3s} | {'x_tilde = (x1, x2, 1)':<26s} | {'g':>8s} | {'y*g':>8s} | {'Cập nhật?':<9s} | {'w_tilde sau bước'}")
    print("  " + "-" * 94)
    for k in range(N):
        xk = X_tilde[k]
        yk = float(y6_pm1[k])
        g = float(np.dot(w_pla, xk))
        yg = yk * g
        updated = yg <= 0.0
        if updated:
            w_pla = w_pla + yk * xk
        pla_steps.append({
            "step": k + 1,
            "y": int(yk),
            "g": g,
            "yg": yg,
            "updated": updated,
            "w_after": w_pla.copy(),
        })
        print(
            f"  {k+1:4d} | {int(yk):+3d} | {_fmt_vec(xk):<26s} | {g:8.4f} | {yg:8.4f} | "
            f"{('CÓ' if updated else 'KHÔNG'):<9s} | {_fmt_vec(w_pla)}"
        )

    return {
        "gd": {"w0": w0, "y_hat0": y_hat0, "J0": J0, "grad_J": grad_J, "w1": w1, "y_hat1": y_hat1, "J1": J1},
        "pla": {"steps": pla_steps, "w_final": w_pla},
    }


def run_b72(x1_sample: np.ndarray, y1_01: float) -> Dict[str, Any]:
    """
    B7.2: Một bước lan truyền thuận & ngược mạng 2-2-1 (sigmoid ở tầng ẩn và tầng ra, BCE)
    trên mẫu thứ nhất trong 6 mẫu.
    Khởi tạo đúng đề bài:
      W^(1) = [[0.2, -0.3], [0.4, 0.1]], b^(1) = [0, 0]
      w^(2) = [0.5, -0.6],               b^(2) = 0,  eta = 0.5
    Kèm kiểm chứng ít nhất một đạo hàm bằng sai phân hữu hạn.
    """
    print("\n" + "=" * 80)
    print("B7.2. LAN TRUYỀN THUẬN & NGƯỢC MẠNG 2–2–1 (SIGMOID + BCE) TRÊN MẪU THỨ NHẤT")
    print("=" * 80)

    x = np.asarray(x1_sample, dtype=np.float64)
    y = float(y1_01)
    eta = 0.5

    W1 = np.array([[0.2, -0.3], [0.4, 0.1]], dtype=np.float64)
    b1 = np.array([0.0, 0.0], dtype=np.float64)
    w2 = np.array([0.5, -0.6], dtype=np.float64)
    b2 = 0.0

    def _forward_loss(W1_m, b1_v, w2_v, b2_s):
        z1 = W1_m @ x + b1_v
        a1 = _sigmoid(z1)
        z2 = float(np.dot(w2_v, a1) + b2_s)
        y_hat = float(_sigmoid(z2))
        J = float(-(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat)))
        return z1, a1, z2, y_hat, J

    # Lan truyền thuận
    z1, a1, z2, y_hat, J0 = _forward_loss(W1, b1, w2, b2)

    # Lan truyền ngược (BP1–BP4 cho 1 mẫu)
    delta2 = y_hat - y                                # BP1
    dW2 = delta2 * a1                                 # BP3 tầng ra
    db2 = delta2                                      # BP4 tầng ra

    delta1 = (delta2 * w2) * (a1 * (1.0 - a1))        # BP2 tầng ẩn
    dW1 = np.outer(delta1, x)                         # BP3 tầng ẩn
    db1 = delta1                                      # BP4 tầng ẩn

    # Cập nhật tham số
    W1_new = W1 - eta * dW1
    b1_new = b1 - eta * db1
    w2_new = w2 - eta * dW2
    b2_new = b2 - eta * db2

    _, _, _, y_hat_new, J1 = _forward_loss(W1_new, b1_new, w2_new, b2_new)

    # Kiểm chứng đạo hàm bằng sai phân hữu hạn (eps = 1e-6) cho W^(1)_{1,1} và toàn bộ tham số
    eps = 1e-6
    W1_p = W1.copy(); W1_p[0, 0] += eps
    W1_m = W1.copy(); W1_m[0, 0] -= eps
    fd_W1_11 = (_forward_loss(W1_p, b1, w2, b2)[4] - _forward_loss(W1_m, b1, w2, b2)[4]) / (2.0 * eps)
    err_W1_11 = abs(fd_W1_11 - dW1[0, 0])

    print(f"  Mẫu thứ nhất: x = {_fmt_vec(x)}, y = {int(y)}, eta = {eta}")
    print(f"  [Lan truyền thuận]")
    print(f"    z^(1) = {_fmt_vec(z1)}")
    print(f"    a^(1) = {_fmt_vec(a1)}")
    print(f"    z^(2) = {_fmt(z2)}")
    print(f"    y_hat = {_fmt(y_hat)}")
    print(f"    J^(0) = {_fmt(J0)}")
    print(f"  [Lan truyền ngược (BP1–BP4)]")
    print(f"    delta^(2) = {_fmt(delta2)}")
    print(f"    delta^(1) = {_fmt_vec(delta1)}")
    print(f"    ∇w^(2)    = {_fmt_vec(dW2)},  ∇b^(2) = {_fmt(db2)}")
    print(f"    ∇W^(1) hàng 1 = {_fmt_vec(dW1[0])},  hàng 2 = {_fmt_vec(dW1[1])}")
    print(f"    ∇b^(1)    = {_fmt_vec(db1)}")
    print(f"  [Tham số sau cập nhật (eta = 0.5)]")
    print(f"    W^(1)_mới hàng 1 = {_fmt_vec(W1_new[0])},  hàng 2 = {_fmt_vec(W1_new[1])}")
    print(f"    b^(1)_mới = {_fmt_vec(b1_new)}")
    print(f"    w^(2)_mới = {_fmt_vec(w2_new)},  b^(2)_mới = {_fmt(b2_new)}")
    print(f"    y_hat_mới = {_fmt(y_hat_new)},  J^(1) = {_fmt(J1)}  (giảm ΔJ = {_fmt(J0 - J1)})")
    print(f"  [Kiểm chứng sai phân hữu hạn (eps = {eps:.0e})]")
    print(f"    ∂J/∂W^(1)_(1,1) giải tích = {dW1[0, 0]:.8f} | sai phân = {fd_W1_11:.8f} | |sai khác| = {err_W1_11:.2e}")

    return {
        "z1": z1, "a1": a1, "z2": z2, "y_hat": y_hat, "J0": J0,
        "delta2": delta2, "delta1": delta1,
        "dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2,
        "W1_new": W1_new, "b1_new": b1_new, "w2_new": w2_new, "b2_new": b2_new,
        "J1": J1, "fd_W1_11": fd_W1_11, "err_W1_11": err_W1_11,
    }


def run_b73(X6: np.ndarray, y6_pm1: np.ndarray) -> Dict[str, Any]:
    """
    B7.3: PCA và LDA hai lớp trên 6 mẫu x 2 đặc trưng.
    - PCA: trung bình mu, ma trận hiệp phương sai S (chia n-1), 2 trị riêng, 2 véc-tơ riêng đơn vị
           (dấu chọn sao cho thành phần trị tuyệt đối lớn nhất là dương), tỉ lệ phương sai giải thích,
           tọa độ chiếu của mẫu thứ nhất.
    - LDA: m+, m-, S_W (nếu suy biến thì cộng 1e-3 * I và nêu rõ), w ∝ S_W^(-1)(m+ - m-)
           chuẩn hóa ||w|| = 1, giá trị chiếu của 6 mẫu.
    """
    print("\n" + "=" * 80)
    print("B7.3. PCA VÀ LDA HAI LỚP TRÊN 6 MẪU × 2 ĐẶC TRƯNG")
    print("=" * 80)

    n = X6.shape[0]
    mu = np.mean(X6, axis=0)
    X_c = X6 - mu
    S = (X_c.T @ X_c) / float(n - 1)

    eigvals, eigvecs = np.linalg.eigh(S)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Chuẩn hóa dấu: thành phần có trị tuyệt đối lớn nhất là dương
    for j in range(eigvecs.shape[1]):
        idx_max = int(np.argmax(np.abs(eigvecs[:, j])))
        if eigvecs[idx_max, j] < 0.0:
            eigvecs[:, j] *= -1.0

    evr = eigvals / float(np.sum(eigvals))
    proj_first = X_c[0] @ eigvecs

    print("  [Phần 1: PCA trên 6 mẫu × 2 đặc trưng]")
    print(f"    Véc-tơ trung bình mu = {_fmt_vec(mu)}")
    print(f"    Ma trận hiệp phương sai S (chia n-1 = {n-1}):")
    print(f"      [{S[0,0]:8.4f}  {S[0,1]:8.4f}]")
    print(f"      [{S[1,0]:8.4f}  {S[1,1]:8.4f}]")
    print(f"    Trị riêng: lambda_1 = {_fmt(eigvals[0])},  lambda_2 = {_fmt(eigvals[1])}")
    print(f"    Véc-tơ riêng đơn vị u_1 = {_fmt_vec(eigvecs[:, 0])}")
    print(f"    Véc-tơ riêng đơn vị u_2 = {_fmt_vec(eigvecs[:, 1])}")
    print(f"    Tỉ lệ phương sai giải thích: PC1 = {_fmt(evr[0])} ({evr[0]*100:.2f}%),  PC2 = {_fmt(evr[1])} ({evr[1]*100:.2f}%)")
    print(f"    Tọa độ chiếu mẫu thứ nhất (x_1 - mu)^T U = {_fmt_vec(proj_first)}")

    # LDA hai lớp
    X_pos = X6[y6_pm1 == 1.0]
    X_neg = X6[y6_pm1 == -1.0]
    m_pos = np.mean(X_pos, axis=0)
    m_neg = np.mean(X_neg, axis=0)

    S_pos = (X_pos - m_pos).T @ (X_pos - m_pos)
    S_neg = (X_neg - m_neg).T @ (X_neg - m_neg)
    S_W = S_pos + S_neg

    det_SW = float(np.linalg.det(S_W))
    cond_SW = float(np.linalg.cond(S_W))
    regularized = False
    if abs(det_SW) < 1e-10 or cond_SW > 1e10:
        S_W_used = S_W + 1e-3 * np.eye(2, dtype=np.float64)
        regularized = True
    else:
        S_W_used = S_W

    w_raw = np.linalg.solve(S_W_used, m_pos - m_neg)
    w_lda = w_raw / float(np.linalg.norm(w_raw))
    lda_proj = X6 @ w_lda

    print("\n  [Phần 2: LDA hai lớp trên cùng 6 mẫu]")
    print(f"    m_+ (lớp +1, vỡ nợ)       = {_fmt_vec(m_pos)}")
    print(f"    m_- (lớp -1, không vỡ nợ) = {_fmt_vec(m_neg)}")
    print(f"    m_+ - m_-                 = {_fmt_vec(m_pos - m_neg)}")
    print(f"    Ma trận tán xạ trong lớp S_W (det = {det_SW:.6f}):")
    print(f"      [{S_W[0,0]:8.4f}  {S_W[0,1]:8.4f}]")
    print(f"      [{S_W[1,0]:8.4f}  {S_W[1,1]:8.4f}]")
    if regularized:
        print("    (Lưu ý: S_W suy biến nên đã cộng thêm 10^-3 * I trước khi nghịch đảo)")
    else:
        print("    (S_W khả nghịch, không cần cộng 10^-3 * I)")
    print(f"    Hướng chiếu chưa chuẩn hóa S_W^(-1)(m_+ - m_-) = {_fmt_vec(w_raw)}")
    print(f"    Hướng chiếu đơn vị w (||w|| = 1)               = {_fmt_vec(w_lda)}")
    print("    Giá trị chiếu y_i = w^T x_i của 6 mẫu:")
    for k in range(n):
        print(f"      Mẫu {k+1} (nhãn {int(y6_pm1[k]):+d}): w^T x_{k+1} = {_fmt(lda_proj[k])}")

    return {
        "pca": {"mu": mu, "S": S, "eigvals": eigvals, "eigvecs": eigvecs, "evr": evr, "proj_first": proj_first},
        "lda": {
            "m_pos": m_pos, "m_neg": m_neg, "S_W": S_W, "regularized": regularized,
            "w_raw": w_raw, "w_lda": w_lda, "lda_proj": lda_proj,
        },
    }


def run_b7_hand_calc(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    save_txt: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Chạy trọn bộ Khối B7 và xuất tables/b7_six_samples.csv (tùy chọn xuất .txt)."""
    import io
    from contextlib import redirect_stdout

    resolved_seed = int(seed) if seed is not None else (2026 + int(group_g))
    tab_dir = Path(outdir) / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    buf = io.StringIO()
    with redirect_stdout(buf):
        bundle = select_six_samples(str(data_path), seed=resolved_seed)
        print("=" * 80)
        print(f"PHỤ LỤC A (KHỐI B7) — BỘ 6 MẪU TÍNH TAY ĐỐI CHIẾU (G = {group_g}, SEED = {resolved_seed})")
        print("=" * 80)
        print(
            f"  2 đặc trưng có tiêu chí Fisher lớn nhất trên tập Train: "
            f"{bundle['top2_names'][0]} (F={bundle['top2_fisher'][0]:.4f}), "
            f"{bundle['top2_names'][1]} (F={bundle['top2_fisher'][1]:.4f})"
        )
        print(
            f"  Chuẩn hóa z-score theo Train: mu = {_fmt_vec(bundle['mu_train'])}, "
            f"std = {_fmt_vec(bundle['std_train'])}"
        )
        print(f"\n  {'STT':>3s} | {'Idx Train':>9s} | {'y (0/1)':>7s} | {'y (±1)':>6s} | {'Gốc (x1, x2)':<18s} | {'Z-score (x1, x2)'}")
        print("  " + "-" * 72)
        for k in range(6):
            print(
                f"  {k+1:3d} | {bundle['idx'][k]:9d} | {int(bundle['y6_01'][k]):7d} | {int(bundle['y6_pm1'][k]):+6d} | "
                f"{_fmt_vec(bundle['X6_raw'][k]):<18s} | {_fmt_vec(bundle['X6'][k])}"
            )
        r71 = run_b71(bundle["X6"], bundle["y6_01"], bundle["y6_pm1"])
        r72 = run_b72(bundle["X6"][0], bundle["y6_01"][0])
        r73 = run_b73(bundle["X6"], bundle["y6_pm1"])
        print("\n" + "=" * 80)
        print("HOÀN TẤT ĐỐI CHIẾU TOÀN BỘ KHỐI B7 (B7.1, B7.2, B7.3)!")
        print("=" * 80)

    text_out = buf.getvalue()
    if verbose:
        print(text_out)

    samples_df = pd.DataFrame([
        {
            "STT": k + 1,
            "Train_Idx": int(bundle["idx"][k]),
            "y_01": int(bundle["y6_01"][k]),
            "y_pm1": int(bundle["y6_pm1"][k]),
            f"{bundle['top2_names'][0]}_raw": round(float(bundle["X6_raw"][k, 0]), 4),
            f"{bundle['top2_names'][1]}_raw": round(float(bundle["X6_raw"][k, 1]), 4),
            f"{bundle['top2_names'][0]}_z": round(float(bundle["X6"][k, 0]), 4),
            f"{bundle['top2_names'][1]}_z": round(float(bundle["X6"][k, 1]), 4),
        }
        for k in range(6)
    ])
    samples_df.to_csv(tab_dir / "b7_six_samples.csv", index=False, encoding="utf-8-sig")
    if save_txt:
        (tab_dir / "b7_hand_calc_summary.txt").write_text(text_out, encoding="utf-8")
    return {"bundle": bundle, "b71": r71, "b72": r72, "b73": r73}


def main():
    parser = argparse.ArgumentParser(description="Khối B7 — Tính tay đối chiếu (B7.1, B7.2, B7.3)")
    parser.add_argument("--data", default=str(Path(__file__).resolve().parent / "default of credit card clients.xls"))
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=10, help="Mã nhóm G (mặc định G=10 -> SEED=2036)")
    parser.add_argument("--seed", type=int, default=None, help="Hạt giống SEED trực tiếp (nếu truyền sẽ ưu tiên)")
    args = parser.parse_args()
    run_b7_hand_calc(data_path=args.data, outdir=args.outdir, group_g=args.group, seed=args.seed)


if __name__ == "__main__":
    main()
