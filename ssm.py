"""R2 - Sorting Smoothing Method (SSM) theo Yeh & Lien (2009).

Ý tưởng: sắp xếp các dự báo PD tăng dần, làm trơn nhãn Y bằng trung bình trượt
cửa sổ ``2n+1`` để thu được xác suất thực nghiệm ``P_i`` ổn định hơn, rồi kiểm
tra mức hiệu chỉnh bằng hồi quy ``P_i = A + B * PD_i``.

Quy ước nhãn: ``Y = 1`` là vỡ nợ (bad), ``Y = 0`` là không vỡ nợ (good).
Toàn bộ đánh giá dùng PD và Y trên Test; không fit thêm bất kỳ tham số nào trên
Test (SSM chỉ là thống kê mô tả/hiệu chỉnh, không dùng để chọn mô hình).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

SEED_BASE: int = 2026


# ---------------------------------------------------------------------------
# Dataclass kết quả
# ---------------------------------------------------------------------------


@dataclass
class SSMResult:
    """Kết quả làm trơn SSM trên dãy đã sắp xếp theo PD."""

    n: int
    order: np.ndarray          # chỉ số sắp xếp theo (PD, Y) để bất biến hoán vị
    pd_sorted: np.ndarray
    y_sorted: np.ndarray
    pd_centers: np.ndarray     # PD tại tâm cửa sổ, dài N - 2n
    p_smoothed: np.ndarray     # P_i tại tâm cửa sổ, dài N - 2n
    p_full: np.ndarray         # P_i đầy đủ, NaN ở 2n mẫu bị bỏ


@dataclass
class LinearFit:
    """Kết quả hồi quy bình phương tối thiểu tự viết."""

    A: float
    B: float
    r2: float
    y_hat: np.ndarray
    ss_res: float
    ss_tot: float
    warning: str = ""


@dataclass
class SSMMetrics:
    """Tổng hợp SSM + hồi quy + Brier + reliability cho một mô hình."""

    model_name: str
    n: int
    n_samples: int
    n_points: int
    A: float
    B: float
    r2: float
    brier_pd: float
    brier_smoothed: float
    warning: str
    ssm: SSMResult
    fit: LinearFit
    reliability: pd.DataFrame


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------


def _validate_pd_y(
    pd_values: Iterable[float],
    y_values: Iterable[int],
    n: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chuẩn hoá và kiểm tra PD/Y; báo lỗi rõ ràng nếu dữ liệu không hợp lệ."""
    pd_arr = np.asarray(pd_values, dtype=float).ravel()
    y_arr = np.asarray(y_values).ravel()

    if pd_arr.size != y_arr.size:
        raise ValueError(
            f"PD và Y phải cùng độ dài: nhận {pd_arr.size} và {y_arr.size}"
        )
    if pd_arr.size == 0:
        raise ValueError("PD/Y rỗng: cần ít nhất một mẫu")
    if not np.all(np.isfinite(pd_arr)):
        raise ValueError("PD chứa NaN hoặc inf")
    if np.any(pd_arr < 0.0) or np.any(pd_arr > 1.0):
        raise ValueError("PD phải nằm trong [0, 1]")
    if not np.all(np.isin(y_arr, [0, 1])):
        raise ValueError("Y chỉ được nhận giá trị 0 hoặc 1")

    if n is not None:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
            raise ValueError("n phải là số nguyên >= 0")
        if pd_arr.size < 2 * int(n) + 1:
            raise ValueError(
                f"Cần N >= 2n+1 = {2 * int(n) + 1} mẫu, nhưng chỉ có {pd_arr.size}"
            )
    return pd_arr, y_arr.astype(int)


# ---------------------------------------------------------------------------
# SSM và hồi quy
# ---------------------------------------------------------------------------


def sorting_smoothing(
    pd_values: Iterable[float],
    y_values: Iterable[int],
    n: int = 50,
) -> SSMResult:
    """Sorting Smoothing Method với cửa sổ trượt ``2n+1``, tính bằng cumsum O(N).

    Dữ liệu được sắp theo PD tăng dần; khi PD trùng nhau, dùng Y làm khóa phụ
    để kết quả bất biến với hoán vị thứ tự đầu vào (tie-break ổn định).

    ``P_i = mean(Y[i-n : i+n])`` với ``i = n, ..., N-n-1``; do đó có đúng
    ``N - 2n`` điểm sau làm trơn.
    """
    pd_arr, y_arr = _validate_pd_y(pd_values, y_values, n=n)
    n = int(n)
    # lexsort: khóa cuối (PD) là khóa chính, Y là khóa phụ để order/y_sorted bất biến.
    # Để tránh rò rỉ nhãn Y vào thứ tự khi PD trùng nhau, thay Y trong từng nhóm
    # PD bằng nhau bằng trung bình nhóm trước khi trượt cửa sổ 2n+1.
    order = np.lexsort((y_arr, pd_arr))
    pd_sorted = pd_arr[order]
    y_sorted = y_arr[order]

    y_eff = y_sorted.astype(float).copy()
    if len(pd_sorted) > 1:
        change = np.flatnonzero(np.diff(pd_sorted) != 0) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(pd_sorted)]))
        for s, e in zip(starts, ends):
            if e - s > 1:
                y_eff[s:e] = float(np.mean(y_sorted[s:e]))

    cumsum = np.concatenate(([0.0], np.cumsum(y_eff, dtype=float)))
    centers = np.arange(n, len(y_sorted) - n, dtype=int)
    p_smoothed = (
        cumsum[centers + n + 1] - cumsum[centers - n]
    ) / float(2 * n + 1)

    p_full = np.full(len(y_sorted), np.nan, dtype=float)
    p_full[centers] = p_smoothed

    return SSMResult(
        n=n,
        order=order,
        pd_sorted=pd_sorted,
        y_sorted=y_sorted,
        pd_centers=pd_sorted[centers],
        p_smoothed=p_smoothed,
        p_full=p_full,
    )


def linear_regression_manual(
    x_values: Iterable[float],
    y_values: Iterable[float],
) -> LinearFit:
    """Hồi quy ``y = A + B x`` bằng bình phương tối thiểu tự viết (NumPy).

    Trả về A, B, R² và cảnh báo nếu ``x`` hằng số hoặc ``y`` hằng số.
    """
    x = np.asarray(x_values, dtype=float).ravel()
    y = np.asarray(y_values, dtype=float).ravel()
    if x.size != y.size:
        raise ValueError("x và y phải cùng độ dài")
    if x.size == 0:
        raise ValueError("x/y rỗng: không thể hồi quy")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x/y chứa NaN hoặc inf")

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    sxx = float(np.sum((x - x_mean) ** 2))
    sxy = float(np.sum((x - x_mean) * (y - y_mean)))

    # Sxx tính bằng số thực có thể còn ~1e-30 do sai số làm tròn khi x hằng số;
    # so với thang đo để nhận diện đúng trường hợp suy biến.
    x_scale = max(1.0, abs(x_mean), float(np.max(np.abs(x))))
    tol_sxx = np.finfo(float).eps * x.size * x_scale**2

    warnings: List[str] = []
    if sxx <= tol_sxx:
        B = 0.0
        A = y_mean
        warnings.append("x hằng số: B = 0, A = mean(y)")
    else:
        B = sxy / sxx
        A = y_mean - B * x_mean

    y_hat = A + B * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    y_scale = max(1.0, abs(y_mean), float(np.max(np.abs(y))))
    tol_ss_tot = np.finfo(float).eps * y.size * y_scale**2
    if ss_tot <= tol_ss_tot:
        r2 = 0.0
        warnings.append("y hằng số (Y toàn 0 hoặc toàn 1): R² không xác định, gán 0")
    else:
        r2 = 1.0 - ss_res / ss_tot

    return LinearFit(
        A=float(A),
        B=float(B),
        r2=float(r2),
        y_hat=y_hat,
        ss_res=ss_res,
        ss_tot=ss_tot,
        warning="; ".join(warnings),
    )


def brier_score(
    pd_values: Iterable[float],
    y_values: Iterable[int],
) -> float:
    """Brier score = mean((PD - Y)^2); càng thấp càng tốt."""
    pd_arr, y_arr = _validate_pd_y(pd_values, y_values)
    return float(np.mean((pd_arr - y_arr.astype(float)) ** 2))


# ---------------------------------------------------------------------------
# Reliability diagram
# ---------------------------------------------------------------------------


def quantile_reliability(
    pd_values: Iterable[float],
    y_values: Iterable[int],
    n_bins: int = 10,
) -> pd.DataFrame:
    """Chia PD thành các bin phân vị và tính mean(PD), mean(Y) từng bin."""
    pd_arr, y_arr = _validate_pd_y(pd_values, y_values)
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 1:
        raise ValueError("n_bins phải là số nguyên >= 1")
    n_bins = int(n_bins)

    unique_vals = np.unique(pd_arr)
    if unique_vals.size <= 1:
        bin_ids = np.zeros(len(pd_arr), dtype=int)
    elif unique_vals.size <= n_bins:
        midpoints = 0.5 * (unique_vals[:-1] + unique_vals[1:])
        bin_ids = np.digitize(pd_arr, midpoints)
    else:
        probs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(pd_arr, probs))
        internal_edges = edges[1:-1]
        bin_ids = np.digitize(pd_arr, internal_edges)

    rows: List[Dict[str, object]] = []
    for bin_id in np.unique(bin_ids):
        mask = bin_ids == bin_id
        rows.append(
            {
                "bin": int(bin_id),
                "count": int(mask.sum()),
                "mean_pd": float(np.mean(pd_arr[mask])),
                "mean_y": float(np.mean(y_arr[mask])),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tổng hợp đánh giá
# ---------------------------------------------------------------------------


def evaluate_pd(
    pd_values: Iterable[float],
    y_values: Iterable[int],
    n: int = 50,
    n_bins: int = 10,
    model_name: str = "model",
) -> SSMMetrics:
    """Chạy SSM, hồi quy, Brier và reliability cho một vector PD trên Test."""
    pd_arr, y_arr = _validate_pd_y(pd_values, y_values, n=n)
    ssm_result = sorting_smoothing(pd_arr, y_arr, n=n)
    fit = linear_regression_manual(ssm_result.pd_centers, ssm_result.p_smoothed)

    brier_pd = brier_score(pd_arr, y_arr)
    # Brier của P_i so với nhãn tại tâm cửa sổ (chẩn đoán thêm).
    center_y = ssm_result.y_sorted[ssm_result.n : len(y_arr) - ssm_result.n]
    brier_smoothed = brier_score(ssm_result.p_smoothed, center_y)

    reliability = quantile_reliability(pd_arr, y_arr, n_bins=n_bins)
    warning = fit.warning
    if len(np.unique(y_arr)) == 1:
        warning = (warning + "; " if warning else "") + (
            "Y toàn 0 hoặc toàn 1: kết quả hiệu chỉnh không có ý nghĩa thống kê"
        )

    return SSMMetrics(
        model_name=model_name,
        n=int(n),
        n_samples=int(len(pd_arr)),
        n_points=int(len(ssm_result.p_smoothed)),
        A=fit.A,
        B=fit.B,
        r2=fit.r2,
        brier_pd=brier_pd,
        brier_smoothed=brier_smoothed,
        warning=warning,
        ssm=ssm_result,
        fit=fit,
        reliability=reliability,
    )


# ---------------------------------------------------------------------------
# Vẽ hình
# ---------------------------------------------------------------------------


def plot_ssm(metrics: SSMMetrics, path: str | Path) -> None:
    """Vẽ scatter (PD, P_i) + hồi quy + y=x và reliability diagram."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    ax.scatter(
        metrics.ssm.pd_centers,
        metrics.ssm.p_smoothed,
        s=8,
        alpha=0.30,
        color="#1f77b4",
        label="Điểm làm trơn",
    )
    grid = np.linspace(0.0, 1.0, 100)
    ax.plot(
        grid,
        metrics.fit.A + metrics.fit.B * grid,
        color="#d62728",
        linewidth=2.0,
        label=f"Hồi quy: A={metrics.fit.A:.3f}, B={metrics.fit.B:.3f}, R²={metrics.r2:.3f}",
    )
    ax.plot(grid, grid, "k--", linewidth=1.0, label="y = x")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("PD dự báo")
    ax.set_ylabel("P_i (trung bình trượt Y)")
    ax.set_title(f"SSM - {metrics.model_name}")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    rel = metrics.reliability
    ax2.plot(rel["mean_pd"], rel["mean_y"], "o-", color="#2ca02c", label="Reliability")
    ax2.plot(grid, grid, "k--", linewidth=1.0, label="Hiệu chỉnh hoàn hảo")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("Mean PD trong bin")
    ax2.set_ylabel("Tỷ lệ Y = 1 thực tế")
    ax2.set_title(f"Reliability - {metrics.model_name} ({len(rel)} bins)")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Nhận xét tự động
# ---------------------------------------------------------------------------


def build_comments(metrics_list: Sequence[SSMMetrics]) -> List[str]:
    """Sinh 2-3 câu nhận xét dựa trên R², A, B và Brier so với bài gốc."""
    comments: List[str] = []
    for m in metrics_list:
        close = (
            m.r2 > 0.95
            and abs(m.A) < 0.02
            and abs(m.B - 1.0) < 0.05
        )
        verdict = "rất gần" if close else "chưa đạt"
        comments.append(
            f"{m.model_name}: R²={m.r2:.4f}, A={m.A:.4f}, B={m.B:.4f}, "
            f"Brier={m.brier_pd:.4f} — {verdict} bài gốc (R²≈0.965, A≈0, B≈1)."
        )

    if len(metrics_list) >= 2:
        best_r2 = max(metrics_list, key=lambda m: m.r2)
        best_brier = min(metrics_list, key=lambda m: m.brier_pd)
        comments.append(
            f"So sánh: {best_r2.model_name} có R² cao nhất ({best_r2.r2:.4f}); "
            f"{best_brier.model_name} có Brier thấp nhất ({best_brier.brier_pd:.4f})."
        )

    if metrics_list:
        comments.append(
            "Lưu ý: R² của SSM đo mức hiệu chỉnh/đơn điệu của PD, không thay thế "
            "AUC; Brier càng thấp và B càng gần 1 thì PD càng đáng tin."
        )
    return comments


# ---------------------------------------------------------------------------
# Pipeline Logistic + MLP
# ---------------------------------------------------------------------------


def _resolve_seed(group_g: int, seed: int | None) -> Tuple[int, int]:
    """Trả về (seed dùng cho mô hình, group_g dùng cho data_prep)."""
    if seed is None:
        return SEED_BASE + int(group_g), int(group_g)
    seed_used = int(seed)
    group_for_data = seed_used - SEED_BASE
    if group_for_data < 0:
        raise ValueError("--seed phải >= 2026 để tương thích SEED = 2026 + G")
    return seed_used, group_for_data


def run_r2_ssm(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    n: int = 50,
    n_bins: int = 10,
    logistic_epochs: int = 2000,
    logistic_lr: float = 0.1,
    logistic_alpha: float = 1e-4,
    mlp_layers: Sequence[int] | None = None,
    mlp_epochs: int = 50,
    mlp_eta: float = 0.1,
    mlp_batch: int = 64,
    mlp_lam: float = 1e-3,
    verbose: bool = True,
    save_txt: bool = True,
) -> Dict[str, object]:
    """Huấn luyện Logistic + MLP, chấm Test một lần và chạy SSM cho cả hai."""
    from data_prep import load_and_clean_data
    from mlp import d_relu, predict_mlp_proba, relu, train_mlp
    from optim_linear import predict_proba_linear, train_logistic_regression

    seed_used, group_for_data = _resolve_seed(group_g, seed)
    outdir = Path(outdir)
    tables_dir = outdir / "tables"
    figures_dir = outdir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_tr, X_val, X_te, y_tr, y_val, y_te = load_and_clean_data(
        str(data_path), group_g=group_for_data
    )

    # Logistic
    logistic_res = train_logistic_regression(
        X_tr,
        y_tr,
        X_val,
        y_val,
        method="momentum",
        lr=logistic_lr,
        alpha=logistic_alpha,
        epochs=logistic_epochs,
        seed=seed_used,
    )
    pd_logistic = predict_proba_linear(X_te, logistic_res["w"], logistic_res["b"])

    # MLP
    layers = list(mlp_layers) if mlp_layers is not None else [X_tr.shape[1], 16, 8, 1]
    mlp_params, _ = train_mlp(
        X_tr,
        y_tr,
        layers,
        act=relu,
        d_act=d_relu,
        method="he",
        eta=mlp_eta,
        epochs=mlp_epochs,
        batch_size=mlp_batch,
        lam=mlp_lam,
        seed=seed_used,
    )
    pd_mlp = predict_mlp_proba(X_te, mlp_params, act=relu)

    # Test chỉ được dùng một lần để chấm điểm/hiệu chỉnh.
    metrics_logistic = evaluate_pd(
        pd_logistic, y_te, n=n, n_bins=n_bins, model_name="Logistic"
    )
    metrics_mlp = evaluate_pd(pd_mlp, y_te, n=n, n_bins=n_bins, model_name="MLP")
    metrics_list = [metrics_logistic, metrics_mlp]
    comments = build_comments(metrics_list)

    # Bảng tổng hợp
    summary = pd.DataFrame(
        [
            {
                "model": m.model_name,
                "n": m.n,
                "N": m.n_samples,
                "n_points": m.n_points,
                "A": m.A,
                "B": m.B,
                "R2": m.r2,
                "Brier_PD": m.brier_pd,
                "Brier_smoothed": m.brier_smoothed,
                "warning": m.warning,
            }
            for m in metrics_list
        ]
    )
    summary.to_csv(tables_dir / "r2_ssm.csv", index=False, encoding="utf-8-sig")

    reliability_rows: List[Dict[str, object]] = []
    for m in metrics_list:
        for _, row in m.reliability.iterrows():
            reliability_rows.append(
                {
                    "model": m.model_name,
                    "bin": int(row["bin"]),
                    "count": int(row["count"]),
                    "mean_pd": float(row["mean_pd"]),
                    "mean_y": float(row["mean_y"]),
                }
            )
    pd.DataFrame(reliability_rows).to_csv(
        tables_dir / "r2_reliability.csv", index=False, encoding="utf-8-sig"
    )
    if save_txt:
        (tables_dir / "r2_comments.txt").write_text(
            "\n".join(comments) + "\n", encoding="utf-8"
        )

    plot_ssm(metrics_logistic, figures_dir / "r2_ssm_logistic.png")
    plot_ssm(metrics_mlp, figures_dir / "r2_ssm_mlp.png")

    if verbose:
        print("\n=== R2 - SORTING SMOOTHING METHOD ===")
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        print("\nNhận xét:")
        for line in comments:
            print(f"- {line}")
        print(f"\nĐã lưu bảng vào {tables_dir} và hình vào {figures_dir}")

    return {
        "logistic": metrics_logistic,
        "mlp": metrics_mlp,
        "comments": comments,
        "summary": summary,
        "pd_test": {"logistic": pd_logistic, "mlp": pd_mlp},
        "y_test": y_te,
        "seed": seed_used,
        "group_for_data": group_for_data,
    }


def main() -> None:
    """CLI: ``python ssm.py --data ... --outdir . --group 1``."""
    parser = argparse.ArgumentParser(description="R2 - Sorting Smoothing Method (Yeh & Lien 2009)")
    parser.add_argument("--data", default="default of credit card clients.xls")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=10, help="G để SEED = 2026 + G")
    parser.add_argument("--seed", type=int, default=None, help="SEED trực tiếp (>=2026)")
    parser.add_argument("--n", type=int, default=50, help="Bán kính cửa sổ SSM")
    parser.add_argument("--bins", type=int, default=10, help="Số bin reliability")
    parser.add_argument("--logistic-epochs", type=int, default=2000)
    parser.add_argument("--logistic-lr", type=float, default=0.1)
    parser.add_argument("--logistic-alpha", type=float, default=1e-4)
    parser.add_argument("--mlp-epochs", type=int, default=50)
    parser.add_argument("--mlp-eta", type=float, default=0.1)
    parser.add_argument("--mlp-batch", type=int, default=64)
    parser.add_argument("--mlp-lam", type=float, default=1e-3)
    args = parser.parse_args()

    run_r2_ssm(
        data_path=args.data,
        outdir=args.outdir,
        group_g=args.group,
        seed=args.seed,
        n=args.n,
        n_bins=args.bins,
        logistic_epochs=args.logistic_epochs,
        logistic_lr=args.logistic_lr,
        logistic_alpha=args.logistic_alpha,
        mlp_epochs=args.mlp_epochs,
        mlp_eta=args.mlp_eta,
        mlp_batch=args.mlp_batch,
        mlp_lam=args.mlp_lam,
    )


if __name__ == "__main__":
    main()
