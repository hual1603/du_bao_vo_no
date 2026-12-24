"""R3 - Chính sách chi phí (cost-sensitive policy) cho dự báo vỡ nợ.

Bài toán: với mỗi khách hàng, mô hình cho xác suất vỡ nợ ``PD``.  Nếu
``PD >= tau`` ta can thiệp (từ chối/giảm hạn mức), ngược lại bỏ qua.

Chi phí: ``Cost = C_FN * FN + C_FP * FP`` với ``C_FN = 5`` (bỏ sót một
khách vỡ nợ) và ``C_FP = 1`` (can thiệp nhầm một khách tốt).

Ngưỡng lý thuyết khi PD được hiệu chỉnh hoàn hảo:
``tau* = C_FP / (C_FP + C_FN) = 1/6``.

Quy tắc chống rò rỉ: ngưỡng ``tau_emp`` **chỉ** được chọn trên Val bằng
``select_threshold_on_val``.  Test chỉ được dùng một lần để báo cáo chi phí.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

SEED_BASE: int = 2026
C_FN_DEFAULT: float = 5.0
C_FP_DEFAULT: float = 1.0


# ---------------------------------------------------------------------------
# Kết quả
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CostMetrics:
    """Chi phí và các chỉ số phân loại tại một ngưỡng."""

    tau: float
    n: int
    n_bad: int
    n_good: int
    cost: float
    cost_per_customer: float
    fn: int
    fp: int
    tp: int
    tn: int
    precision: float
    recall: float
    intervention_rate: float
    miss_rate: float


@dataclass(frozen=True)
class ThresholdSelection:
    """Kết quả quét ngưỡng trên Val."""

    tau: float
    min_cost: float
    grid: np.ndarray
    costs: np.ndarray


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------


def _validate_pd_y(
    pd_values: Sequence[float] | np.ndarray,
    y_values: Sequence[int] | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chuẩn hoá và kiểm tra PD/Y; raise ValueError rõ ràng nếu sai."""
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
        raise ValueError("Y chỉ được nhận giá trị 0 (good) hoặc 1 (bad)")
    return pd_arr, y_arr.astype(int)


def _validate_costs(c_fp: float, c_fn: float) -> Tuple[float, float]:
    """Kiểm tra trọng số chi phí không âm và không cùng bằng 0."""
    c_fp = float(c_fp)
    c_fn = float(c_fn)
    if not np.isfinite(c_fp) or not np.isfinite(c_fn):
        raise ValueError("C_FP và C_FN phải hữu hạn")
    if c_fp < 0.0 or c_fn < 0.0:
        raise ValueError("C_FP và C_FN phải >= 0")
    if c_fp + c_fn <= 0.0:
        raise ValueError("C_FP + C_FN phải > 0")
    return c_fp, c_fn


def _validate_tau(tau: float) -> float:
    """Kiểm tra ngưỡng nằm trong [0, 1]."""
    tau = float(tau)
    if not np.isfinite(tau) or tau < 0.0 or tau > 1.0:
        raise ValueError("tau phải nằm trong [0, 1]")
    return tau


# ---------------------------------------------------------------------------
# Ngưỡng lý thuyết và lưới
# ---------------------------------------------------------------------------


def theoretical_threshold(
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
) -> float:
    """Ngưỡng tối ưu lý thuyết ``tau* = C_FP / (C_FP + C_FN)``.

    Với PD hiệu chỉnh hoàn hảo, can thiệp khi ``PD >= tau*`` tối thiểu hoá
    chi phí kỳ vọng ``C_FP*(1-p)`` (can thiệp) so với ``C_FN*p`` (bỏ qua).
    """
    c_fp, c_fn = _validate_costs(c_fp, c_fn)
    return c_fp / (c_fp + c_fn)


def default_tau_grid(
    start: float = 0.01,
    stop: float = 0.99,
    step: float = 0.005,
) -> np.ndarray:
    """Lưới ngưỡng mặc định ``[0.01, 0.99]`` bước ``0.005`` (197 điểm)."""
    if step <= 0.0:
        raise ValueError("step phải > 0")
    if stop < start:
        raise ValueError("stop phải >= start")
    count = int(round((stop - start) / step)) + 1
    grid = np.round(start + step * np.arange(count, dtype=float), 10)
    return grid[(grid >= start - 1e-12) & (grid <= stop + 1e-12)]


# ---------------------------------------------------------------------------
# Chi phí tại một ngưỡng
# ---------------------------------------------------------------------------


def evaluate_policy(
    y_values: Sequence[int] | np.ndarray,
    pd_values: Sequence[float] | np.ndarray,
    tau: float,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
) -> CostMetrics:
    """Tính chi phí và chỉ số phân loại khi can thiệp nếu ``PD >= tau``.

    Quy ước: ``FN`` = khách vỡ nợ (Y=1) nhưng không bị can thiệp;
    ``FP`` = khách tốt (Y=0) nhưng bị can thiệp.
    """
    pd_arr, y_arr = _validate_pd_y(pd_values, y_values)
    c_fp, c_fn = _validate_costs(c_fp, c_fn)
    tau = _validate_tau(tau)

    pred_bad = pd_arr >= tau
    actual_bad = y_arr == 1

    tp = int(np.sum(pred_bad & actual_bad))
    fp = int(np.sum(pred_bad & ~actual_bad))
    fn = int(np.sum(~pred_bad & actual_bad))
    tn = int(np.sum(~pred_bad & ~actual_bad))

    n = int(pd_arr.size)
    n_bad = int(actual_bad.sum())
    n_good = n - n_bad
    cost = float(c_fn * fn + c_fp * fp)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    intervention_rate = float((tp + fp) / n)
    miss_rate = float(fn / n_bad) if n_bad > 0 else 0.0

    return CostMetrics(
        tau=tau,
        n=n,
        n_bad=n_bad,
        n_good=n_good,
        cost=cost,
        cost_per_customer=cost / n,
        fn=fn,
        fp=fp,
        tp=tp,
        tn=tn,
        precision=precision,
        recall=recall,
        intervention_rate=intervention_rate,
        miss_rate=miss_rate,
    )


def baseline_metrics(
    y_values: Sequence[int] | np.ndarray,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
    policy: str = "none",
) -> CostMetrics:
    """Chi phí baseline: ``none`` (không can thiệp) hoặc ``all`` (can thiệp tất cả)."""
    _, y_arr = _validate_pd_y(np.zeros(len(np.asarray(y_values).ravel())), y_values)
    c_fp, c_fn = _validate_costs(c_fp, c_fn)
    n = int(y_arr.size)
    n_bad = int((y_arr == 1).sum())
    n_good = n - n_bad

    if policy == "none":
        tp, fp, fn, tn = 0, 0, n_bad, n_good
        tau = 1.0
    elif policy == "all":
        tp, fp, fn, tn = n_bad, n_good, 0, 0
        tau = 0.0
    else:
        raise ValueError("policy chỉ nhận 'none' hoặc 'all'")

    cost = float(c_fn * fn + c_fp * fp)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return CostMetrics(
        tau=tau,
        n=n,
        n_bad=n_bad,
        n_good=n_good,
        cost=cost,
        cost_per_customer=cost / n,
        fn=fn,
        fp=fp,
        tp=tp,
        tn=tn,
        precision=precision,
        recall=recall,
        intervention_rate=float((tp + fp) / n),
        miss_rate=float(fn / n_bad) if n_bad > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# Quét ngưỡng trên Val (chống rò rỉ Test)
# ---------------------------------------------------------------------------


def _cost_curve_sorted(
    pd_sorted: np.ndarray,
    cum_bad: np.ndarray,
    taus: np.ndarray,
    n: int,
    n_bad: int,
    c_fp: float,
    c_fn: float,
) -> np.ndarray:
    """Tính nhanh chi phí trên lưới ngưỡng nhờ dữ liệu đã sắp theo PD.

    Với mỗi ``tau``: ``idx = #(PD < tau)``; ``FN = #bad(PD < tau)``;
    ``TP = n_bad - FN``; ``#can thiệp = n - idx``; ``FP = #can thiệp - TP``.
    """
    idx = np.searchsorted(pd_sorted, taus, side="left")
    fn = cum_bad[idx]
    tp = n_bad - fn
    intervened = n - idx
    fp = intervened - tp
    return c_fn * fn + c_fp * fp


def select_threshold_on_val(
    y_val: Sequence[int] | np.ndarray,
    pd_val: Sequence[float] | np.ndarray,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
    taus: Sequence[float] | np.ndarray | None = None,
) -> ThresholdSelection:
    """Chọn ``tau_emp`` tối thiểu hoá ``C_FN*FN + C_FP*FP`` trên **Val**.

    Hàm chỉ nhận dữ liệu Val (không có tham số Test) để bảo đảm Test không
    tham gia chọn ngưỡng.  Khi nhiều ngưỡng đồng chi phí, chọn ngưỡng nhỏ
    nhất (can thiệp nhiều hơn) do ``argmin`` trả phần tử đầu tiên.

    Raises
    ------
    ValueError
        Nếu Val không có mẫu dương (không thể đánh giá FN).
    """
    pd_arr, y_arr = _validate_pd_y(pd_val, y_val)
    c_fp, c_fn = _validate_costs(c_fp, c_fn)
    if int((y_arr == 1).sum()) == 0:
        raise ValueError("Val không có mẫu dương (Y=1): không thể chọn ngưỡng")

    if taus is None:
        grid = default_tau_grid()
    else:
        grid = np.asarray(taus, dtype=float).ravel()
        if grid.size == 0:
            raise ValueError("Lưới ngưỡng rỗng")
        if not np.all(np.isfinite(grid)):
            raise ValueError("Lưới ngưỡng chứa NaN hoặc inf")
        if np.any(grid < 0.0) or np.any(grid > 1.0):
            raise ValueError("Lưới ngưỡng phải nằm trong [0, 1]")
        grid = np.sort(grid)

    order = np.argsort(pd_arr, kind="stable")
    pd_sorted = pd_arr[order]
    y_sorted = y_arr[order]
    cum_bad = np.concatenate(([0], np.cumsum(y_sorted, dtype=np.int64)))

    costs = _cost_curve_sorted(
        pd_sorted,
        cum_bad,
        grid,
        n=int(pd_arr.size),
        n_bad=int((y_arr == 1).sum()),
        c_fp=c_fp,
        c_fn=c_fn,
    )
    best = int(np.argmin(costs))
    return ThresholdSelection(
        tau=float(grid[best]),
        min_cost=float(costs[best]),
        grid=grid,
        costs=costs,
    )


# ---------------------------------------------------------------------------
# Đường cong chiến lược
# ---------------------------------------------------------------------------


def strategy_curve(
    y_values: Sequence[int] | np.ndarray,
    pd_values: Sequence[float] | np.ndarray,
    taus: Sequence[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Bảng đường cong chiến lược: tỉ lệ can thiệp và tỉ lệ bỏ sót theo tau.

    ``intervention_rate(tau) = #(PD >= tau)/N``;
    ``miss_rate(tau) = #(Y=1, PD < tau)/#(Y=1)``.
    """
    pd_arr, y_arr = _validate_pd_y(pd_values, y_values)
    n_bad = int((y_arr == 1).sum())
    if n_bad == 0:
        raise ValueError("Không có mẫu dương (Y=1): không xác định được miss rate")
    grid = default_tau_grid() if taus is None else np.asarray(taus, dtype=float).ravel()
    if grid.size == 0 or not np.all(np.isfinite(grid)):
        raise ValueError("Lưới ngưỡng không hợp lệ")
    if np.any(grid < 0.0) or np.any(grid > 1.0):
        raise ValueError("Lưới ngưỡng phải nằm trong [0, 1]")
    grid = np.sort(grid)

    order = np.argsort(pd_arr, kind="stable")
    pd_sorted = pd_arr[order]
    y_sorted = y_arr[order]
    cum_bad = np.concatenate(([0], np.cumsum(y_sorted, dtype=np.int64)))
    idx = np.searchsorted(pd_sorted, grid, side="left")
    fn = cum_bad[idx]
    intervention_rate = (pd_arr.size - idx) / float(pd_arr.size)
    miss_rate = fn / float(n_bad)

    return pd.DataFrame(
        {
            "tau": grid,
            "intervention_rate": intervention_rate,
            "miss_rate": miss_rate,
        }
    )


# ---------------------------------------------------------------------------
# Nhận xét và vẽ
# ---------------------------------------------------------------------------


def build_comments(
    results: Sequence[Dict[str, object]],
    tau_star: float,
    r2_summary: pd.DataFrame | None = None,
) -> List[str]:
    """Sinh 2-3 câu nhận xét giải thích vì sao ``tau_emp`` lệch ``tau*``.

    Mỗi phần tử ``results`` cần có ``model``, ``tau_emp``, ``cost_emp``,
    ``cost_star`` (chi phí Test tại tau*).  Nếu có bảng R2 (cột model, A, B)
    thì liên hệ trực tiếp với mức hiệu chỉnh xác suất.
    """
    comments: List[str] = []
    r2_lookup: Dict[str, Tuple[float, float]] = {}
    if r2_summary is not None and not r2_summary.empty:
        for _, row in r2_summary.iterrows():
            r2_lookup[str(row["model"])] = (float(row["A"]), float(row["B"]))

    for res in results:
        model = str(res["model"])
        tau_emp = float(res["tau_emp"])
        delta = tau_emp - tau_star
        direction = "cao hơn" if delta > 0 else ("thấp hơn" if delta < 0 else "bằng")
        comment = (
            f"{model}: tau_emp={tau_emp:.4f} lệch {delta:+.4f} so với tau*="
            f"{tau_star:.4f} ({direction}); chi phí Test {float(res['cost_emp']):.1f} "
            f"so với {float(res['cost_star']):.1f} tại tau*."
        )
        if model in r2_lookup:
            a_val, b_val = r2_lookup[model]
            if abs(b_val - 1.0) <= 0.05:
                why = (
                    f"R2 cho B={b_val:.3f}, A={a_val:+.4f}: hiệu chỉnh tốt "
                    "(|B-1|<=0.05) nên lệch nhỏ chủ yếu do mẫu hữu hạn và lưới 0.005."
                )
            elif b_val > 1.0:
                why = (
                    f"R2 cho B={b_val:.3f}>1, A={a_val:+.4f}: PD bị nén so với xác "
                    "suất thực, đường hiệu chỉnh lệch y=x nên ngưỡng tối ưu thực "
                    f"nghiệm dịch khỏi tau*={tau_star:.4f}."
                )
            else:
                why = (
                    f"R2 cho B={b_val:.3f}<1, A={a_val:+.4f}: PD giãn so với xác "
                    "suất thực, đường hiệu chỉnh lệch y=x nên ngưỡng tối ưu thực "
                    f"nghiệm dịch khỏi tau*={tau_star:.4f}."
                )
            comment = comment + " " + why
        comments.append(comment)

    comments.append(
        "Lưu ý: tau* = C_FP/(C_FP+C_FN) chỉ tối ưu khi PD hiệu chỉnh hoàn hảo; "
        f"sai lệch hiệu chỉnh (R2) và lưới 0.005 làm tau_emp lệch khỏi {tau_star:.4f}, "
        "nhưng ngưỡng vẫn chỉ được chọn trên Val."
    )
    return comments


def plot_strategy(
    curves: Dict[str, pd.DataFrame],
    test_metrics: Dict[str, Dict[str, CostMetrics]],
    selections: Dict[str, ThresholdSelection],
    val_y: np.ndarray,
    val_pd: Dict[str, np.ndarray],
    tau_star: float,
    path: str | Path,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
) -> None:
    """Vẽ đường cong chiến lược (trái) và chi phí theo tau trên Val (phải)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    ax = axes[0]
    colors = {"Logistic": "#1f77b4", "MLP": "#2ca02c"}

    for model, curve in curves.items():
        color = colors.get(model, None)
        ax.plot(
            curve["intervention_rate"],
            curve["miss_rate"],
            color=color,
            linewidth=1.8,
            label=f"{model} (Test)",
        )
        emp = test_metrics[model]["empirical"]
        star = test_metrics[model]["theoretical"]
        ax.scatter(
            [star.intervention_rate],
            [star.miss_rate],
            marker="o",
            s=70,
            facecolors="none",
            edgecolors=color,
            linewidths=1.6,
            label=f"{model} tại tau*",
        )
        ax.scatter(
            [emp.intervention_rate],
            [emp.miss_rate],
            marker="X",
            s=80,
            color=color,
            label=f"{model} tại tau_emp",
        )

    ax.set_xlabel("Tỉ lệ bị can thiệp")
    ax.set_ylabel("Tỉ lệ vỡ nợ bị bỏ sót")
    ax.set_title("Đường cong chiến lược trên Test")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")

    ax2 = axes[1]
    for model, selection in selections.items():
        color = colors.get(model, None)
        ax2.plot(
            selection.grid,
            selection.costs,
            color=color,
            linewidth=1.8,
            label=f"{model} - chi phí Val",
        )
        ax2.axvline(
            selection.tau,
            color=color,
            linestyle="--",
            linewidth=1.2,
            alpha=0.9,
        )
        ax2.scatter([selection.tau], [selection.min_cost], color=color, s=40, zorder=5)
    ax2.axvline(
        tau_star,
        color="black",
        linestyle=":",
        linewidth=1.8,
        label=f"tau* = {tau_star:.4f}",
    )
    ax2.set_xlabel("Ngưỡng tau")
    ax2.set_ylabel(f"Chi phí Val ({c_fn:.0f}*FN + {c_fp:.0f}*FP)")
    ax2.set_title("Chi phí theo tau (chọn trên Val)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pipeline đầy đủ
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


def run_r3_cost_policy(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
    logistic_epochs: int = 2000,
    logistic_lr: float = 0.1,
    logistic_alpha: float = 1e-4,
    mlp_layers: Sequence[int] | None = None,
    mlp_epochs: int = 50,
    mlp_eta: float = 0.1,
    mlp_batch: int = 64,
    mlp_lam: float = 1e-3,
    verbose: bool = True,
) -> Dict[str, object]:
    """Huấn luyện Logistic + MLP, chọn ngưỡng trên Val, báo cáo Test một lần."""
    from data_prep import load_and_clean_data
    from mlp import d_relu, predict_mlp_proba, relu, train_mlp
    from optim_linear import predict_proba_linear, train_logistic_regression

    seed_used, group_for_data = _resolve_seed(group_g, seed)
    c_fp, c_fn = _validate_costs(c_fp, c_fn)
    tau_star = theoretical_threshold(c_fp=c_fp, c_fn=c_fn)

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
    pd_val_logistic = predict_proba_linear(
        X_val, logistic_res["w"], logistic_res["b"]
    )
    pd_test_logistic = predict_proba_linear(
        X_te, logistic_res["w"], logistic_res["b"]
    )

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
    pd_val_mlp = predict_mlp_proba(X_val, mlp_params, act=relu)
    pd_test_mlp = predict_mlp_proba(X_te, mlp_params, act=relu)

    val_pd = {"Logistic": pd_val_logistic, "MLP": pd_val_mlp}
    test_pd = {"Logistic": pd_test_logistic, "MLP": pd_test_mlp}

    # Chọn ngưỡng CHỈ trên Val.
    selections: Dict[str, ThresholdSelection] = {}
    for model in val_pd:
        selections[model] = select_threshold_on_val(
            y_val, val_pd[model], c_fp=c_fp, c_fn=c_fn
        )

    # Test chỉ dùng một lần để báo cáo.
    test_metrics: Dict[str, Dict[str, CostMetrics]] = {}
    rows: List[Dict[str, object]] = []
    results: List[Dict[str, object]] = []

    for model in test_pd:
        tau_emp = selections[model].tau
        metrics = {
            "theoretical": evaluate_policy(
                y_te, test_pd[model], tau_star, c_fp=c_fp, c_fn=c_fn
            ),
            "empirical": evaluate_policy(
                y_te, test_pd[model], tau_emp, c_fp=c_fp, c_fn=c_fn
            ),
            "none": baseline_metrics(y_te, c_fp=c_fp, c_fn=c_fn, policy="none"),
            "all": baseline_metrics(y_te, c_fp=c_fp, c_fn=c_fn, policy="all"),
        }
        test_metrics[model] = metrics

        labels = {
            "theoretical": f"tau* = {tau_star:.4f}",
            "empirical": f"tau_emp = {tau_emp:.4f} (chọn trên Val)",
            "none": "baseline: không can thiệp",
            "all": "baseline: can thiệp tất cả",
        }
        for policy, m in metrics.items():
            rows.append(
                {
                    "model": model,
                    "policy": policy,
                    "tau": m.tau,
                    "n": m.n,
                    "n_bad": m.n_bad,
                    "n_good": m.n_good,
                    "cost": m.cost,
                    "cost_per_customer": m.cost_per_customer,
                    "FN": m.fn,
                    "FP": m.fp,
                    "TP": m.tp,
                    "TN": m.tn,
                    "precision": m.precision,
                    "recall": m.recall,
                    "intervention_rate": m.intervention_rate,
                    "miss_rate": m.miss_rate,
                    "note": labels[policy],
                }
            )
        results.append(
            {
                "model": model,
                "tau_emp": tau_emp,
                "cost_emp": metrics["empirical"].cost,
                "cost_star": metrics["theoretical"].cost,
                "cost_none": metrics["none"].cost,
                "cost_all": metrics["all"].cost,
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(tables_dir / "r3_cost.csv", index=False, encoding="utf-8-sig")

    # Đường cong chiến lược trên Test.
    curves = {
        model: strategy_curve(y_te, test_pd[model], taus=default_tau_grid())
        for model in test_pd
    }

    # Liên hệ R2 nếu có.
    r2_path = tables_dir / "r2_ssm.csv"
    r2_summary = pd.read_csv(r2_path) if r2_path.exists() else None
    comments = build_comments(results, tau_star=tau_star, r2_summary=r2_summary)
    (tables_dir / "r3_comments.txt").write_text(
        "\n".join(comments) + "\n", encoding="utf-8"
    )

    plot_strategy(
        curves=curves,
        test_metrics=test_metrics,
        selections=selections,
        val_y=y_val,
        val_pd=val_pd,
        tau_star=tau_star,
        path=figures_dir / "r3_strategy.png",
        c_fp=c_fp,
        c_fn=c_fn,
    )

    if verbose:
        print("\n=== R3 - COST-SENSITIVE POLICY ===")
        print(f"C_FN = {c_fn:g} | C_FP = {c_fp:g} | tau* = {tau_star:.6f}")
        display_cols = [
            "model",
            "policy",
            "tau",
            "cost",
            "cost_per_customer",
            "FN",
            "FP",
            "precision",
            "recall",
            "intervention_rate",
        ]
        print(
            summary[display_cols].to_string(
                index=False, float_format=lambda v: f"{v:.4f}"
            )
        )
        print("\nNhận xét:")
        for line in comments:
            print(f"- {line}")
        print(f"\nĐã lưu bảng vào {tables_dir} và hình vào {figures_dir}")

    return {
        "summary": summary,
        "selections": selections,
        "test_metrics": test_metrics,
        "curves": curves,
        "comments": comments,
        "tau_star": tau_star,
        "seed": seed_used,
        "group_for_data": group_for_data,
    }


def main() -> None:
    """CLI: ``python cost_policy.py --data ... --outdir . --group 1``."""
    parser = argparse.ArgumentParser(
        description="R3 - Cost-sensitive policy (C_FN=5, C_FP=1)"
    )
    parser.add_argument("--data", default="default of credit card clients.xls")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=10, help="G để SEED = 2026 + G")
    parser.add_argument("--seed", type=int, default=None, help="SEED trực tiếp (>=2026)")
    parser.add_argument("--c-fp", type=float, default=C_FP_DEFAULT)
    parser.add_argument("--c-fn", type=float, default=C_FN_DEFAULT)
    parser.add_argument("--logistic-epochs", type=int, default=2000)
    parser.add_argument("--logistic-lr", type=float, default=0.1)
    parser.add_argument("--logistic-alpha", type=float, default=1e-4)
    parser.add_argument("--mlp-epochs", type=int, default=50)
    parser.add_argument("--mlp-eta", type=float, default=0.1)
    parser.add_argument("--mlp-batch", type=int, default=64)
    parser.add_argument("--mlp-lam", type=float, default=1e-3)
    args = parser.parse_args()

    run_r3_cost_policy(
        data_path=args.data,
        outdir=args.outdir,
        group_g=args.group,
        seed=args.seed,
        c_fp=args.c_fp,
        c_fn=args.c_fn,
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
