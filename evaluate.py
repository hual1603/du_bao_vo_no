"""R1–R4 - Đánh giá Test tổng hợp cho bài toán dự báo vỡ nợ.

Nguyên tắc chống rò rỉ
----------------------
* Mọi phép fit (z-score, WoE, hệ số, ngưỡng) chỉ dùng Train/Val.
* Hàm ``run_final_eval`` là nơi **duy nhất** được đọc dữ liệu Test và
  chấm điểm Test; gọi lại lần thứ hai trong cùng tiến trình sẽ raise
  ``RuntimeError``.
* Các hàm còn lại là hàm thuần nhận mảng NumPy, không đọc file.

Nhãn nội bộ dùng ``Y = 1`` là vỡ nợ (bad), ``Y = 0`` là không vỡ nợ.
Các hàm metric chấp nhận cả nhãn ``{0, 1}`` và ``{-1, +1}``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

SEED_BASE: int = 2026
TARGET: str = "default payment next month"
C_FP_DEFAULT: float = 1.0
C_FN_DEFAULT: float = 5.0
EPS: float = 1e-15

#: Các đặc trưng do TV1 sinh thêm trong ``feature.engineer_features``.
ENGINEERED_FEATURES: Tuple[str, ...] = (
    "UTIL_1",
    "UTIL_AVG_6M",
    "UTIL_MAX_6M",
    "PAY_RATIO_1",
    "PAY_RATIO_2",
    "PAY_RATIO_3",
    "PAY_RATIO_4",
    "PAY_RATIO_5",
    "PAY_RATIO_AVG_5M",
    "TOTAL_DELAY_MONTHS",
    "MAX_DELAY_MONTHS",
    "CONSECUTIVE_DELAY_RECENT",
    "DEBT_TREND_6M",
    "DEBT_TREND_RATIO",
)

#: Trạng thái chống gọi run_final_eval lần hai.
_EVAL_STATE: Dict[str, bool] = {"consumed": False}


# ---------------------------------------------------------------------------
# Dataclass kết quả
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThresholdSelection:
    """Kết quả quét ngưỡng trên Val."""

    tau: float
    min_cost: float
    grid: np.ndarray
    costs: np.ndarray
    kind: str


@dataclass(frozen=True)
class BootstrapResult:
    """CI 95% percentile cho AUC bằng bootstrap phân tầng."""

    estimate: float
    mean: float
    ci_low: float
    ci_high: float
    n_boot: int
    samples: np.ndarray


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Bootstrap ghép cặp cho chênh lệch AUC giữa hai mô hình."""

    diff: float
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    n_boot: int
    samples: np.ndarray


@dataclass
class ModelArtifacts:
    """Một mô hình đã fit cùng điểm Train/Val/Test."""

    name: str
    kind: str  # "probability" hoặc "margin"
    score_fn: Callable[[pd.DataFrame], np.ndarray]
    train_score: np.ndarray
    val_score: np.ndarray
    feature_names: List[str] = field(default_factory=list)
    coef: np.ndarray | None = None
    tau: float = float("nan")
    test_score: np.ndarray | None = None
    val_auc: float = float("nan")
    train_auc: float = float("nan")
    test_auc: float = float("nan")


# ---------------------------------------------------------------------------
# Chuẩn hoá nhãn và kiểm tra đầu vào
# ---------------------------------------------------------------------------


def _to01(y_values: Iterable[int] | np.ndarray) -> np.ndarray:
    """Chuyển nhãn ``{0,1}`` hoặc ``{-1,+1}`` về mảng int ``{0,1}``."""
    y = np.asarray(y_values).ravel()
    if y.size == 0:
        raise ValueError("Nhãn rỗng")
    uniq = np.unique(y)
    if np.all(np.isin(uniq, [0, 1])):
        return y.astype(int)
    if np.all(np.isin(uniq, [-1, 1])):
        return (y > 0).astype(int)
    raise ValueError(f"Nhãn phải là {{0,1}} hoặc {{-1,+1}}, nhận {uniq}")


def _check_scores(y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Kiểm tra và trả về ``(y01, score)`` đã ravel."""
    y = _to01(y_true)
    s = np.asarray(y_score, dtype=float).ravel()
    if y.size != s.size:
        raise ValueError(f"y_true và y_score phải cùng độ dài: {y.size} != {s.size}")
    if y.size == 0:
        raise ValueError("Mảng rỗng: không thể tính metric")
    if not np.all(np.isfinite(s)):
        raise ValueError("y_score chứa NaN hoặc inf")
    return y, s


def _sigmoid(z: Iterable[float] | np.ndarray) -> np.ndarray:
    """Sigmoid ổn định số học."""
    z_arr = np.asarray(z, dtype=float)
    out = np.empty_like(z_arr, dtype=float)
    pos = z_arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


# ---------------------------------------------------------------------------
# AUC (Mann-Whitney theo hạng, xử lý ties), Gini, KS
# ---------------------------------------------------------------------------


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Hạng trung bình (1-based) cho mảng, xử lý ties bằng NumPy thuần."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        # Hạng i+1 .. j có trung bình = (i+1 + j) / 2
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def auc_score(y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float:
    """ROC-AUC theo công thức Mann-Whitney, có xử lý điểm trùng (ties).

    ``AUC = (sum rank(positive) - n_pos(n_pos+1)/2) / (n_pos * n_neg)``.
    Khi mọi điểm bằng nhau, AUC = 0.5 chính xác.
    """
    y, s = _check_scores(y_true, y_score)
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC cần cả hai lớp dương và âm")
    ranks = _average_ranks(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def gini_from_auc(auc: float) -> float:
    """Gini = 2 * AUC - 1."""
    return float(2.0 * float(auc) - 1.0)


def ks_statistic(y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float:
    """KS = max |ECDF(score | bad) - ECDF(score | good)|."""
    y, s = _check_scores(y_true, y_score)
    pos = np.sort(s[y == 1])
    neg = np.sort(s[y == 0])
    if pos.size == 0 or neg.size == 0:
        raise ValueError("KS cần cả hai lớp dương và âm")
    grid = np.unique(s)
    cdf_pos = np.searchsorted(pos, grid, side="right") / float(pos.size)
    cdf_neg = np.searchsorted(neg, grid, side="right") / float(neg.size)
    return float(np.max(np.abs(cdf_pos - cdf_neg)))


def roc_curve_points(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trả về ``(fpr, tpr)`` cho ROC, bắt đầu (0,0), kết thúc (1,1)."""
    y, s = _check_scores(y_true, y_score)
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC cần cả hai lớp dương và âm")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)

    # Chỉ lấy điểm cuối của mỗi nhóm score trùng nhau.
    last = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), y.size - 1]
    tpr = tps[last] / float(n_pos)
    fpr = fps[last] / float(n_neg)
    return np.r_[0.0, fpr], np.r_[0.0, tpr]


# ---------------------------------------------------------------------------
# Log-loss, Brier, precision/recall/F1 tại ngưỡng
# ---------------------------------------------------------------------------


def log_loss_score(y_true: Sequence[int] | np.ndarray, p_bad: Sequence[float] | np.ndarray) -> float:
    """Binary log-loss = -mean[y log p + (1-y) log(1-p)], clip p vào [eps,1-eps]."""
    y = _to01(y_true)
    p = np.asarray(p_bad, dtype=float).ravel()
    if y.size != p.size:
        raise ValueError("y_true và p_bad phải cùng độ dài")
    if y.size == 0:
        raise ValueError("Mảng rỗng")
    if not np.all(np.isfinite(p)):
        raise ValueError("p_bad chứa NaN hoặc inf")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("p_bad phải nằm trong [0, 1]")
    p = np.clip(p, EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1.0 - p)))


def brier_score(y_true: Sequence[int] | np.ndarray, p_bad: Sequence[float] | np.ndarray) -> float:
    """Brier = mean((p - y)^2)."""
    y = _to01(y_true)
    p = np.asarray(p_bad, dtype=float).ravel()
    if y.size != p.size:
        raise ValueError("y_true và p_bad phải cùng độ dài")
    if y.size == 0:
        raise ValueError("Mảng rỗng")
    if not np.all(np.isfinite(p)):
        raise ValueError("p_bad chứa NaN hoặc inf")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("p_bad phải nằm trong [0, 1]")
    return float(np.mean((p - y.astype(float)) ** 2))


def classification_metrics_at_threshold(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    tau: float,
) -> Dict[str, float]:
    """Các chỉ số phân loại khi can thiệp nếu ``score >= tau``.

    Trả về ``tp, fp, fn, tn, precision, recall, f1, accuracy,
    intervention_rate, miss_rate``. Chia cho 0 trả 0.0.
    """
    y, s = _check_scores(y_true, y_score)
    tau = float(tau)
    if not np.isfinite(tau) and not np.isinf(tau):
        raise ValueError("tau phải hữu hạn hoặc vô cực")
    pred_bad = s >= tau
    actual_bad = y == 1
    tp = int(np.sum(pred_bad & actual_bad))
    fp = int(np.sum(pred_bad & ~actual_bad))
    fn = int(np.sum(~pred_bad & actual_bad))
    tn = int(np.sum(~pred_bad & ~actual_bad))
    n = int(y.size)
    n_bad = int(actual_bad.sum())
    n_good = n - n_bad

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    accuracy = (tp + tn) / n if n > 0 else 0.0
    intervention_rate = (tp + fp) / n if n > 0 else 0.0
    miss_rate = fn / n_bad if n_bad > 0 else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "intervention_rate": float(intervention_rate),
        "miss_rate": float(miss_rate),
        "n": float(n),
        "n_bad": float(n_bad),
        "n_good": float(n_good),
    }


# ---------------------------------------------------------------------------
# Chọn ngưỡng trên Val (không nhận Test)
# ---------------------------------------------------------------------------


def _cost_curve_sorted(
    score_sorted: np.ndarray,
    cum_bad: np.ndarray,
    grid: np.ndarray,
    n: int,
    n_bad: int,
    c_fp: float,
    c_fn: float,
) -> np.ndarray:
    """Chi phí ``c_fn*FN + c_fp*FP`` trên lưới ngưỡng nhờ mảng đã sắp."""
    idx = np.searchsorted(score_sorted, grid, side="left")
    fn = cum_bad[idx]
    tp = n_bad - fn
    intervened = n - idx
    fp = intervened - tp
    return c_fn * fn + c_fp * fp


def select_threshold_on_val(
    y_val: Sequence[int] | np.ndarray,
    score_val: Sequence[float] | np.ndarray,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
    kind: str = "auto",
) -> ThresholdSelection:
    """Chọn ``tau`` tối thiểu hoá ``C_FN*FN + C_FP*FP`` **chỉ trên Val**.

    ``kind='probability'`` dùng lưới ``[0,1]`` bước 0.005; ``kind='margin'``
    dùng các giá trị score quan sát cùng hai biên ``nextafter`` để bao cả
    trường hợp can thiệp tất cả / không can thiệp. Hàm không có tham số Test.
    """
    y, s = _check_scores(y_val, score_val)
    c_fp = float(c_fp)
    c_fn = float(c_fn)
    if not np.isfinite(c_fp) or not np.isfinite(c_fn):
        raise ValueError("C_FP và C_FN phải hữu hạn")
    if c_fp < 0.0 or c_fn < 0.0 or c_fp + c_fn <= 0.0:
        raise ValueError("C_FP, C_FN phải >= 0 và C_FP + C_FN > 0")
    if int(np.sum(y == 1)) == 0 or int(np.sum(y == 0)) == 0:
        raise ValueError("Val phải có đủ cả hai lớp (Y=0 và Y=1) để chọn ngưỡng")

    if kind not in {"probability", "margin", "auto"}:
        raise ValueError("kind phải là 'probability', 'margin' hoặc 'auto'")
    if kind == "auto":
        kind = "probability" if np.all((s >= 0.0) & (s <= 1.0)) else "margin"

    if kind == "probability":
        grid = np.r_[np.linspace(0.0, 1.0, 201), np.nextafter(1.0, np.inf)]
    else:
        lo = float(np.min(s))
        hi = float(np.max(s))
        grid = np.unique(
            np.r_[
                np.nextafter(lo, -np.inf),
                s,
                np.nextafter(hi, np.inf),
            ]
        )

    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    y_sorted = y[order]
    cum_bad = np.concatenate(([0], np.cumsum(y_sorted, dtype=np.int64)))
    costs = _cost_curve_sorted(
        s_sorted,
        cum_bad,
        grid,
        n=int(y.size),
        n_bad=int(y.sum()),
        c_fp=c_fp,
        c_fn=c_fn,
    )
    best = int(np.argmin(costs))
    return ThresholdSelection(
        tau=float(grid[best]),
        min_cost=float(costs[best]),
        grid=np.asarray(grid, dtype=float),
        costs=np.asarray(costs, dtype=float),
        kind=kind,
    )


# ---------------------------------------------------------------------------
# Bootstrap AUC và bootstrap ghép cặp
# ---------------------------------------------------------------------------


def _bootstrap_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Lấy mẫu phân tầng: giữ nguyên số dương/âm, hoàn lại trong từng lớp."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Bootstrap cần cả hai lớp dương và âm")
    idx_pos = rng.choice(pos, size=pos.size, replace=True)
    idx_neg = rng.choice(neg, size=neg.size, replace=True)
    return np.concatenate([idx_pos, idx_neg])


def _validate_n_boot(n_boot: int) -> int:
    if not isinstance(n_boot, (int, np.integer)) or int(n_boot) < 1:
        raise ValueError("n_boot phải là số nguyên >= 1")
    return int(n_boot)


def bootstrap_auc_ci(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> BootstrapResult:
    """CI 95% percentile cho AUC bằng bootstrap phân tầng cố định seed."""
    y, s = _check_scores(y_true, y_score)
    n_boot = _validate_n_boot(n_boot)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha phải nằm trong (0, 1)")
    estimate = auc_score(y, s)
    rng = np.random.default_rng(int(seed))
    samples = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = _bootstrap_indices(y, rng)
        samples[b] = auc_score(y[idx], s[idx])
    lo, hi = np.percentile(samples, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return BootstrapResult(
        estimate=float(estimate),
        mean=float(np.mean(samples)),
        ci_low=float(lo),
        ci_high=float(hi),
        n_boot=n_boot,
        samples=samples,
    )


def paired_bootstrap_auc_diff(
    y_true: Sequence[int] | np.ndarray,
    score_a: Sequence[float] | np.ndarray,
    score_b: Sequence[float] | np.ndarray,
    n_boot: int = 1000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> PairedBootstrapResult:
    """Bootstrap ghép cặp cho ``AUC(A) - AUC(B)`` trên cùng chỉ số mẫu.

    p-value hai phía = ``2 * min(P(diff* <= 0), P(diff* >= 0))``.
    """
    y, a = _check_scores(y_true, score_a)
    _, b = _check_scores(y_true, score_b)
    if a.size != b.size:
        raise ValueError("score_a và score_b phải cùng độ dài")
    n_boot = _validate_n_boot(n_boot)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha phải nằm trong (0, 1)")
    diff = auc_score(y, a) - auc_score(y, b)
    rng = np.random.default_rng(int(seed))
    samples = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        idx = _bootstrap_indices(y, rng)
        samples[k] = auc_score(y[idx], a[idx]) - auc_score(y[idx], b[idx])
    lo, hi = np.percentile(samples, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    p_low = float((np.sum(samples <= 0.0) + 1.0) / (n_boot + 1.0))
    p_high = float((np.sum(samples >= 0.0) + 1.0) / (n_boot + 1.0))
    p_value = float(min(1.0, 2.0 * min(p_low, p_high)))
    return PairedBootstrapResult(
        diff=float(diff),
        mean_diff=float(np.mean(samples)),
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=p_value,
        n_boot=n_boot,
        samples=samples,
    )


# ---------------------------------------------------------------------------
# PSI
# ---------------------------------------------------------------------------


def _finite_array(values: Iterable[float], name: str) -> Tuple[np.ndarray, float]:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} rỗng")
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError(f"{name} không có giá trị hữu hạn")
    return arr, float(np.median(finite))


def _psi_with_bin_count(
    train_values: Iterable[float],
    test_values: Iterable[float],
    n_bins: int = 10,
    eps: float = 1e-6,
) -> Tuple[float, int]:
    """Tính PSI và số bin thực tế sau khi loại trùng biên."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 1:
        raise ValueError("n_bins phải là số nguyên >= 1")
    n_bins = int(n_bins)
    if eps <= 0.0:
        raise ValueError("eps phải > 0")
    train, fill = _finite_array(train_values, "train_values")
    test, _ = _finite_array(test_values, "test_values")
    train = np.where(np.isfinite(train), train, fill)
    test = np.where(np.isfinite(test), test, fill)

    raw_edges = np.unique(np.quantile(train, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
    # Loại biên == min(train) để tránh bin 0 luôn rỗng dưới np.digitize(..., right=False).
    edges = raw_edges[raw_edges > float(np.min(train))]
    if edges.size == 0:
        return 0.0, 1
    k = int(edges.size + 1)
    tr_counts = np.bincount(np.digitize(train, edges), minlength=k).astype(float)
    te_counts = np.bincount(np.digitize(test, edges), minlength=k).astype(float)
    tr_pct = np.clip(tr_counts / tr_counts.sum(), eps, None)
    tr_pct = tr_pct / tr_pct.sum()
    te_pct = np.clip(te_counts / te_counts.sum(), eps, None)
    te_pct = te_pct / te_pct.sum()
    psi_val = float(np.sum((te_pct - tr_pct) * np.log(te_pct / tr_pct)))
    return float(max(0.0, psi_val)), k


def population_stability_index(
    train_values: Iterable[float],
    test_values: Iterable[float],
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """PSI = sum (p_test - p_train) * ln(p_test / p_train), bin quantile Train.

    Bin rỗng được làm trơn tỷ lệ ``eps`` nên không bao giờ ``inf``. Giá trị trả
    về luôn >= 0 (sai số làm tròn được kẹp).
    """
    psi_val, _ = _psi_with_bin_count(train_values, test_values, n_bins=n_bins, eps=eps)
    return psi_val


def psi_interpretation(psi_value: float) -> str:
    """Diễn giải PSI: <0.1 ổn định, 0.1–0.25 cảnh báo, >0.25 dịch chuyển mạnh."""
    v = float(psi_value)
    if v < 0.1:
        return "ổn định (<0.1)"
    if v <= 0.25:
        return "cảnh báo (0.1–0.25)"
    return "dịch chuyển mạnh (>0.25)"


# ---------------------------------------------------------------------------
# Phân tích lỗi
# ---------------------------------------------------------------------------


def _reason_group(row: pd.Series, limit_median: float) -> str:
    """Gán nhóm nguyên nhân theo luật nghiệp vụ, ưu tiên từ trên xuống."""

    def _num(name: str, default: float) -> float:
        val = row.get(name, default)
        try:
            val = float(val)
        except (TypeError, ValueError):
            return default
        return val if np.isfinite(val) else default

    pay0 = _num("PAY_0", 0.0)
    total_delay = _num("TOTAL_DELAY_MONTHS", 0.0)
    max_delay = _num("MAX_DELAY_MONTHS", 0.0)
    util1 = _num("UTIL_1", 0.0)
    util_avg = _num("UTIL_AVG_6M", 0.0)
    pay_ratio = _num("PAY_RATIO_1", 1.0)
    debt_trend = _num("DEBT_TREND_6M", 0.0)
    limit_bal = _num("LIMIT_BAL", np.inf)

    if pay0 > 0.0 or total_delay > 0.0 or max_delay > 0.0:
        return "Lịch sử trễ hạn"
    if util1 > 0.8 or util_avg > 0.8:
        return "Sử dụng hạn mức cao"
    if pay_ratio < 0.1:
        return "Thanh toán thấp"
    if debt_trend > 0.0:
        return "Dư nợ tăng gần đây"
    if np.isfinite(limit_bal) and limit_bal < float(limit_median):
        return "Hạn mức thấp"
    return "Khác"


def analyze_errors(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    tau: float,
    feature_frame: pd.DataFrame,
    main_features: Sequence[str],
    k: int = 5,
    id_col: str = "customer_id",
    limit_median: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Lấy ``k`` FP và ``k`` FN tự tin nhất, xuất đặc trưng chính + nhóm lỗi.

    FP tự tin = score - tau lớn; FN tự tin = tau - score lớn. Trả về
    ``(errors_df, group_counts_df)``.
    """
    if not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError("k phải là số nguyên >= 1")
    k = int(k)
    y, s = _check_scores(y_true, y_score)
    if len(feature_frame) != y.size:
        raise ValueError("feature_frame phải cùng số dòng với y_true")
    tau = float(tau)

    pred_bad = s >= tau
    actual_bad = y == 1
    fp_mask = pred_bad & ~actual_bad
    fn_mask = ~pred_bad & actual_bad

    fp_conf = np.where(fp_mask, s - tau, -np.inf)
    fn_conf = np.where(fn_mask, tau - s, -np.inf)

    fp_order = np.argsort(-fp_conf, kind="stable")
    fn_order = np.argsort(-fn_conf, kind="stable")
    fp_idx = fp_order[: min(k, int(fp_mask.sum()))]
    fn_idx = fn_order[: min(k, int(fn_mask.sum()))]

    rows: List[Dict[str, object]] = []
    for error_type, indices, conf_values in (
        ("FP", fp_idx, fp_conf[fp_idx]),
        ("FN", fn_idx, fn_conf[fn_idx]),
    ):
        for rank, (idx, conf) in enumerate(zip(indices, conf_values), start=1):
            row_feat = feature_frame.iloc[int(idx)]
            cid = row_feat.get(id_col, int(idx))
            try:
                cid = int(cid)
            except (TypeError, ValueError):
                cid = int(idx)
            rec: Dict[str, object] = {
                "customer_id": cid,
                "error_type": error_type,
                "rank": rank,
                "y_true": int(y[idx]),
                "score": float(s[idx]),
                "tau": tau,
                "confidence": float(conf),
            }
            for feat in main_features:
                rec[feat] = row_feat.get(feat, np.nan)
            rec["reason_group"] = _reason_group(row_feat, limit_median)
            rows.append(rec)

    expected_cols = (
        ["customer_id", "error_type", "rank", "y_true", "score", "tau", "confidence"]
        + list(main_features)
        + ["reason_group", "group_count"]
    )
    if not rows:
        return (
            pd.DataFrame(columns=expected_cols),
            pd.DataFrame(columns=["error_type", "reason_group", "count"]),
        )
    errors = pd.DataFrame(rows)

    counts = (
        errors.groupby(["error_type", "reason_group"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["error_type", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )
    # Gắn số lượng nhóm vào từng dòng để bảng errors_10 tự chứa thông tin đếm.
    count_map = {
        (str(r["error_type"]), str(r["reason_group"])): int(r["count"])
        for _, r in counts.iterrows()
    }
    errors["group_count"] = [
        count_map[(str(et), str(rg))]
        for et, rg in zip(errors["error_type"], errors["reason_group"])
    ]
    return errors.reset_index(drop=True), counts


# ---------------------------------------------------------------------------
# Nạp dữ liệu và chia Train/Val/Test (chỉ run_final_eval gọi)
# ---------------------------------------------------------------------------


def _resolve_path(path: str | Path) -> Path:
    """Tìm file dữ liệu ở đường dẫn truyền vào hoặc thư mục ``data/``."""
    p = Path(path)
    if p.exists():
        return p
    alt = Path("data") / p.name
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Không tìm thấy dữ liệu: {path}")


def _load_raw_dataframe(path: str | Path) -> pd.DataFrame:
    """Đọc Excel gốc, giữ ``customer_id``, làm sạch mã ngoại lai."""
    p = _resolve_path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    else:
        xls = pd.ExcelFile(p)
        df = pd.read_excel(p, sheet_name=xls.sheet_names[0], header=1)
    if TARGET not in df.columns:
        raise ValueError(f"Thiếu cột nhãn '{TARGET}'")
    if "ID" in df.columns:
        df = df.rename(columns={"ID": "customer_id"})
    else:
        df.insert(0, "customer_id", np.arange(len(df)))
    df["customer_id"] = df["customer_id"].astype(int)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df.reset_index(drop=True)


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Gọi hàm TV1; hỗ trợ cả tên module ``feature`` và ``features``."""
    module = None
    for name in ("feature", "features"):
        try:
            module = __import__(name)
            break
        except ImportError:
            continue
    if module is None or not hasattr(module, "engineer_features"):
        raise ImportError("Không tìm thấy feature.engineer_features hoặc features.engineer_features")
    return module.engineer_features(df)


def _one_hot_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot SEX/EDUCATION/MARRIAGE (drop_first), giữ cột nhãn/id."""
    cols = [c for c in ("SEX", "EDUCATION", "MARRIAGE") if c in df.columns]
    return pd.get_dummies(df, columns=cols, drop_first=True, dtype=float)


def _stratified_split_indices(
    y_values: Sequence[int] | np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chia phân tầng 60/20/20 khớp hoàn toàn với data_prep.py và R1–R4."""
    from sklearn.model_selection import train_test_split

    y = _to01(y_values)
    idx_all = np.arange(y.size, dtype=int)
    if y.size < 6:
        raise ValueError("Chia dữ liệu rỗng: cần thêm mẫu")
    train_idx, rest_idx, _, y_rest = train_test_split(
        idx_all, y, test_size=0.4, stratify=y, random_state=int(seed)
    )
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=0.5, stratify=y_rest, random_state=int(seed)
    )
    if train_idx.size == 0 or val_idx.size == 0 or test_idx.size == 0:
        raise ValueError("Chia dữ liệu rỗng: cần thêm mẫu")
    return train_idx, val_idx, test_idx


def _subsample_stratified(df: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    """Lấy mẫu con phân tầng (dùng cho smoke test), giữ tỷ lệ lớp."""
    if max_rows is None or int(max_rows) >= len(df):
        return df.reset_index(drop=True)
    max_rows = int(max_rows)
    if max_rows < 10:
        raise ValueError("max_rows phải >= 10")
    y = _to01(df[TARGET].to_numpy())
    rng = np.random.default_rng(int(seed))
    chosen: List[np.ndarray] = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_cls = int(round(max_rows * idx.size / y.size))
        n_cls = max(1, min(n_cls, idx.size))
        chosen.append(idx[:n_cls])
    out = df.iloc[np.concatenate(chosen)].reset_index(drop=True)
    return out


def _load_data_bundle(
    data_path: str | Path,
    group_g: int,
    seed: int,
    max_rows: int | None = None,
) -> Dict[str, object]:
    """Chuẩn bị DataFrame thiết kế và chia 60/20/20 (chỉ gọi trong run_final_eval)."""
    raw = _load_raw_dataframe(data_path)
    raw = _subsample_stratified(raw, max_rows=max_rows, seed=seed)
    engineered = _engineer_features(raw)
    design = _one_hot_features(engineered)
    y_all = _to01(design[TARGET].to_numpy())
    tr_idx, val_idx, te_idx = _stratified_split_indices(y_all, seed=int(seed))

    engineered_set = set(ENGINEERED_FEATURES)
    feature_cols = [
        c for c in design.columns if c not in (TARGET, "customer_id")
    ]
    base_cols = [c for c in feature_cols if c not in engineered_set]
    new_cols = list(feature_cols)
    if len(base_cols) == 0:
        raise ValueError("Không còn biến gốc sau one-hot")
    if len(new_cols) <= len(base_cols):
        raise ValueError("Không có đặc trưng mới; kiểm tra feature.engineer_features")
    return {
        "df_tr": design.iloc[tr_idx].reset_index(drop=True),
        "df_val": design.iloc[val_idx].reset_index(drop=True),
        "df_te": design.iloc[te_idx].reset_index(drop=True),
        "y_tr": y_all[tr_idx],
        "y_val": y_all[val_idx],
        "y_te": y_all[te_idx],
        "base_cols": base_cols,
        "new_cols": new_cols,
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# Chuẩn hoá và các mô hình
# ---------------------------------------------------------------------------


def _fit_scaler(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit median/mean/std trên Train (chỉ Train)."""
    arr = np.asarray(X, dtype=float)
    finite = np.isfinite(arr)
    med = np.nanmedian(np.where(finite, arr, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    clean = np.where(finite, arr, med)
    mean = clean.mean(axis=0)
    std = clean.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return med.astype(float), mean.astype(float), std.astype(float)


def _apply_scaler(
    X: np.ndarray,
    med: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Áp median/mean/std đã học từ Train."""
    arr = np.asarray(X, dtype=float)
    clean = np.where(np.isfinite(arr), arr, med)
    return (clean - mean) / std


def _frame_matrix(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Lấy ma trận float theo danh sách cột."""
    return df[list(cols)].to_numpy(dtype=float)


def _make_standard_score_fn(
    cols: Sequence[str],
    med: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    w: np.ndarray,
    b: float,
    probability: bool,
) -> Callable[[pd.DataFrame], np.ndarray]:
    """Tạo ``predict_score`` cho mô hình tuyến tính trên biến chuẩn hoá."""
    cols_list = list(cols)
    w_arr = np.asarray(w, dtype=float).ravel()
    b_val = float(b)

    def score_fn(df: pd.DataFrame) -> np.ndarray:
        Xz = _apply_scaler(_frame_matrix(df, cols_list), med, mean, std)
        margin = Xz @ w_arr + b_val
        return _sigmoid(margin) if probability else margin

    return score_fn


def _fit_logistic(
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    cols: Sequence[str],
    y_tr: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    epochs: int,
    lr: float = 0.1,
    alpha: float = 1e-4,
) -> Tuple[Callable[[pd.DataFrame], np.ndarray], np.ndarray, float, List[str]]:
    """Fit Logistic L2 bằng ``optim_linear`` (TV2) trên Train."""
    from optim_linear import train_logistic_regression

    cols_list = list(cols)
    Xtr = _frame_matrix(df_tr, cols_list)
    Xval = _frame_matrix(df_val, cols_list)
    med, mean, std = _fit_scaler(Xtr)
    Ztr = _apply_scaler(Xtr, med, mean, std)
    Zval = _apply_scaler(Xval, med, mean, std)
    res = train_logistic_regression(
        Ztr,
        y_tr,
        Zval,
        y_val,
        method="momentum",
        lr=lr,
        alpha=alpha,
        epochs=int(epochs),
        seed=int(seed),
    )
    w = np.asarray(res["w"], dtype=float).ravel()
    b = float(res["b"])
    score_fn = _make_standard_score_fn(
        cols_list, med, mean, std, w, b, probability=True
    )
    return score_fn, w, b, cols_list


def _fit_mlp(
    df_tr: pd.DataFrame,
    cols: Sequence[str],
    y_tr: np.ndarray,
    seed: int,
    epochs: int,
) -> Tuple[Callable[[pd.DataFrame], np.ndarray], List[str]]:
    """Fit MLP (TV3) trên biến mới đã chuẩn hoá Train."""
    from mlp import d_relu, predict_mlp_proba, relu, train_mlp

    cols_list = list(cols)
    Xtr = _frame_matrix(df_tr, cols_list)
    med, mean, std = _fit_scaler(Xtr)
    Ztr = _apply_scaler(Xtr, med, mean, std)
    layers = [Ztr.shape[1], 16, 8, 1]
    params, _ = train_mlp(
        Ztr,
        y_tr,
        layers,
        act=relu,
        d_act=d_relu,
        method="he",
        eta=0.1,
        epochs=int(epochs),
        batch_size=64,
        lam=1e-3,
        seed=int(seed),
    )

    def score_fn(df: pd.DataFrame) -> np.ndarray:
        Xz = _apply_scaler(_frame_matrix(df, cols_list), med, mean, std)
        return predict_mlp_proba(Xz, params, act=relu)

    return score_fn, cols_list


def _fit_perceptron_variant(
    df_tr: pd.DataFrame,
    cols: Sequence[str],
    y_tr: np.ndarray,
    seed: int,
    max_epochs: int,
    pocket: bool,
) -> Tuple[Callable[[pd.DataFrame], np.ndarray], np.ndarray, List[str]]:
    """PLA/Pocket tự cài tương đương ``perceptron.py`` nhưng đếm lỗi theo epoch.

    Điểm trả về là khoảng cách có dấu ``w^T x + b`` (margin). Cách tối ưu
    theo epoch giúp chạy được trên 30.000 mẫu mà vẫn giữ đúng luật cập nhật.
    """
    cols_list = list(cols)
    Xtr = _frame_matrix(df_tr, cols_list)
    med, mean, std = _fit_scaler(Xtr)
    Ztr = _apply_scaler(Xtr, med, mean, std)
    y_pm1 = np.where(_to01(y_tr) == 1, 1.0, -1.0)
    n, d = Ztr.shape
    rng = np.random.default_rng(int(seed))
    w = np.zeros(d, dtype=float)
    b = 0.0
    best_w = w.copy()
    best_b = b
    best_err = int(np.sum(y_pm1 * (Ztr @ w + b) <= 0.0))

    for _ in range(int(max_epochs)):
        idx = rng.permutation(n)
        updates = 0
        for i in idx:
            if y_pm1[i] * (Ztr[i] @ w + b) <= 0.0:
                w = w + y_pm1[i] * Ztr[i]
                b = b + y_pm1[i]
                updates += 1
        err = int(np.sum(y_pm1 * (Ztr @ w + b) <= 0.0))
        if pocket and err < best_err:
            best_err = err
            best_w = w.copy()
            best_b = b
        if not pocket and updates == 0:
            break
        if pocket and best_err == 0:
            break

    if pocket:
        w = best_w
        b = best_b
    score_fn = _make_standard_score_fn(
        cols_list, med, mean, std, w, b, probability=False
    )
    return score_fn, w, cols_list


def _fit_woe(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    seed: int,
    epochs: int,
) -> Tuple[Callable[[pd.DataFrame], np.ndarray], np.ndarray, List[str], object, object]:
    """Fit thẻ điểm WoE bằng ``scorecard`` (R1), chỉ trên Train."""
    import scorecard as sc

    y_pm1 = np.where(_to01(y_tr) == 1, 1, -1)
    spec, _ = sc.build_woe_table(
        df_tr,
        y_pm1,
        features=sc.DEFAULT_FEATURES,
        verbose=False,
    )
    if not spec.features:
        raise RuntimeError("WoE không còn biến nào sau binning")
    Xw_tr = sc.transform_woe(df_tr, spec)
    model, kept, dropped = sc.fit_scorecard_model(
        Xw_tr,
        y_pm1,
        spec.features,
        alpha=1e-4,
        epochs=int(epochs),
        lr=0.5,
        backend="auto",
        seed=int(seed),
        drop_positive_coef=True,
    )
    if dropped:
        spec.features = kept
    if not spec.features:
        raise RuntimeError("WoE bị loại toàn bộ biến")

    def score_fn(df: pd.DataFrame) -> np.ndarray:
        Xw = sc.transform_woe(df, spec)
        return sc.predict_pd(Xw[spec.features], model)

    w = np.asarray(model["w"], dtype=float).ravel()
    return score_fn, w, list(spec.features), spec, model


# ---------------------------------------------------------------------------
# Vẽ hình
# ---------------------------------------------------------------------------


def _plot_roc_all(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    path: str | Path,
) -> None:
    """Vẽ ROC của tất cả mô hình, lưu dpi=200."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for name, (fpr, tpr, auc_val) in curves.items():
        ax.plot(fpr, tpr, linewidth=1.7, label=f"{name} (AUC={auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Ngẫu nhiên (AUC=0.5)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC trên Test - tất cả mô hình")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_bootstrap_diff(
    paired: PairedBootstrapResult,
    name_a: str,
    name_b: str,
    path: str | Path,
) -> None:
    """Vẽ phân phối bootstrap của chênh lệch AUC và CI 95%."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.hist(
        paired.samples,
        bins=40,
        color="#1f77b4",
        alpha=0.75,
        edgecolor="white",
        label="Chênh lệch bootstrap",
    )
    ax.axvline(paired.diff, color="#d62728", linewidth=2.0, label=f"Quan sát = {paired.diff:+.4f}")
    ax.axvline(paired.ci_low, color="#2ca02c", linestyle="--", linewidth=1.5, label="CI 2.5%")
    ax.axvline(paired.ci_high, color="#2ca02c", linestyle="--", linewidth=1.5, label="CI 97.5%")
    ax.axvline(0.0, color="black", linestyle=":", linewidth=1.5, label="0")
    ax.set_xlabel(f"AUC({name_a}) - AUC({name_b})")
    ax.set_ylabel("Số lần bootstrap")
    ax.set_title(
        f"Bootstrap ghép cặp: {name_a} - {name_b} "
        f"(CI 95% [{paired.ci_low:+.4f}, {paired.ci_high:+.4f}], p={paired.p_value:.4f})"
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pipeline đánh giá cuối
# ---------------------------------------------------------------------------


def _reset_eval_state() -> None:
    """Chỉ dùng trong test để giải phóng trạng thái 'đã dùng Test'."""
    _EVAL_STATE["consumed"] = False


def _main_feature_names(
    artifacts: Sequence[ModelArtifacts],
    df_te: pd.DataFrame,
    k: int = 5,
) -> List[str]:
    """Chọn top-k đặc trưng chính theo |hệ số| Logistic biến mới (fit Train)."""
    target = None
    for art in artifacts:
        if art.name == "Logistic (biến mới)" and art.coef is not None:
            target = art
            break
    if target is None or target.coef is None or len(target.feature_names) == 0:
        fallback = [
            "LIMIT_BAL",
            "PAY_0",
            "BILL_AMT1",
            "PAY_AMT1",
            "UTIL_1",
        ]
        return [f for f in fallback if f in df_te.columns][:k]
    order = np.argsort(-np.abs(np.asarray(target.coef, dtype=float)))[:k]
    names = [target.feature_names[int(i)] for i in order]
    return [n for n in names if n in df_te.columns]


def run_final_eval(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    n_boot: int = 1000,
    max_rows: int | None = None,
    logistic_epochs: int = 1000,
    woe_epochs: int = 2000,
    mlp_epochs: int = 50,
    perceptron_epochs: int = 20,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
    verbose: bool = True,
    save_txt: bool = True,
) -> Dict[str, object]:
    """Chạy đánh giá Test tổng hợp cho 7 mô hình R1–R4.

    Test chỉ được chấm đúng một lần ở cuối hàm. Gọi lại hàm này trong cùng
    tiến trình sẽ raise ``RuntimeError``. Trả về dict gồm ``summary``,
    ``artifacts``, ``bootstrap``, ``paired``, ``errors``, ``psi``.
    """
    if _EVAL_STATE["consumed"]:
        raise RuntimeError(
            "run_final_eval đã dùng Test trong tiến trình này; "
            "không được gọi lại để tránh rò rỉ dữ liệu."
        )

    seed_used = SEED_BASE + int(group_g) if seed is None else int(seed)
    outdir = Path(outdir)
    tables_dir = outdir / "tables"
    figures_dir = outdir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_data_bundle(
        data_path, group_g=group_g, seed=seed_used, max_rows=max_rows
    )
    df_tr = bundle["df_tr"]  # type: ignore[assignment]
    df_val = bundle["df_val"]  # type: ignore[assignment]
    df_te = bundle["df_te"]  # type: ignore[assignment]
    y_tr = np.asarray(bundle["y_tr"])  # type: ignore[arg-type]
    y_val = np.asarray(bundle["y_val"])  # type: ignore[arg-type]
    y_te = np.asarray(bundle["y_te"])  # type: ignore[arg-type]
    base_cols = list(bundle["base_cols"])  # type: ignore[arg-type]
    new_cols = list(bundle["new_cols"])  # type: ignore[arg-type]

    if len(np.unique(y_tr)) < 2 or len(np.unique(y_val)) < 2 or len(np.unique(y_te)) < 2:
        raise ValueError("Train/Val/Test phải có đủ hai lớp")

    artifacts: List[ModelArtifacts] = []

    # 1) Majority baseline: score = tỷ lệ vỡ nợ Train, ngưỡng 0.5 (luật đa số).
    p_major = float(np.mean(y_tr))
    majority_fn: Callable[[pd.DataFrame], np.ndarray] = (
        lambda df, p=p_major: np.full(len(df), p, dtype=float)
    )
    artifacts.append(
        ModelArtifacts(
            name="Majority baseline",
            kind="probability",
            score_fn=majority_fn,
            train_score=majority_fn(df_tr),
            val_score=majority_fn(df_val),
            tau=0.5,
        )
    )

    # 2) Logistic biến gốc.
    fn, w, _, names = _fit_logistic(
        df_tr, df_val, base_cols, y_tr, y_val, seed_used, logistic_epochs
    )
    artifacts.append(
        ModelArtifacts(
            name="Logistic (biến gốc)",
            kind="probability",
            score_fn=fn,
            train_score=fn(df_tr),
            val_score=fn(df_val),
            feature_names=names,
            coef=w,
        )
    )

    # 3) Logistic biến mới.
    fn, w, _, names = _fit_logistic(
        df_tr, df_val, new_cols, y_tr, y_val, seed_used, logistic_epochs
    )
    artifacts.append(
        ModelArtifacts(
            name="Logistic (biến mới)",
            kind="probability",
            score_fn=fn,
            train_score=fn(df_tr),
            val_score=fn(df_val),
            feature_names=names,
            coef=w,
        )
    )

    # 4) Logistic WoE.
    fn, w, names, _, _ = _fit_woe(df_tr, y_tr, seed_used, woe_epochs)
    artifacts.append(
        ModelArtifacts(
            name="Logistic WoE",
            kind="probability",
            score_fn=fn,
            train_score=fn(df_tr),
            val_score=fn(df_val),
            feature_names=names,
            coef=w,
        )
    )

    # 5) PLA và 6) Pocket trên biến gốc đã chuẩn hoá.
    for name, pocket in (("PLA", False), ("Pocket", True)):
        fn, w, names = _fit_perceptron_variant(
            df_tr,
            base_cols,
            y_tr,
            seed_used,
            perceptron_epochs,
            pocket=pocket,
        )
        artifacts.append(
            ModelArtifacts(
                name=name,
                kind="margin",
                score_fn=fn,
                train_score=fn(df_tr),
                val_score=fn(df_val),
                feature_names=names,
                coef=w,
            )
        )

    # 7) MLP trên biến mới.
    fn, names = _fit_mlp(df_tr, new_cols, y_tr, seed_used, mlp_epochs)
    artifacts.append(
        ModelArtifacts(
            name="MLP",
            kind="probability",
            score_fn=fn,
            train_score=fn(df_tr),
            val_score=fn(df_val),
            feature_names=names,
        )
    )

    # Chọn ngưỡng chỉ trên Val; majority giữ luật đa số 0.5.
    for art in artifacts:
        art.val_score = np.asarray(art.val_score, dtype=float).ravel()
        art.train_score = np.asarray(art.train_score, dtype=float).ravel()
        art.train_auc = auc_score(y_tr, art.train_score)
        art.val_auc = auc_score(y_val, art.val_score)
        if art.name == "Majority baseline":
            art.tau = 0.5
        else:
            art.tau = select_threshold_on_val(
                y_val, art.val_score, c_fp=c_fp, c_fn=c_fn, kind=art.kind
            ).tau

    # Test: khoá trạng thái ngay trước khi chạm Test, chấm đúng một lần.
    _EVAL_STATE["consumed"] = True
    for art in artifacts:
        art.test_score = np.asarray(art.score_fn(df_te), dtype=float).ravel()
        if art.test_score.size != y_te.size:
            raise RuntimeError(f"{art.name}: số điểm Test không khớp nhãn")

    # Chỉ số Test và bootstrap AUC.
    summary_rows: List[Dict[str, object]] = []
    boot_results: Dict[str, BootstrapResult] = {}
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for i, art in enumerate(artifacts):
        score = np.asarray(art.test_score, dtype=float)
        auc_val = auc_score(y_te, score)
        art.test_auc = float(auc_val)
        gini_val = gini_from_auc(auc_val)
        ks_val = ks_statistic(y_te, score)
        if art.kind == "probability":
            p_bad = np.clip(score, EPS, 1.0 - EPS)
            ll_val = float(log_loss_score(y_te, p_bad))
            br_val = float(brier_score(y_te, p_bad))
        else:
            # Margin thô (PLA/Pocket) không phải xác suất đã hiệu chỉnh.
            ll_val = float("nan")
            br_val = float("nan")
        cls = classification_metrics_at_threshold(y_te, score, art.tau)
        boot = bootstrap_auc_ci(
            y_te, score, n_boot=n_boot, seed=seed_used + 101 * (i + 1)
        )
        boot_results[art.name] = boot
        fpr, tpr = roc_curve_points(y_te, score)
        roc_curves[art.name] = (fpr, tpr, auc_val)
        summary_rows.append(
            {
                "model": art.name,
                "kind": art.kind,
                "tau": float(art.tau),
                "n_test": int(y_te.size),
                "n_bad": int(np.sum(y_te == 1)),
                "n_good": int(np.sum(y_te == 0)),
                "auc": float(auc_val),
                "gini": float(gini_val),
                "ks": float(ks_val),
                "log_loss": ll_val,
                "brier": br_val,
                "precision": cls["precision"],
                "recall": cls["recall"],
                "f1": cls["f1"],
                "accuracy": cls["accuracy"],
                "intervention_rate": cls["intervention_rate"],
                "miss_rate": cls["miss_rate"],
                "auc_ci_low": float(boot.ci_low),
                "auc_ci_high": float(boot.ci_high),
                "bootstrap_n": int(boot.n_boot),
                "val_auc": float(art.val_auc),
                "train_auc": float(art.train_auc),
                "threshold_note": (
                    "luật đa số 0.5"
                    if art.name == "Majority baseline"
                    else f"chọn trên Val (C_FN={c_fn:g}, C_FP={c_fp:g})"
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)

    # Chọn Top 2 theo AUC Val (tránh post-hoc selection bias trên Test).
    ranked = sorted(artifacts, key=lambda a: a.val_auc, reverse=True)
    top2 = ranked[:2]
    paired = paired_bootstrap_auc_diff(
        y_te,
        np.asarray(top2[0].test_score, dtype=float),
        np.asarray(top2[1].test_score, dtype=float),
        n_boot=n_boot,
        seed=seed_used + 7,
    )

    # Phân tích lỗi trên mô hình có Val AUC cao nhất.
    best = top2[0]
    main_features = _main_feature_names(artifacts, df_te, k=5)
    limit_median = float(np.nanmedian(pd.to_numeric(df_tr["LIMIT_BAL"], errors="coerce")))
    errors, error_groups = analyze_errors(
        y_te,
        np.asarray(best.test_score, dtype=float),
        best.tau,
        df_te,
        main_features,
        k=5,
        id_col="customer_id",
        limit_median=limit_median,
    )

    # PSI Train vs Test cho PD của mô hình tốt nhất và các đặc trưng chính.
    best_pd_tr = np.asarray(best.train_score, dtype=float)
    best_pd_te = np.asarray(best.test_score, dtype=float)
    if best.kind == "margin":
        best_pd_tr = _sigmoid(best_pd_tr)
        best_pd_te = _sigmoid(best_pd_te)
    psi_rows: List[Dict[str, object]] = []
    psi_pd, psi_pd_bins = _psi_with_bin_count(best_pd_tr, best_pd_te, n_bins=10)
    psi_rows.append(
        {
            "variable": "PD",
            "kind": "PD",
            "source_model": best.name,
            "psi": float(psi_pd),
            "interpretation": psi_interpretation(psi_pd),
            "n_bins": int(psi_pd_bins),
        }
    )
    for feat in main_features:
        if feat not in df_tr.columns or feat not in df_te.columns:
            continue
        psi_feat, feat_bins = _psi_with_bin_count(
            df_tr[feat].to_numpy(dtype=float),
            df_te[feat].to_numpy(dtype=float),
            n_bins=10,
        )
        psi_rows.append(
            {
                "variable": feat,
                "kind": "feature",
                "source_model": "-",
                "psi": float(psi_feat),
                "interpretation": psi_interpretation(psi_feat),
                "n_bins": int(feat_bins),
            }
        )
    psi_df = pd.DataFrame(psi_rows)

    # Lưu bảng.
    summary.to_csv(tables_dir / "test_summary.csv", index=False, encoding="utf-8-sig")
    errors.to_csv(tables_dir / "errors_10.csv", index=False, encoding="utf-8-sig")
    error_groups.to_csv(
        tables_dir / "error_groups.csv", index=False, encoding="utf-8-sig"
    )
    psi_df.to_csv(tables_dir / "psi.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [
            {
                "model_a": top2[0].name,
                "model_b": top2[1].name,
                "auc_a": float(top2[0].test_auc),
                "auc_b": float(top2[1].test_auc),
                "diff_obs": float(paired.diff),
                "diff_mean": float(paired.mean_diff),
                "ci_low": float(paired.ci_low),
                "ci_high": float(paired.ci_high),
                "p_value": float(paired.p_value),
                "n_boot": int(paired.n_boot),
                "selection": "2 mô hình AUC Val cao nhất",
            }
        ]
    ).to_csv(
        tables_dir / "bootstrap_paired.csv", index=False, encoding="utf-8-sig"
    )

    # Lưu hình.
    _plot_roc_all(roc_curves, figures_dir / "roc_all.png")
    _plot_bootstrap_diff(
        paired,
        top2[0].name,
        top2[1].name,
        figures_dir / "bootstrap_diff.png",
    )

    if verbose:
        print("\n=== ĐÁNH GIÁ TEST TỔNG HỢP (R1–R4) ===")
        show = [
            "model",
            "auc",
            "gini",
            "ks",
            "log_loss",
            "brier",
            "precision",
            "recall",
            "f1",
            "tau",
            "auc_ci_low",
            "auc_ci_high",
        ]
        print(summary[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(
            f"\nBootstrap ghép cặp {top2[0].name} - {top2[1].name}: "
            f"diff={paired.diff:+.4f}, CI 95%=[{paired.ci_low:+.4f}, "
            f"{paired.ci_high:+.4f}], p={paired.p_value:.4f}"
        )
        print("\nNhóm lỗi:")
        if not error_groups.empty:
            print(error_groups.to_string(index=False))
        print("\nPSI:")
        print(psi_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\nĐã lưu bảng vào {tables_dir} và hình vào {figures_dir}")

    return {
        "summary": summary,
        "artifacts": artifacts,
        "bootstrap": boot_results,
        "paired": paired,
        "top2": top2,
        "errors": errors,
        "error_groups": error_groups,
        "psi": psi_df,
        "main_features": main_features,
        "seed": seed_used,
        "y_test": y_te,
    }


# ---------------------------------------------------------------------------
# Alias tên ngắn và CLI
# ---------------------------------------------------------------------------

gini = gini_from_auc
ks = ks_statistic
logloss = log_loss_score
brier = brier_score
psi = population_stability_index
def majority_baseline_scores(
    y_train: Sequence[int] | np.ndarray, n_samples: int
) -> np.ndarray:
    """Trả về vector điểm hằng bằng tỷ lệ vỡ nợ trên Train."""
    return np.full(int(n_samples), float(np.mean(_to01(y_train))), dtype=float)


def run_all_tv4(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    n_boot: int = 1000,
    max_rows: int | None = None,
    logistic_epochs: int = 1000,
    woe_epochs: int = 2000,
    mlp_epochs: int = 50,
    perceptron_epochs: int = 20,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
    verbose: bool = True,
    save_txt: bool = True,
) -> Dict[str, object]:
    """Chạy trọn bộ phần Thành viên 4: R1 → R2 → R3 → R4 → Đánh giá tổng hợp."""
    from cost_policy import run_r3_cost_policy
    from explain_fair import run_r4_explain_fair
    from scorecard import run_r1_scorecard
    from ssm import run_r2_ssm

    r1 = run_r1_scorecard(
        data_path=data_path,
        outdir=outdir,
        group_g=group_g,
        seed=seed,
        verbose=verbose,
    )
    r2 = run_r2_ssm(
        data_path=data_path,
        outdir=outdir,
        group_g=group_g,
        seed=seed,
        mlp_epochs=mlp_epochs,
        verbose=verbose,
        save_txt=save_txt,
    )
    r3 = run_r3_cost_policy(
        data_path=data_path,
        outdir=outdir,
        group_g=group_g,
        seed=seed,
        c_fp=c_fp,
        c_fn=c_fn,
        mlp_epochs=mlp_epochs,
        verbose=verbose,
        save_txt=save_txt,
    )
    r4 = run_r4_explain_fair(
        data_path=data_path,
        outdir=outdir,
        group_g=group_g,
        seed=seed,
        verbose=verbose,
        save_txt=save_txt,
    )
    final = run_final_eval(
        data_path=data_path,
        outdir=outdir,
        group_g=group_g,
        seed=seed,
        n_boot=n_boot,
        max_rows=max_rows,
        logistic_epochs=logistic_epochs,
        woe_epochs=woe_epochs,
        mlp_epochs=mlp_epochs,
        perceptron_epochs=perceptron_epochs,
        c_fp=c_fp,
        c_fn=c_fn,
        verbose=verbose,
    )
    return {"r1": r1, "r2": r2, "r3": r3, "r4": r4, "final": final}


def main() -> None:
    """CLI: ``python evaluate.py [--all] --data ... --outdir . --group 1``."""
    parser = argparse.ArgumentParser(
        description="Đánh giá Test tổng hợp R1–R4 cho dự báo vỡ nợ"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Chạy trọn bộ R1 (scorecard) → R2 (SSM) → R3 (chi phí) → R4 (XAI/fairness) → B9 (final eval)",
    )
    parser.add_argument("--data", default="default of credit card clients.xls")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=10, help="G để SEED = 2026 + G")
    parser.add_argument("--seed", type=int, default=None, help="SEED trực tiếp")
    parser.add_argument(
        "--boot", "--n-boot", dest="boot", type=int, default=1000, help="Số lần bootstrap"
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Giới hạn số dòng (smoke)")
    parser.add_argument("--logistic-epochs", type=int, default=1000)
    parser.add_argument("--woe-epochs", type=int, default=2000)
    parser.add_argument("--mlp-epochs", type=int, default=50)
    parser.add_argument("--perceptron-epochs", type=int, default=20)
    parser.add_argument("--c-fp", type=float, default=C_FP_DEFAULT)
    parser.add_argument("--c-fn", type=float, default=C_FN_DEFAULT)
    args = parser.parse_args()
    runner = run_all_tv4 if args.all else run_final_eval
    runner(
        data_path=args.data,
        outdir=args.outdir,
        group_g=args.group,
        seed=args.seed,
        n_boot=args.boot,
        max_rows=args.max_rows,
        logistic_epochs=args.logistic_epochs,
        woe_epochs=args.woe_epochs,
        mlp_epochs=args.mlp_epochs,
        perceptron_epochs=args.perceptron_epochs,
        c_fp=args.c_fp,
        c_fn=args.c_fn,
    )


if __name__ == "__main__":
    main()
