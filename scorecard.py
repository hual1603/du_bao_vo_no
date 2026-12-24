"""R1 - Thẻ điểm tín dụng (scorecard): binning, WoE/IV, hồi quy logistic và quy đổi điểm.

Quy ước nhãn
------------
* ``y = +1`` : vỡ nợ (bad)
* ``y = -1`` : không vỡ nợ (good)

Quy ước WoE
-----------
``WoE = ln(%good / %bad)``.  Vì WoE càng lớn thì rủi ro càng thấp, nếu mô hình
được huấn luyện với nhãn ``bad = 1`` thì hệ số logistic kỳ vọng **âm** (hoặc
bằng 0) cho các biến có ích.  Điểm đóng góp của một bin được tính bằng
``-Factor * coef * WoE``; nhờ dấu âm này, bin "tốt" (WoE cao) nhận nhiều điểm.

Toàn bộ ranh giới bin, WoE, hệ số và điểm chỉ được fit trên Train.  Val/Test
chỉ được biến đổi bằng tham số học từ Train; Test chỉ được chấm đúng một lần
ở cuối pipeline ``run_r1_scorecard``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Hằng số thẻ điểm
# ---------------------------------------------------------------------------
PDO: float = 20.0                 # points to double the odds
BASE_SCORE: float = 600.0         # điểm tại odds cơ sở
BASE_ODDS: float = 50.0           # odds good : bad = 50 : 1
FACTOR: float = PDO / np.log(2.0)
OFFSET: float = BASE_SCORE - FACTOR * np.log(BASE_ODDS)
SMOOTHING: float = 0.5            # làm trơn Laplace khi một bin chỉ có một lớp

TARGET: str = "default payment next month"
SEED_BASE: int = 2026

#: Các biến mặc định cho thẻ điểm (>= 8 biến, gồm 6 biến tự xây của TV1).
DEFAULT_FEATURES: List[str] = [
    "LIMIT_BAL",
    "AGE",
    "BILL_AMT1",
    "PAY_AMT1",
    "PAY_0",
    "UTIL_1",              # TV1: tỉ lệ sử dụng hạn mức tháng gần nhất
    "UTIL_AVG_6M",         # TV1: tỉ lệ sử dụng hạn mức trung bình 6 tháng
    "PAY_RATIO_1",         # TV1: tỉ lệ thanh toán / sao kê tháng trước
    "TOTAL_DELAY_MONTHS",  # TV1: số tháng chậm trả
    "MAX_DELAY_MONTHS",    # TV1: mức chậm trả tối đa (max PAY_x)
    "DEBT_TREND_6M",       # TV1: xu hướng dư nợ 6 tháng
]

# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------


@dataclass
class BinSpec:
    """Thông số bin của một biến, học từ Train."""

    name: str
    edges: np.ndarray                 # ranh giới trong (không gồm -inf/+inf)
    woe: np.ndarray                   # WoE từng bin, dài len(edges) + 1
    iv: float                         # IV của biến = tổng IV các bin
    iv_bins: np.ndarray
    counts: np.ndarray
    pct_good: np.ndarray              # tỉ lệ % (0-100)
    pct_bad: np.ndarray               # tỉ lệ % (0-100)
    monotonic: bool
    dropped: bool = False
    note: str = ""
    nan_fill: float = 0.0             # median Train dùng để điền NaN/inf


@dataclass
class WoESpec:
    """Tập BinSpec của các biến được giữ lại."""

    bins: Dict[str, BinSpec] = field(default_factory=dict)
    features: List[str] = field(default_factory=list)
    max_bins: int = 6
    min_bin_frac: float = 0.05

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Biến đổi DataFrame sang ma trận WoE bằng ranh giới đã học."""
        return transform_woe(df, self)


@dataclass
class CustomerScoreResult:
    """Kết quả chấm điểm chi tiết (detail) và tổng hợp (summary)."""

    detail: pd.DataFrame
    summary: pd.DataFrame


# ---------------------------------------------------------------------------
# Tiện ích số học
# ---------------------------------------------------------------------------


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    """Hàm logistic ổn định số học cho mọi giá trị thực."""
    z_arr = np.asarray(z, dtype=float)
    out = np.empty_like(z_arr, dtype=float)
    pos = z_arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def is_monotonic(woe: Sequence[float], tol: float = 1e-12) -> bool:
    """True nếu dãy WoE không giảm hoặc không tăng (đơn điệu theo một chiều)."""
    arr = np.asarray(woe, dtype=float).ravel()
    if arr.size <= 1:
        return True
    d = np.diff(arr)
    return bool(np.all(d >= -tol) or np.all(d <= tol))


def _clean_array(x: Iterable[float]) -> Tuple[np.ndarray, float]:
    """Trả về mảng float và median của các giá trị hữu hạn (0.0 nếu rỗng)."""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size == 0:
        return arr, 0.0
    finite = arr[np.isfinite(arr)]
    fill = float(np.median(finite)) if finite.size > 0 else 0.0
    return arr, fill


def _impute(arr: np.ndarray, fill: float) -> np.ndarray:
    """Thay NaN/inf bằng median Train."""
    return np.where(np.isfinite(arr), arr, fill)


def quantile_edges(x: np.ndarray, max_bins: int = 6) -> np.ndarray:
    """Ranh giới bin theo phân vị của Train (chỉ các điểm cắt nằm trong dữ liệu).

    Parameters
    ----------
    x : np.ndarray
        Giá trị của một biến trên Train (đã xử lý NaN/inf).
    max_bins : int
        Số bin tối đa trước khi gộp.

    Returns
    -------
    np.ndarray
        Các điểm cắt tăng dần; rỗng nếu biến hằng số hoặc không đủ dữ liệu.
    """
    if max_bins < 1:
        raise ValueError("max_bins phải >= 1")
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size == 0:
        return np.array([], dtype=float)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(lo, hi):
        return np.array([], dtype=float)
    probs = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
    edges = np.unique(np.quantile(arr, probs))
    # Chỉ giữ điểm cắt thực sự chia dữ liệu thành hai phần khác rỗng.
    edges = edges[(edges > lo) & (edges < hi)]
    return edges.astype(float)


def _bin_index(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Chỉ số bin (0..K-1) theo quy ước [edge[i-1], edge[i])."""
    return np.digitize(np.asarray(x, dtype=float), np.asarray(edges, dtype=float))


def bin_statistics(
    x: np.ndarray,
    y: np.ndarray,
    edges: np.ndarray,
    smoothing: float = SMOOTHING,
) -> Dict[str, np.ndarray | float]:
    """Tính count, %good, %bad, WoE, IV của từng bin và IV của biến.

    Công thức với làm trơn ``smoothing`` trên mỗi lớp::

        %good_i = (good_i + s) / (good_total + s * K)
        %bad_i  = (bad_i  + s) / (bad_total  + s * K)
        WoE_i   = ln(%good_i / %bad_i)
        IV_i    = (%good_i - %bad_i) * WoE_i
        IV      = sum_i IV_i

    Làm trơn bảo đảm WoE hữu hạn khi một bin chỉ chứa một lớp.
    """
    if smoothing < 0.0:
        raise ValueError("smoothing phải >= 0")
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError("x và y phải cùng độ dài")
    if x_arr.size == 0:
        return {
            "counts": np.array([0.0]),
            "pct_good": np.array([100.0]),
            "pct_bad": np.array([100.0]),
            "woe": np.array([0.0]),
            "iv_bins": np.array([0.0]),
            "iv": 0.0,
        }

    edges_arr = np.asarray(edges, dtype=float).ravel()
    k = len(edges_arr) + 1
    idx = _bin_index(x_arr, edges_arr)
    counts = np.bincount(idx, minlength=k).astype(float)

    bad = y_arr == 1
    good = ~bad
    good_counts = np.bincount(idx[good], minlength=k).astype(float)
    bad_counts = np.bincount(idx[bad], minlength=k).astype(float)
    good_total = float(good_counts.sum())
    bad_total = float(bad_counts.sum())

    # Nếu một lớp hoàn toàn vắng mặt, mẫu số vẫn dương nhờ smoothing.
    good_den = good_total + smoothing * k
    bad_den = bad_total + smoothing * k
    if good_den <= 0.0 or bad_den <= 0.0:
        raise ValueError("Mẫu số WoE bằng 0 (cần smoothing > 0 khi có bin thuần)")
    pct_good = (good_counts + smoothing) / good_den
    pct_bad = (bad_counts + smoothing) / bad_den
    if np.any(pct_good <= 0.0) or np.any(pct_bad <= 0.0):
        raise ValueError("Có bin chứa 0 mẫu good/bad với smoothing = 0")

    woe = np.log(pct_good / pct_bad)
    iv_bins = (pct_good - pct_bad) * woe
    iv = float(np.sum(iv_bins))
    return {
        "counts": counts,
        "pct_good": pct_good * 100.0,
        "pct_bad": pct_bad * 100.0,
        "woe": woe,
        "iv_bins": iv_bins,
        "iv": iv,
    }


def merge_rare_bins(
    edges: np.ndarray,
    x: np.ndarray,
    min_bin_frac: float = 0.05,
) -> np.ndarray:
    """Gộp dần các bin hiếm (< ``min_bin_frac``) vào bin liền kề.

    Bin hiếm nhất được gộp vào hàng xóm có count nhỏ hơn (gần nhất về khối
    lượng).  Nếu chỉ còn 2 bin mà vẫn hiếm, gộp thành 1 bin; khi đó biến sẽ
    được đánh dấu ``dropped`` ở :func:`fit_bin_spec`.
    """
    if not 0.0 <= min_bin_frac < 1.0:
        raise ValueError("min_bin_frac phải nằm trong [0, 1)")
    arr = np.asarray(x, dtype=float).ravel()
    n = arr.size
    current = [float(e) for e in np.asarray(edges, dtype=float).ravel()]
    if n == 0:
        return np.array([], dtype=float)

    while len(current) + 1 > 1:
        k = len(current) + 1
        idx = _bin_index(arr, np.asarray(current, dtype=float))
        counts = np.bincount(idx, minlength=k).astype(float)
        frac = counts / n
        rare = np.flatnonzero(frac < min_bin_frac)
        if rare.size == 0:
            break
        if k == 2:
            current.pop(0)
            continue
        r = int(rare[np.argmin(counts[rare])])
        if r == 0:
            current.pop(0)
        elif r == k - 1:
            current.pop(-1)
        else:
            left, right = counts[r - 1], counts[r + 1]
            if left <= right:
                current.pop(r - 1)
            else:
                current.pop(r)
    return np.asarray(current, dtype=float)


def enforce_monotonic_bins(
    edges: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Gộp các cặp bin liền kề cho đến khi WoE đơn điệu.

    Chiến lược tham lam: mỗi vòng gộp cặp liền kề có ``|ΔWoE|`` nhỏ nhất
    (mất ít thông tin nhất).  Vì dãy 2 bin luôn đơn điệu, vòng lặp dừng.
    """
    current = [float(e) for e in np.asarray(edges, dtype=float).ravel()]
    while len(current) + 1 > 2:
        stats = bin_statistics(x, y, np.asarray(current, dtype=float))
        woe = np.asarray(stats["woe"], dtype=float)
        d = np.diff(woe)
        if np.all(d >= -1e-12) or np.all(d <= 1e-12):
            break
        j = int(np.argmin(np.abs(d)))
        current.pop(j)
    return np.asarray(current, dtype=float)


def _bin_labels(edges: np.ndarray) -> List[str]:
    """Nhãn dạng khoảng cho từng bin."""
    edges_arr = np.asarray(edges, dtype=float).ravel()
    k = len(edges_arr) + 1
    if k == 1:
        return ["all"]
    labels: List[str] = []
    for i in range(k):
        if i == 0:
            labels.append(f"(-inf, {edges_arr[0]:.6g})")
        elif i == k - 1:
            labels.append(f"[{edges_arr[-1]:.6g}, +inf)")
        else:
            labels.append(f"[{edges_arr[i - 1]:.6g}, {edges_arr[i]:.6g})")
    return labels


def fit_bin_spec(
    name: str,
    x: Iterable[float],
    y: Iterable[int],
    max_bins: int = 6,
    min_bin_frac: float = 0.05,
) -> BinSpec:
    """Học bin + WoE/IV cho một biến, chỉ dùng dữ liệu Train."""
    arr, fill = _clean_array(x)
    y_arr = np.asarray(y).ravel()
    if arr.size != y_arr.size:
        raise ValueError(f"{name}: x và y phải cùng độ dài")
    if arr.size == 0:
        return BinSpec(
            name=name,
            edges=np.array([], dtype=float),
            woe=np.array([0.0]),
            iv=0.0,
            iv_bins=np.array([0.0]),
            counts=np.array([0.0]),
            pct_good=np.array([100.0]),
            pct_bad=np.array([100.0]),
            monotonic=True,
            dropped=True,
            note="mảng rỗng",
            nan_fill=0.0,
        )

    arr = _impute(arr, fill)
    notes: List[str] = []
    initial_edges = quantile_edges(arr, max_bins=max_bins)
    edges = merge_rare_bins(initial_edges, arr, min_bin_frac=min_bin_frac)
    if len(edges) != len(initial_edges):
        notes.append("gộp bin hiếm")

    pre_stats = bin_statistics(arr, y_arr, edges)
    pre_monotonic = is_monotonic(pre_stats["woe"])
    if not pre_monotonic:
        notes.append("WoE không đơn điệu tự nhiên; đã gộp liền kề")

    edges = enforce_monotonic_bins(edges, arr, y_arr)
    stats = bin_statistics(arr, y_arr, edges)
    monotonic = is_monotonic(stats["woe"])
    dropped = len(edges) == 0
    if dropped:
        notes.append("hằng số hoặc bin hiếm bị gộp hết; bỏ khỏi mô hình")
    if not monotonic:
        notes.append("NGOẠI LỆ: vẫn không đơn điệu")

    return BinSpec(
        name=name,
        edges=np.asarray(edges, dtype=float),
        woe=np.asarray(stats["woe"], dtype=float),
        iv=float(stats["iv"]),
        iv_bins=np.asarray(stats["iv_bins"], dtype=float),
        counts=np.asarray(stats["counts"], dtype=float),
        pct_good=np.asarray(stats["pct_good"], dtype=float),
        pct_bad=np.asarray(stats["pct_bad"], dtype=float),
        monotonic=monotonic,
        dropped=dropped,
        note="; ".join(notes),
        nan_fill=fill,
    )


# ---------------------------------------------------------------------------
# Bảng WoE/IV và biến đổi dữ liệu
# ---------------------------------------------------------------------------


def build_woe_table(
    df: pd.DataFrame,
    y: Sequence[int],
    features: Sequence[str] | None = None,
    max_bins: int = 6,
    min_bin_frac: float = 0.05,
    verbose: bool = True,
) -> Tuple[WoESpec, pd.DataFrame]:
    """Học bin/WoE/IV cho nhiều biến trên Train và trả bảng chi tiết từng bin.

    Returns
    -------
    (WoESpec, pd.DataFrame)
        ``WoESpec`` dùng để transform; DataFrame có các cột
        ``variable, bin, count, pct_good, pct_bad, woe, iv_bin, iv_variable,
        monotonic, dropped, note``.
    """
    features = list(features) if features is not None else list(DEFAULT_FEATURES)
    y_arr = np.asarray(y).ravel()
    if len(df) != y_arr.size:
        raise ValueError("df và y phải cùng số dòng")

    spec = WoESpec(max_bins=max_bins, min_bin_frac=min_bin_frac)
    rows: List[Dict[str, object]] = []

    for name in features:
        if name not in df.columns:
            if verbose:
                print(f"[scorecard] bỏ qua '{name}': không có trong DataFrame")
            continue
        b = fit_bin_spec(
            name,
            df[name].to_numpy(dtype=float),
            y_arr,
            max_bins=max_bins,
            min_bin_frac=min_bin_frac,
        )
        spec.bins[name] = b
        if not b.dropped:
            spec.features.append(name)
        if verbose and b.note:
            print(f"[scorecard] {name}: {b.note}")

        labels = _bin_labels(b.edges)
        for i in range(len(b.woe)):
            rows.append(
                {
                    "variable": name,
                    "bin": labels[i],
                    "bin_index": i,
                    "count": int(round(b.counts[i])),
                    "pct_good": float(b.pct_good[i]),
                    "pct_bad": float(b.pct_bad[i]),
                    "woe": float(b.woe[i]),
                    "iv_bin": float(b.iv_bins[i]),
                    "iv_variable": float(b.iv),
                    "monotonic": bool(b.monotonic),
                    "dropped": bool(b.dropped),
                    "note": b.note,
                }
            )

    table = pd.DataFrame(rows)
    return spec, table


def transform_woe(df: pd.DataFrame, spec: WoESpec) -> pd.DataFrame:
    """Biến đổi một DataFrame sang WoE bằng ranh giới học từ Train.

    Hàm thuần: không sửa ``spec`` và không dùng nhãn; mỗi dòng được biến đổi
    độc lập nên thứ tự/nhân bản dòng không ảnh hưởng kết quả.
    """
    data: Dict[str, np.ndarray] = {}
    for name in spec.features:
        b = spec.bins[name]
        arr = np.asarray(df[name].to_numpy(), dtype=float).ravel()
        arr = _impute(arr, b.nan_fill)
        idx = _bin_index(arr, b.edges)
        data[name] = b.woe[idx]
    return pd.DataFrame(data, index=df.index)


# ---------------------------------------------------------------------------
# Hồi quy logistic L2 trên ma trận WoE
# ---------------------------------------------------------------------------


def fit_woe_logistic(
    X: np.ndarray,
    y: Sequence[int],
    alpha: float = 1e-4,
    epochs: int = 3000,
    lr: float = 0.5,
    backend: str = "auto",
    seed: int = 2026,
) -> Dict[str, object]:
    """Huấn luyện logistic L2 trên đặc trưng WoE (nhãn bad = +1).

    Ưu tiên hàm ``optim_linear.train_logistic_regression`` của TV2.  Nếu
    module/API không tương thích, tự động chuyển sang ``sklearn`` (chỉ dùng
    như fallback, không phải lõi).
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    y_arr = np.asarray(y).ravel()
    if X_arr.shape[0] != y_arr.size:
        raise ValueError("X và y phải cùng số dòng")
    if X_arr.shape[0] == 0:
        raise ValueError("Không thể huấn luyện trên tập rỗng")
    y_bad = (y_arr == 1).astype(float)

    if backend not in {"auto", "tv2", "sklearn"}:
        raise ValueError("backend phải là 'auto', 'tv2' hoặc 'sklearn'")

    if backend in {"auto", "tv2"}:
        try:
            from optim_linear import train_logistic_regression  # type: ignore

            res = train_logistic_regression(
                X_arr,
                y_bad,
                method="momentum",
                lr=lr,
                alpha=alpha,
                epochs=epochs,
                beta=0.9,
                seed=seed,
            )
            if not isinstance(res, dict) or "w" not in res or "b" not in res:
                raise TypeError("API TV2 không trả về dict {'w','b'}")
            w = np.asarray(res["w"], dtype=float).ravel()
            b = float(res["b"])
            if w.size != X_arr.shape[1]:
                raise ValueError("Số hệ số TV2 không khớp số đặc trưng")
            return {"w": w, "b": b, "backend": "tv2"}
        except Exception as exc:  # pragma: no cover - phụ thuộc môi trường
            if backend == "tv2":
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"

    if backend == "sklearn" or backend == "auto":
        from sklearn.linear_model import LogisticRegression  # type: ignore

        n = X_arr.shape[0]
        C = 1.0 / (n * alpha) if alpha > 0 else 1e12
        clf = LogisticRegression(
            C=C,
            fit_intercept=True,
            solver="lbfgs",
            max_iter=max(epochs, 1000),
            random_state=seed,
        )
        clf.fit(X_arr, y_bad)
        return {
            "w": np.asarray(clf.coef_, dtype=float).ravel(),
            "b": float(clf.intercept_[0]),
            "backend": "sklearn",
            "fallback_reason": locals().get("fallback_reason", ""),
        }

    raise RuntimeError("Không thể huấn luyện mô hình")


def fit_scorecard_model(
    X_woe_train: pd.DataFrame,
    y_train: Sequence[int],
    features: Sequence[str],
    alpha: float = 1e-4,
    epochs: int = 3000,
    lr: float = 0.5,
    backend: str = "auto",
    seed: int = 2026,
    drop_positive_coef: bool = True,
    tol: float = 1e-12,
) -> Tuple[Dict[str, object], List[str], List[str]]:
    """Fit logistic WoE và (tuỳ chọn) loại biến có hệ số dương.

    Với ``WoE = ln(%good/%bad)`` và nhãn bad = +1, hệ số kỳ vọng <= 0.  Nếu
    ``drop_positive_coef=True``, các biến có hệ số dương (thường do đa cộng
    tuyến) bị loại và mô hình được fit lại cho đến khi toàn bộ hệ số <= 0.
    Điều này giữ bảng điểm đơn điệu đúng chiều: WoE cao hơn -> nhiều điểm hơn.

    Returns
    -------
    (model, kept_features, dropped_features)
    """
    kept = list(features)
    dropped: List[str] = []
    while kept:
        model = fit_woe_logistic(
            X_woe_train[kept].to_numpy(dtype=float),
            y_train,
            alpha=alpha,
            epochs=epochs,
            lr=lr,
            backend=backend,
            seed=seed,
        )
        w = np.asarray(model["w"], dtype=float).ravel()
        positive = [name for name, coef in zip(kept, w) if coef > tol]
        if not drop_positive_coef or not positive:
            return model, kept, dropped
        dropped.extend(positive)
        kept = [name for name in kept if name not in positive]
    raise RuntimeError("Tất cả biến đều có hệ số dương; không thể xây thẻ điểm")


def predict_pd(X_woe: pd.DataFrame | np.ndarray, model: Dict[str, object]) -> np.ndarray:
    """PD = P(bad) từ mô hình logistic trên WoE."""
    X_arr = (
        np.asarray(X_woe, dtype=float)
        if not isinstance(X_woe, pd.DataFrame)
        else X_woe.to_numpy(dtype=float)
    )
    w = np.asarray(model["w"], dtype=float).ravel()
    b = float(model["b"])  # type: ignore[arg-type]
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    if X_arr.shape[1] != w.size:
        raise ValueError("Số cột WoE không khớp số hệ số")
    return sigmoid(X_arr @ w + b)


# ---------------------------------------------------------------------------
# Quy đổi điểm
# ---------------------------------------------------------------------------


def score_from_odds(odds_good_bad: np.ndarray | float) -> np.ndarray:
    """Score = Offset + Factor * ln(odds good:bad)."""
    odds = np.asarray(odds_good_bad, dtype=float)
    if np.any(odds <= 0):
        raise ValueError("odds good:bad phải > 0")
    return OFFSET + FACTOR * np.log(odds)


def score_from_pd(pd_value: np.ndarray | float) -> np.ndarray:
    """Score = Offset + Factor * ln((1-PD)/PD), kẹp PD vào (0,1)."""
    p = np.clip(np.asarray(pd_value, dtype=float), 1e-12, 1.0 - 1e-12)
    return score_from_odds((1.0 - p) / p)


def pd_from_score(score: np.ndarray | float) -> np.ndarray:
    """PD = 1 / (1 + exp((Score-Offset)/Factor))."""
    s = np.asarray(score, dtype=float)
    return sigmoid(-(s - OFFSET) / FACTOR)


def build_score_table(
    spec: WoESpec,
    model: Dict[str, object],
) -> Tuple[pd.DataFrame, float]:
    """Bảng điểm từng bin và điểm cơ sở.

    Với mô hình nhãn bad = +1::

        logit_bad = b + sum_i w_i * WoE_i
        Score     = Offset - Factor*logit_bad
                  = (Offset - Factor*b) + sum_i (-Factor*w_i*WoE_i)

    Do WoE = ln(%good/%bad), hệ số ``w_i`` kỳ vọng âm; ``-Factor*w_i*WoE_i``
    vì thế tăng theo WoE (bin tốt được nhiều điểm).
    """
    w = np.asarray(model["w"], dtype=float).ravel()
    if len(spec.features) != w.size:
        raise ValueError("Số đặc trưng WoE không khớp số hệ số")
    rows: List[Dict[str, object]] = []
    for coef, name in zip(w, spec.features):
        b = spec.bins[name]
        labels = _bin_labels(b.edges)
        for i, woe in enumerate(b.woe):
            rows.append(
                {
                    "variable": name,
                    "bin": labels[i],
                    "woe": float(woe),
                    "coef": float(coef),
                    "points": float(-FACTOR * coef * woe),
                }
            )
    base_points = float(OFFSET - FACTOR * float(model["b"]))  # type: ignore[arg-type]
    return pd.DataFrame(rows), base_points


def summarize_iv(spec: WoESpec) -> pd.DataFrame:
    """Bảng IV và trạng thái binning của từng biến."""
    rows = [
        {
            "variable": name,
            "iv": float(b.iv),
            "n_bins": int(len(b.woe)),
            "monotonic": bool(b.monotonic),
            "dropped": bool(b.dropped),
            "note": b.note,
        }
        for name, b in spec.bins.items()
    ]
    if not rows:
        return pd.DataFrame(
            columns=["variable", "iv", "n_bins", "monotonic", "dropped", "note"]
        )
    return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Chấm điểm khách hàng
# ---------------------------------------------------------------------------


def _woe_and_bin(
    df: pd.DataFrame, spec: WoESpec
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """WoE và chỉ số bin của từng biến cho từng dòng."""
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name in spec.features:
        b = spec.bins[name]
        arr = np.asarray(df[name].to_numpy(), dtype=float).ravel()
        arr = _impute(arr, b.nan_fill)
        idx = _bin_index(arr, b.edges)
        out[name] = (b.woe[idx], idx)
    return out


def score_customers(
    df: pd.DataFrame,
    spec: WoESpec,
    model: Dict[str, object],
) -> CustomerScoreResult:
    """Chấm điểm chi tiết từng khách hàng.

    ``detail`` có một dòng ``_BASE_`` (điểm cơ sở) và một dòng cho mỗi biến;
    tổng cột ``points`` đúng bằng ``total_score`` trong ``summary``.
    """
    w = np.asarray(model["w"], dtype=float).ravel()
    if len(spec.features) != w.size:
        raise ValueError("Số đặc trưng WoE không khớp số hệ số")
    vals = _woe_and_bin(df, spec)
    labels = {name: _bin_labels(spec.bins[name].edges) for name in spec.features}
    z = np.full(len(df), float(model["b"]))  # type: ignore[arg-type]
    for coef, name in zip(w, spec.features):
        z = z + coef * vals[name][0]
    pd_arr = sigmoid(z)
    total = OFFSET - FACTOR * z
    base_points = float(OFFSET - FACTOR * float(model["b"]))  # type: ignore[arg-type]

    rows: List[Dict[str, object]] = []
    for pos, cid in enumerate(df.index):
        rows.append(
            {
                "customer_id": cid,
                "variable": "_BASE_",
                "bin": "-",
                "woe": np.nan,
                "coef": np.nan,
                "points": base_points,
                "pd": float(pd_arr[pos]),
                "total_score": float(total[pos]),
            }
        )
        for coef, name in zip(w, spec.features):
            woe, idx = vals[name]
            rows.append(
                {
                    "customer_id": cid,
                    "variable": name,
                    "bin": labels[name][int(idx[pos])],
                    "woe": float(woe[pos]),
                    "coef": float(coef),
                    "points": float(-FACTOR * coef * float(woe[pos])),
                    "pd": float(pd_arr[pos]),
                    "total_score": float(total[pos]),
                }
            )

    detail = pd.DataFrame(rows)
    summary = pd.DataFrame(
        {
            "customer_id": df.index.to_numpy(),
            "pd": pd_arr,
            "total_score": total,
            "base_points": base_points,
        }
    )
    return CustomerScoreResult(detail=detail, summary=summary)


def select_three_customers(
    summary: pd.DataFrame,
    bands: Sequence[str] = ("high", "medium", "low"),
    quantiles: Sequence[float] = (0.90, 0.50, 0.10),
) -> pd.DataFrame:
    """Chọn 3 khách hàng Test đại diện rủi ro cao/trung bình/thấp theo PD."""
    if len(summary) == 0:
        raise ValueError("Không có khách hàng để chọn")
    if len(summary) < len(quantiles):
        raise ValueError(
            f"Cần ít nhất {len(quantiles)} khách hàng để chọn, nhưng chỉ có {len(summary)}"
        )
    # Sắp tăng dần: quantile 0.90 là PD cao (rủi ro cao), 0.10 là PD thấp.
    ordered = summary.sort_values("pd", ascending=True).reset_index(drop=True)
    n = len(ordered)
    chosen: List[int] = []
    for q in quantiles:
        pos = int(np.clip(round(q * (n - 1)), 0, n - 1))
        while pos in chosen and pos + 1 < n:
            pos += 1
        while pos in chosen and pos - 1 >= 0:
            pos -= 1
        chosen.append(pos)
    result = ordered.iloc[chosen].copy()
    result["risk_band"] = list(bands)
    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Nạp dữ liệu
# ---------------------------------------------------------------------------


def _engineer_features_local(df: pd.DataFrame) -> pd.DataFrame:
    """Bản sao vector hoá các đặc trưng tự xây của TV1 (fallback)."""
    out = df.copy()
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

    out["UTIL_1"] = out["BILL_AMT1"] / (out["LIMIT_BAL"] + 1e-5)
    out["UTIL_AVG_6M"] = out[bill_cols].mean(axis=1) / (out["LIMIT_BAL"] + 1e-5)
    for k in range(1, 6):
        out[f"PAY_RATIO_{k}"] = out[f"PAY_AMT{k}"] / (
            np.maximum(out[f"BILL_AMT{k + 1}"], 0.0) + 1.0
        )
    out["PAY_RATIO_1"] = out["PAY_RATIO_1"].clip(0.0, 5.0)
    out["TOTAL_DELAY_MONTHS"] = (out[pay_cols] > 0).sum(axis=1)
    out["MAX_DELAY_MONTHS"] = out[pay_cols].max(axis=1)

    t = np.array([6, 5, 4, 3, 2, 1], dtype=float)
    t_center = t - t.mean()
    denom = float(np.sum(t_center ** 2))
    bills = out[bill_cols].to_numpy(dtype=float)
    out["DEBT_TREND_6M"] = (
        (t_center * (bills - bills.mean(axis=1, keepdims=True))).sum(axis=1)
        / (denom + 1e-5)
    )
    return out


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Dùng hàm của TV1 nếu có, ngược lại dùng bản fallback nội bộ."""
    for module_name in ("features", "feature"):
        try:
            module = __import__(module_name)
            fn = getattr(module, "engineer_features")
            return fn(df)
        except Exception:
            continue
    return _engineer_features_local(df)


def load_raw_dataframe(path: str | Path) -> pd.DataFrame:
    """Đọc file Excel gốc, làm sạch mã ngoại lai và thêm đặc trưng TV1.

    Trả về DataFrame còn cột nhãn ``TARGET`` (0/1) và KHÔNG chuẩn hoá, để
    việc binning giữ nguyên ý nghĩa nghiệp vụ.
    """
    path = Path(path)
    if not path.exists():
        alternative = Path("data") / path.name
        if alternative.exists():
            path = alternative
        else:
            raise FileNotFoundError(f"Không tìm thấy dữ liệu: {path}")
    xls = pd.ExcelFile(path)
    df = pd.read_excel(path, sheet_name=xls.sheet_names[0], header=1)
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    if TARGET not in df.columns:
        raise ValueError(f"Thiếu cột nhãn '{TARGET}'")

    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return _engineer_features(df)


def split_train_val_test(
    df: pd.DataFrame,
    group_g: int = 10,
    target_col: str = TARGET,
    seed: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Chia phân tầng 60/20/20 với SEED = 2026 + G; nhãn trả về {-1,+1}.

    Nếu ``seed`` được cung cấp, dùng trực tiếp giá trị đó (tương ứng CLI
    ``--seed``); ngược lại dùng ``2026 + group_g``.
    """
    from sklearn.model_selection import train_test_split  # chỉ dùng để chia

    seed = SEED_BASE + int(group_g) if seed is None else int(seed)
    X = df.drop(columns=[target_col])
    y01 = df[target_col].to_numpy()
    X_tr, X_te, y_tr01, y_te01 = train_test_split(
        X, y01, test_size=0.4, stratify=y01, random_state=seed
    )
    X_val, X_te, y_val01, y_te01 = train_test_split(
        X_te, y_te01, test_size=0.5, stratify=y_te01, random_state=seed
    )
    to_pm1 = lambda v: np.where(np.asarray(v) == 1, 1, -1)  # noqa: E731
    return (
        X_tr.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_te.reset_index(drop=True),
        to_pm1(y_tr01),
        to_pm1(y_val01),
        to_pm1(y_te01),
    )


def prepare_scorecard_data(
    path: str | Path,
    group_g: int = 10,
    seed: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Nạp dữ liệu và chia Train/Val/Test cho thẻ điểm."""
    return split_train_val_test(load_raw_dataframe(path), group_g=group_g, seed=seed)


# ---------------------------------------------------------------------------
# Đánh giá
# ---------------------------------------------------------------------------


def auc_score(y_true: Sequence[int], score: Sequence[float]) -> float:
    """AUC theo công thức Mann-Whitney (xử lý hoà hạng bằng rank trung bình)."""
    from scipy.stats import rankdata

    y_arr = np.asarray(y_true).ravel()
    s_arr = np.asarray(score, dtype=float).ravel()
    if y_arr.size != s_arr.size:
        raise ValueError("y_true và score phải cùng độ dài")
    bad = y_arr == 1
    n_bad = int(bad.sum())
    n_good = int((~bad).sum())
    if n_bad == 0 or n_good == 0:
        return float("nan")
    ranks = rankdata(s_arr, method="average")
    return float((ranks[bad].sum() - n_bad * (n_bad + 1) / 2.0) / (n_bad * n_good))


# ---------------------------------------------------------------------------
# Lưu bảng / hình
# ---------------------------------------------------------------------------


def _ensure_dirs(outdir: Path) -> Tuple[Path, Path]:
    tables = outdir / "tables"
    figures = outdir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return tables, figures


def plot_woe_trends(spec: WoESpec, path: str | Path) -> None:
    """Vẽ WoE theo bin cho từng biến được giữ lại."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    features = spec.features
    if not features:
        return
    ncol = 3
    nrow = int(np.ceil(len(features) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.0 * nrow))
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes_arr, features):
        woe = spec.bins[name].woe
        ax.plot(np.arange(len(woe)), woe, marker="o", color="#1f77b4")
        ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Bin")
        ax.set_ylabel("WoE")
        ax.grid(alpha=0.3)
    for ax in axes_arr[len(features):]:
        ax.axis("off")
    fig.suptitle("WoE theo bin (học trên Train)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_iv(spec: WoESpec, path: str | Path) -> None:
    """Biểu đồ IV từng biến."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iv_df = summarize_iv(spec)
    iv_df = iv_df.sort_values("iv", ascending=True)
    if iv_df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, max(3.0, 0.35 * len(iv_df) + 1.0)))
    ax.barh(iv_df["variable"], iv_df["iv"], color="#2ca02c")
    for y_pos, value in enumerate(iv_df["iv"]):
        ax.text(value + 0.002, y_pos, f"{value:.3f}", va="center", fontsize=8)
    ax.set_xlabel("IV")
    ax.set_title("Information Value từng biến (Train)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_score_distribution(
    summary: pd.DataFrame,
    y_true: Sequence[int],
    path: str | Path,
) -> None:
    """Phân phối điểm Test theo hai lớp good/bad."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_arr = np.asarray(y_true).ravel()
    if len(summary) != y_arr.size or summary.empty:
        return
    scores = summary["total_score"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    bins = np.linspace(np.min(scores), np.max(scores), 30)
    ax.hist(scores[y_arr != 1], bins=bins, alpha=0.65, label="Good (-1)", color="#1f77b4")
    ax.hist(scores[y_arr == 1], bins=bins, alpha=0.65, label="Bad (+1)", color="#d62728")
    ax.set_xlabel("Điểm thẻ")
    ax.set_ylabel("Số khách hàng")
    ax.set_title("Phân phối điểm trên Test")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pipeline R1
# ---------------------------------------------------------------------------


def run_r1_scorecard(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    features: Sequence[str] | None = None,
    max_bins: int = 6,
    min_bin_frac: float = 0.05,
    alpha: float = 1e-4,
    epochs: int = 3000,
    lr: float = 0.5,
    backend: str = "auto",
    seed: int | None = None,
    drop_positive_coef: bool = True,
    verbose: bool = True,
) -> Dict[str, object]:
    """Chạy toàn bộ R1: binning -> WoE -> logistic -> bảng điểm -> chấm 3 khách.

    Test chỉ được biến đổi và chấm đúng một lần ở cuối hàm.
    """
    outdir = Path(outdir)
    tables_dir, figures_dir = _ensure_dirs(outdir)
    seed = SEED_BASE + int(group_g) if seed is None else int(seed)

    X_tr, X_val, X_te, y_tr, y_val, y_te = prepare_scorecard_data(
        data_path, group_g=group_g, seed=seed
    )
    spec, woe_table = build_woe_table(
        X_tr,
        y_tr,
        features=features,
        max_bins=max_bins,
        min_bin_frac=min_bin_frac,
        verbose=verbose,
    )
    if not spec.features:
        raise RuntimeError("Không còn biến nào sau binning")

    Xw_tr = transform_woe(X_tr, spec)
    Xw_val = transform_woe(X_val, spec)
    model, kept_features, dropped_sign = fit_scorecard_model(
        Xw_tr,
        y_tr,
        spec.features,
        alpha=alpha,
        epochs=epochs,
        lr=lr,
        backend=backend,
        seed=seed,
        drop_positive_coef=drop_positive_coef,
    )

    # Nếu có biến bị loại vì hệ số dương, cập nhật spec/bảng WoE cho nhất quán.
    if dropped_sign:
        if verbose:
            print(
                "[scorecard] Loại biến có hệ số dương (đa cộng tuyến): "
                f"{dropped_sign}"
            )
        spec.features = kept_features
        for name in dropped_sign:
            b = spec.bins[name]
            b.dropped = True
            b.note = (
                (b.note + "; ") if b.note else ""
            ) + "hệ số dương (đa cộng tuyến), loại khỏi mô hình"
        mask = woe_table["variable"].isin(dropped_sign)
        woe_table.loc[mask, "dropped"] = True
        woe_table.loc[mask, "note"] = woe_table.loc[mask, "variable"].map(
            lambda name: spec.bins[name].note
        )

    # Chỉ số trên Train/Val (không dùng Test để chọn gì).
    pd_tr = predict_pd(Xw_tr[kept_features], model)
    pd_val = predict_pd(Xw_val[kept_features], model)
    auc_tr = auc_score(y_tr, pd_tr)
    auc_val = auc_score(y_val, pd_val)

    score_table, base_points = build_score_table(spec, model)
    iv_summary = summarize_iv(spec)

    # Kiểm tra dấu hệ số: WoE = ln(%good/%bad) => kỳ vọng coef <= 0.
    coef_arr = np.asarray(model["w"], dtype=float).ravel()
    positive_coefs = [
        name for name, coef in zip(spec.features, coef_arr) if coef > 1e-12
    ]
    if verbose and positive_coefs:
        print(
            "[scorecard] CẢNH BÁO: hệ số dương (đa cộng tuyến) tại "
            f"{positive_coefs}; điểm của các bin này sẽ đảo chiều so với kỳ vọng."
        )

    # Test: biến đổi và chấm đúng một lần.
    test_result = score_customers(X_te, spec, model)
    auc_te = auc_score(y_te, test_result.summary["pd"].to_numpy(dtype=float))

    chosen = select_three_customers(test_result.summary)
    chosen_ids = chosen["customer_id"].tolist()
    order_map = {cid: idx for idx, cid in enumerate(chosen_ids)}
    detail_three = (
        test_result.detail[test_result.detail["customer_id"].isin(chosen_ids)]
        .copy()
        .assign(_order=lambda d: d["customer_id"].map(order_map))
        .sort_values("_order", kind="stable")
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    summary_three = chosen.copy()

    # Lưu bảng
    woe_table.to_csv(tables_dir / "woe_iv.csv", index=False, encoding="utf-8-sig")
    iv_summary.to_csv(tables_dir / "iv_summary.csv", index=False, encoding="utf-8-sig")
    score_table.to_csv(tables_dir / "score_table.csv", index=False, encoding="utf-8-sig")
    summary_three.to_csv(tables_dir / "test_customers_summary.csv", index=False, encoding="utf-8-sig")
    detail_three.to_csv(tables_dir / "test_customers_detail.csv", index=False, encoding="utf-8-sig")

    coeff_df = pd.DataFrame(
        {
            "variable": spec.features,
            "coef": coef_arr,
            "iv": [spec.bins[f].iv for f in spec.features],
            "sign_ok": [bool(c <= 1e-12) for c in coef_arr],
            "expected_sign": ["coef <= 0 (WoE = ln(%good/%bad))"] * len(spec.features),
        }
    )
    coeff_df.to_csv(tables_dir / "scorecard_coefficients.csv", index=False, encoding="utf-8-sig")

    constants_df = pd.DataFrame(
        [
            {"item": "PDO", "value": PDO},
            {"item": "BASE_SCORE", "value": BASE_SCORE},
            {"item": "BASE_ODDS_good_bad", "value": BASE_ODDS},
            {"item": "FACTOR", "value": FACTOR},
            {"item": "OFFSET", "value": OFFSET},
            {"item": "BASE_POINTS", "value": base_points},
            {"item": "AUC_TRAIN", "value": auc_tr},
            {"item": "AUC_VAL", "value": auc_val},
            {"item": "AUC_TEST", "value": auc_te},
            {"item": "N_POSITIVE_COEF", "value": len(positive_coefs)},
            {"item": "POSITIVE_COEF_VARIABLES", "value": ",".join(positive_coefs)},
            {"item": "LOGISTIC_BACKEND", "value": str(model.get("backend", ""))},
        ]
    )
    constants_df.to_csv(tables_dir / "scorecard_constants.csv", index=False, encoding="utf-8-sig")

    # Hình
    plot_woe_trends(spec, figures_dir / "woe_trends.png")
    plot_iv(spec, figures_dir / "iv_bar.png")
    plot_score_distribution(test_result.summary, y_te, figures_dir / "score_distribution.png")

    if verbose:
        print("\n=== R1 SCORECARD ===")
        print(f"Factor = {FACTOR:.6f} | Offset = {OFFSET:.6f} | Base points = {base_points:.6f}")
        print(f"Số biến giữ lại: {len(spec.features)} / {len(spec.bins)}")
        print(f"AUC train/val/test = {auc_tr:.4f} / {auc_val:.4f} / {auc_te:.4f}")
        print(f"Backend logistic: {model.get('backend')}")
        print("\n3 khách hàng Test đại diện:")
        show_cols = ["customer_id", "risk_band", "pd", "total_score"]
        print(summary_three[show_cols].to_string(index=False))
        print(f"\nĐã lưu bảng vào {tables_dir} và hình vào {figures_dir}")

    return {
        "spec": spec,
        "woe_table": woe_table,
        "iv_summary": iv_summary,
        "model": model,
        "base_points": base_points,
        "score_table": score_table,
        "auc": {"train": auc_tr, "val": auc_val, "test": auc_te},
        "test_result": test_result,
        "customers_summary": summary_three,
        "customers_detail": detail_three,
    }


def main() -> None:
    """CLI: ``python scorecard.py --data ... --outdir . --group 1``."""
    parser = argparse.ArgumentParser(description="R1 - Thẻ điểm tín dụng (WoE/IV + scorecard)")
    parser.add_argument("--data", default="default of credit card clients.xls", help="Đường dẫn file Excel")
    parser.add_argument("--outdir", default=".", help="Thư mục gốc chứa tables/ và figures/")
    parser.add_argument("--group", type=int, default=10, help="G để SEED = 2026 + G")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="SEED trực tiếp; nếu bỏ trống dùng 2026 + --group",
    )
    parser.add_argument("--max-bins", type=int, default=6, help="Số bin tối đa trước khi gộp")
    parser.add_argument("--min-bin-frac", type=float, default=0.05, help="Tỷ lệ tối thiểu của một bin")
    parser.add_argument("--alpha", type=float, default=1e-4, help="Hệ số L2")
    parser.add_argument("--epochs", type=int, default=3000, help="Số epoch logistic")
    parser.add_argument("--lr", type=float, default=0.5, help="Learning rate")
    parser.add_argument("--backend", default="auto", choices=["auto", "tv2", "sklearn"])
    parser.add_argument(
        "--keep-positive-coef",
        action="store_true",
        help="Giữ cả biến có hệ số dương (mặc định loại để thẻ điểm đơn điệu)",
    )
    args = parser.parse_args()
    run_r1_scorecard(
        data_path=args.data,
        outdir=args.outdir,
        group_g=args.group,
        seed=args.seed,
        max_bins=args.max_bins,
        min_bin_frac=args.min_bin_frac,
        alpha=args.alpha,
        epochs=args.epochs,
        lr=args.lr,
        backend=args.backend,
        drop_positive_coef=not args.keep_positive_coef,
    )


if __name__ == "__main__":
    main()
