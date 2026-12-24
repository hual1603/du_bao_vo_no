"""R4 - Giải thích mô hình (reason codes) và kiểm tra công bằng.

Hai phần:

(a) **Reason codes cho thẻ điểm** – lấy 5 khách hàng Test có PD cao nhất,
tìm 3 biến kéo điểm xuống nhiều nhất so với điểm tối đa của biến, sinh câu
giải thích tiếng Việt.  Đối chiếu với top-3 đóng góp của MLP theo
gradient×input (đạo hàm logit theo input).

(b) **Fairness** – huấn luyện lại Logistic/MLP sau khi bỏ SEX, MARRIAGE, AGE
(kể cả cột one-hot), so sánh AUC, tỉ lệ bị gắn cờ, tỉ lệ bỏ sót, FPR theo
nhóm SEX; tính demographic parity diff và equal opportunity diff; kiểm tra
proxy correlation của các biến còn lại với thuộc tính nhạy cảm.

Toàn bộ ngưỡng được chọn trên Val (dùng lại R3), Test chỉ dùng để báo cáo.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

SEED_BASE: int = 2026

#: Nhãn tiếng Việt cho từng biến của thẻ điểm.
VARIABLE_LABELS: Dict[str, str] = {
    "LIMIT_BAL": "Hạn mức tín dụng",
    "AGE": "Tuổi",
    "BILL_AMT1": "Dư nợ sao kê tháng gần nhất",
    "PAY_AMT1": "Số tiền thanh toán tháng gần nhất",
    "PAY_0": "Tình trạng trễ hạn tháng gần nhất",
    "UTIL_1": "Tỷ lệ sử dụng hạn mức tháng gần nhất",
    "UTIL_AVG_6M": "Tỷ lệ sử dụng hạn mức trung bình 6 tháng",
    "PAY_RATIO_1": "Tỷ lệ thanh toán trên sao kê tháng gần nhất",
    "TOTAL_DELAY_MONTHS": "Tổng số tháng từng trễ hạn",
    "MAX_DELAY_MONTHS": "Mức trễ hạn cao nhất",
    "DEBT_TREND_6M": "Xu hướng dư nợ 6 tháng",
}


# ---------------------------------------------------------------------------
# (a) Reason codes
# ---------------------------------------------------------------------------


def select_top_pd_customers(summary: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Chọn ``k`` khách hàng có PD cao nhất (ổn định khi PD bằng nhau)."""
    if k <= 0:
        raise ValueError("k phải > 0")
    if "pd" not in summary.columns:
        raise ValueError("summary thiếu cột 'pd'")
    if len(summary) < k:
        raise ValueError(f"Cần ít nhất {k} khách hàng, chỉ có {len(summary)}")
    order = np.argsort(-summary["pd"].to_numpy(dtype=float), kind="stable")
    return summary.iloc[order[:k]].reset_index(drop=True)


def compute_max_points(score_table: pd.DataFrame) -> Dict[str, float]:
    """Điểm tối đa (bin tốt nhất) của từng biến trong bảng điểm."""
    if not {"variable", "points"}.issubset(score_table.columns):
        raise ValueError("score_table thiếu cột 'variable'/'points'")
    return (
        score_table.groupby("variable")["points"]
        .max()
        .astype(float)
        .to_dict()
    )


def reason_codes_for_customer(
    detail: pd.DataFrame,
    max_points: Dict[str, float],
    variable_labels: Dict[str, str] | None = None,
    k: int = 3,
) -> pd.DataFrame:
    """Trả về ``k`` biến kéo điểm xuống nhiều nhất cho một khách hàng.

    ``detail`` là các dòng của một khách hàng trong ``score_customers(...).detail``
    (gồm dòng ``_BASE_``).  Mức kéo xuống = ``max_points[var] - points``.
    Kết quả sắp giảm dần theo ``points_lost``, không trùng biến.
    """
    if k <= 0:
        raise ValueError("k phải > 0")
    labels = variable_labels if variable_labels is not None else VARIABLE_LABELS
    rows = detail[detail["variable"] != "_BASE_"].copy()
    if rows.empty:
        raise ValueError("detail không có dòng biến nào")
    if rows["variable"].duplicated().any():
        raise ValueError("detail chứa trùng tên biến (cần lọc đúng một khách hàng)")
    rows["points"] = rows["points"].astype(float)
    rows["max_points"] = rows["variable"].map(max_points).astype(float)
    if rows["max_points"].isna().any():
        missing = rows.loc[rows["max_points"].isna(), "variable"].unique().tolist()
        raise ValueError(f"Thiếu max_points cho biến: {missing}")
    rows["points_lost"] = rows["max_points"] - rows["points"]
    rows = rows.sort_values(
        ["points_lost", "variable"], ascending=[False, True], kind="stable"
    ).head(k)
    if len(rows) < k:
        raise ValueError(f"Cần ít nhất {k} biến để giải thích, chỉ có {len(rows)}")

    out = rows[["variable", "bin", "points", "max_points", "points_lost"]].copy()
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["variable_vi"] = out["variable"].map(lambda v: labels.get(v, v))
    out["reason_vi"] = out.apply(
        lambda r: (
            f"{r['variable_vi']} = {r['bin']} chỉ đạt {r['points']:.2f}/"
            f"{r['max_points']:.2f} điểm, mất {r['points_lost']:.2f} điểm"
        ),
        axis=1,
    )
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# (a) MLP gradient × input
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid ổn định số học."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def mlp_logit_input_gradient(
    X: np.ndarray,
    params: Sequence[Sequence[np.ndarray]],
    act: Callable[[np.ndarray], np.ndarray] | None = None,
    d_act: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Gradient của **logit** đầu ra theo input, nhân với input (gradient×input).

    ``params`` là list ``[W, b]`` như TV3 (``mlp.train_mlp``).  Với mạng tuyến
    tính một lớp, ``contribution_i = w_i * x_i`` và
    ``sum_i contribution_i + b`` đúng bằng logit.
    """
    if act is None or d_act is None:
        from mlp import d_relu, relu

        act = relu if act is None else act
        d_act = d_relu if d_act is None else d_act

    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X phải là ma trận 2 chiều")
    if len(params) == 0:
        raise ValueError("params rỗng")

    A = X_arr
    caches: List[Tuple[np.ndarray, np.ndarray]] = []
    n_layers = len(params)
    for l, (W, b) in enumerate(params):
        Z = A @ np.asarray(W, dtype=float).T + np.asarray(b, dtype=float)
        A = _sigmoid(Z) if l == n_layers - 1 else act(Z)
        caches.append((Z, A))

    delta = np.ones((X_arr.shape[0], 1), dtype=float)
    grad_input = None
    for l in range(n_layers - 1, -1, -1):
        W = np.asarray(params[l][0], dtype=float)
        grad = delta @ W
        if l == 0:
            grad_input = grad
        else:
            delta = grad * d_act(caches[l - 1][0])
    if grad_input is None:
        raise RuntimeError("Không tính được gradient input")
    return grad_input * X_arr


def permutation_importance_auc(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    y: Sequence[int] | np.ndarray,
    feature_names: Sequence[str],
    n_repeats: int = 10,
    seed: int = 2026,
) -> pd.DataFrame:
    """Permutation importance theo mức giảm AUC khi xáo từng đặc trưng.

    Trả về DataFrame ``feature, importance, importance_std``; importance là
    ``AUC_gốc - AUC_sau_khi_xáo`` trung bình qua ``n_repeats``.
    """
    from scorecard import auc_score

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y).ravel()
    if X_arr.ndim != 2:
        raise ValueError("X phải là ma trận 2 chiều")
    if X_arr.shape[1] != len(feature_names):
        raise ValueError("Số cột X không khớp feature_names")
    if X_arr.shape[0] != y_arr.size:
        raise ValueError("X và y không cùng số dòng")
    if n_repeats <= 0:
        raise ValueError("n_repeats phải > 0")

    base_auc = auc_score(y_arr, predict_fn(X_arr))
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, object]] = []
    for j, name in enumerate(feature_names):
        drops = np.empty(n_repeats, dtype=float)
        for r in range(n_repeats):
            X_perm = X_arr.copy()
            X_perm[:, j] = X_arr[rng.permutation(X_arr.shape[0]), j]
            drops[r] = base_auc - auc_score(y_arr, predict_fn(X_perm))
        rows.append(
            {
                "feature": name,
                "importance": float(np.mean(drops)),
                "importance_std": float(np.std(drops, ddof=0)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "importance", ascending=False, kind="stable"
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# (b) Fairness helpers
# ---------------------------------------------------------------------------


def safe_rate(
    numerator: float,
    denominator: float,
    name: str = "rate",
) -> float:
    """Chia an toàn; trả ``NaN`` và cảnh báo nếu mẫu số bằng 0."""
    if denominator is None or float(denominator) == 0.0:
        warnings.warn(
            f"{name}: mẫu số bằng 0, trả NaN thay vì chia cho 0",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")
    return float(numerator) / float(denominator)


def group_fairness_metrics(
    y_values: Sequence[int] | np.ndarray,
    pd_values: Sequence[float] | np.ndarray,
    tau: float,
    mask: Sequence[bool] | np.ndarray,
) -> Dict[str, float]:
    """Chỉ số của một nhóm tại ngưỡng ``tau`` (can thiệp nếu ``PD >= tau``).

    Trả về ``n, n_bad, n_good, auc, flag_rate, miss_rate, fpr, tpr``.
    Nhóm không có mẫu dương → ``miss_rate = NaN`` kèm cảnh báo.
    """
    from scorecard import auc_score

    y_arr = np.asarray(y_values).ravel().astype(int)
    pd_arr = np.asarray(pd_values, dtype=float).ravel()
    mask_arr = np.asarray(mask, dtype=bool).ravel()
    if not (y_arr.size == pd_arr.size == mask_arr.size):
        raise ValueError("y, pd, mask phải cùng độ dài")
    if mask_arr.sum() == 0:
        raise ValueError("Nhóm rỗng: không thể tính chỉ số")

    y_g = y_arr[mask_arr]
    pd_g = pd_arr[mask_arr]
    flagged = pd_g >= float(tau)
    bad = y_g == 1
    good = ~bad

    tp = int(np.sum(flagged & bad))
    fp = int(np.sum(flagged & good))
    fn = int(np.sum(~flagged & bad))
    tn = int(np.sum(~flagged & good))

    return {
        "n": int(y_g.size),
        "n_bad": int(bad.sum()),
        "n_good": int(good.sum()),
        "auc": float(auc_score(y_g, pd_g)),
        "flag_rate": safe_rate(tp + fp, y_g.size, "flag_rate"),
        "miss_rate": safe_rate(fn, bad.sum(), "miss_rate"),
        "fpr": safe_rate(fp, good.sum(), "fpr"),
        "tpr": safe_rate(tp, bad.sum(), "tpr"),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def parity_differences(
    metrics_group_a: Dict[str, float],
    metrics_group_b: Dict[str, float],
) -> Dict[str, float]:
    """Chênh lệch tuyệt đối giữa hai nhóm.

    ``demographic_parity_diff = |flag_rate_A - flag_rate_B|``;
    ``equal_opportunity_diff = |TPR_A - TPR_B|``;
    ``fpr_diff = |FPR_A - FPR_B|``.  Giá trị ``NaN`` được giữ nguyên.
    """
    return {
        "demographic_parity_diff": abs(
            metrics_group_a["flag_rate"] - metrics_group_b["flag_rate"]
        ),
        "equal_opportunity_diff": abs(
            metrics_group_a["tpr"] - metrics_group_b["tpr"]
        ),
        "fpr_diff": abs(metrics_group_a["fpr"] - metrics_group_b["fpr"]),
    }


def drop_sensitive_columns(columns: Iterable[str]) -> List[str]:
    """Loại SEX, MARRIAGE, AGE kể cả cột one-hot.

    Bỏ cột tên đúng ``AGE`` và mọi cột bắt đầu bằng ``SEX_`` hoặc
    ``MARRIAGE_`` (do ``get_dummies`` sinh ra).
    """
    kept: List[str] = []
    for col in columns:
        name = str(col)
        upper = name.upper()
        if upper in {"SEX", "MARRIAGE", "AGE"}:
            continue
        if upper.startswith(("SEX_", "MARRIAGE_", "AGE_")):
            continue
        kept.append(name)
    return kept


# ---------------------------------------------------------------------------
# Nạp dữ liệu có tên cột (cho fairness)
# ---------------------------------------------------------------------------


@dataclass
class NamedSplit:
    """Dữ liệu đã chia, còn tên cột, kèm thuộc tính nhạy cảm."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    sensitive_test: pd.DataFrame
    sensitive_train: pd.DataFrame


def load_named_fairness_data(
    path: str | Path,
    group_g: int = 10,
    seed: int | None = None,
) -> NamedSplit:
    """Đọc dữ liệu, one-hot SEX/EDUCATION/MARRIAGE, chia 60/20/20 có tên cột.

    Cách chia và seed giống ``data_prep.load_and_clean_data`` để kết quả so
    sánh được với R2/R3.  Thuộc tính nhạy cảm gốc (SEX, MARRIAGE, AGE) được
    giữ riêng để tính fairness/proxy.
    """
    from sklearn.model_selection import train_test_split

    path = Path(path)
    if not path.exists():
        alternative = Path("data") / path.name
        if alternative.exists():
            path = alternative
        else:
            raise FileNotFoundError(f"Không tìm thấy dữ liệu: {path}")

    seed_used = SEED_BASE + int(group_g) if seed is None else int(seed)
    xls = pd.ExcelFile(path)
    raw = pd.read_excel(path, sheet_name=xls.sheet_names[0], header=1)
    if "ID" in raw.columns:
        raw = raw.drop(columns=["ID"])
    target = "default payment next month"
    if target not in raw.columns:
        raise ValueError(f"Thiếu cột nhãn '{target}'")

    raw["EDUCATION"] = raw["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    raw["MARRIAGE"] = raw["MARRIAGE"].replace({0: 3})

    y01 = raw[target].to_numpy().astype(int)
    sensitive = raw[["SEX", "MARRIAGE", "AGE"]].reset_index(drop=True)
    X_named = pd.get_dummies(
        raw.drop(columns=[target]),
        columns=["SEX", "EDUCATION", "MARRIAGE"],
        drop_first=True,
        dtype=float,
    ).reset_index(drop=True)

    idx_all = np.arange(len(raw))
    idx_tr, idx_rest = train_test_split(
        idx_all, test_size=0.4, stratify=y01, random_state=seed_used
    )
    idx_val, idx_test = train_test_split(
        idx_rest, test_size=0.5, stratify=y01[idx_rest], random_state=seed_used
    )

    return NamedSplit(
        X_train=X_named.iloc[idx_tr].reset_index(drop=True),
        X_val=X_named.iloc[idx_val].reset_index(drop=True),
        X_test=X_named.iloc[idx_test].reset_index(drop=True),
        y_train=y01[idx_tr],
        y_val=y01[idx_val],
        y_test=y01[idx_test],
        sensitive_test=sensitive.iloc[idx_test].reset_index(drop=True),
        sensitive_train=sensitive.iloc[idx_tr].reset_index(drop=True),
    )


def standardize_train(
    X_train: pd.DataFrame,
    others: Sequence[pd.DataFrame],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Z-score fit trên Train (NumPy), áp cho Train và các tập khác."""
    arr_tr = X_train.to_numpy(dtype=float)
    mean = np.nanmean(arr_tr, axis=0)
    std = np.nanstd(arr_tr, axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    out = [(arr_tr - mean) / std]
    for df in others:
        out.append((df.to_numpy(dtype=float) - mean) / std)
    return out[0], out[1:]


# ---------------------------------------------------------------------------
# Pipeline R4
# ---------------------------------------------------------------------------


def _fit_scorecard(
    data_path: str | Path,
    group_g: int,
    seed: int,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    object,
    Dict[str, object],
]:
    """Fit thẻ điểm R1 (bỏ hệ số dương) và trả Train/Test + thông tin mô hình."""
    import scorecard as sc

    df = sc.load_raw_dataframe(data_path)
    X_tr, X_val, X_te, y_tr, y_val, y_te = sc.split_train_val_test(
        df, group_g=group_g, seed=seed
    )
    spec, _ = sc.build_woe_table(
        X_tr, y_tr, features=sc.DEFAULT_FEATURES, verbose=False
    )
    Xw_tr = sc.transform_woe(X_tr, spec)
    model, kept, dropped = sc.fit_scorecard_model(
        Xw_tr,
        y_tr,
        spec.features,
        alpha=1e-4,
        epochs=3000,
        lr=0.5,
        backend="auto",
        seed=seed,
        drop_positive_coef=True,
    )
    if dropped:
        spec.features = kept
        for name in dropped:
            spec.bins[name].dropped = True
    score_table, _ = sc.build_score_table(spec, model)
    scored = sc.score_customers(X_te, spec, model)
    return X_tr, X_te, score_table, y_tr, y_te, spec, {
        "model": model,
        "scored": scored,
        "dropped": dropped,
    }


def _train_reason_mlp(
    X_train_frame: pd.DataFrame,
    y_train_pm1: np.ndarray,
    features: Sequence[str],
    seed: int,
) -> Tuple[List[List[np.ndarray]], np.ndarray, np.ndarray, np.ndarray]:
    """Train MLP trên đúng bộ biến của thẻ điểm (chỉ dùng Train)."""
    from mlp import d_relu, relu, train_mlp

    X = X_train_frame[list(features)].to_numpy(dtype=float)
    finite = np.isfinite(X)
    med = np.nanmedian(np.where(finite, X, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    if not np.all(finite):
        X = np.where(finite, X, med)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    Xz = (X - mean) / std
    y01 = (np.asarray(y_train_pm1).ravel() == 1).astype(int)
    layers = [Xz.shape[1], 16, 8, 1]
    params, _ = train_mlp(
        Xz,
        y01,
        layers,
        act=relu,
        d_act=d_relu,
        method="he",
        eta=0.1,
        epochs=50,
        batch_size=64,
        lam=1e-3,
        seed=seed,
    )
    return params, med, mean, std


def _transform_reason_features(
    X_frame: pd.DataFrame,
    features: Sequence[str],
    mean: np.ndarray,
    std: np.ndarray,
    median: np.ndarray | None = None,
) -> np.ndarray:
    """Chuẩn hoá Test bằng median/mean/std học từ Train cho MLP reason codes."""
    X = X_frame[list(features)].to_numpy(dtype=float)
    fill = mean if median is None else median
    if not np.all(np.isfinite(X)):
        X = np.where(np.isfinite(X), X, fill)
    return (X - mean) / std


def _build_reason_table(
    scored: object,
    score_table: pd.DataFrame,
    y_te_pm1: np.ndarray,
    X_reason_all: np.ndarray,
    params: List[List[np.ndarray]],
    reason_features: Sequence[str],
    k_customers: int = 5,
    k_reasons: int = 3,
) -> Tuple[pd.DataFrame, float]:
    """Tạo bảng reason codes và tỉ lệ trùng top-3 với MLP."""
    summary = scored.summary  # type: ignore[attr-defined]
    detail = scored.detail  # type: ignore[attr-defined]
    top = select_top_pd_customers(summary, k=k_customers)
    max_points = compute_max_points(score_table)

    # MLP contribution cho toàn bộ Test rồi lấy đúng vị trí top.
    contrib_all = mlp_logit_input_gradient(X_reason_all, params)
    contrib_df = pd.DataFrame(contrib_all, columns=list(reason_features))

    rows: List[Dict[str, object]] = []
    overlaps: List[float] = []
    for _, cust in top.iterrows():
        cid = int(cust["customer_id"])
        pos = int(np.flatnonzero(summary["customer_id"].to_numpy() == cid)[0])
        detail_c = detail[detail["customer_id"] == cid]
        codes = reason_codes_for_customer(
            detail_c, max_points, k=k_reasons
        )
        scorecard_top3 = codes["variable"].tolist()

        mlp_row = contrib_df.iloc[pos]
        mlp_top3 = (
            mlp_row.sort_values(ascending=False, kind="stable").head(k_reasons).index.tolist()
        )
        overlap = len(set(scorecard_top3) & set(mlp_top3)) / float(k_reasons)
        overlaps.append(overlap)

        for _, code in codes.iterrows():
            rows.append(
                {
                    "customer_id": cid,
                    "rank": int(code["rank"]),
                    "pd": float(cust["pd"]),
                    "total_score": float(cust["total_score"]),
                    "variable": code["variable"],
                    "variable_vi": code["variable_vi"],
                    "bin": code["bin"],
                    "points": float(code["points"]),
                    "max_points": float(code["max_points"]),
                    "points_lost": float(code["points_lost"]),
                    "reason_vi": code["reason_vi"],
                    "scorecard_top3": "|".join(scorecard_top3),
                    "mlp_top3": "|".join(mlp_top3),
                    "overlap_count": int(
                        len(set(scorecard_top3) & set(mlp_top3))
                    ),
                    "overlap_ratio": float(overlap),
                    "y_true": int(np.asarray(y_te_pm1).ravel()[pos] == 1),
                }
            )
    return pd.DataFrame(rows), float(np.mean(overlaps))


def _evaluate_variant(
    model_name: str,
    variant: str,
    pd_test: np.ndarray,
    y_test: np.ndarray,
    sex_test: np.ndarray,
    tau: float,
) -> List[Dict[str, object]]:
    """Bảng chỉ số fairness theo nhóm SEX cho một model/variant."""
    from scorecard import auc_score

    masks = {1: sex_test == 1, 2: sex_test == 2}
    metrics = {
        g: group_fairness_metrics(y_test, pd_test, tau, mask)
        for g, mask in masks.items()
    }
    diffs = parity_differences(metrics[1], metrics[2])

    rows: List[Dict[str, object]] = []
    overall_auc = float(auc_score(y_test, pd_test))
    for g in (1, 2):
        m = metrics[g]
        rows.append(
            {
                "model": model_name,
                "variant": variant,
                "group": f"SEX={g}",
                "n": m["n"],
                "n_bad": m["n_bad"],
                "n_good": m["n_good"],
                "auc": m["auc"],
                "flag_rate": m["flag_rate"],
                "miss_rate": m["miss_rate"],
                "fpr": m["fpr"],
                "tpr": m["tpr"],
                "tau": tau,
                "overall_auc": overall_auc,
                "demographic_parity_diff": np.nan,
                "equal_opportunity_diff": np.nan,
                "fpr_diff": np.nan,
            }
        )
    rows.append(
        {
            "model": model_name,
            "variant": variant,
            "group": "diff",
            "n": int(y_test.size),
            "n_bad": int((y_test == 1).sum()),
            "n_good": int((y_test == 0).sum()),
            "auc": overall_auc,
            "flag_rate": float(np.mean(pd_test >= tau)),
            "miss_rate": np.nan,
            "fpr": np.nan,
            "tpr": np.nan,
            "tau": tau,
            "overall_auc": overall_auc,
            "demographic_parity_diff": diffs["demographic_parity_diff"],
            "equal_opportunity_diff": diffs["equal_opportunity_diff"],
            "fpr_diff": diffs["fpr_diff"],
        }
    )
    return rows


def _correlation_ratio(categories: np.ndarray, values: np.ndarray) -> float:
    """Tính correlation ratio eta = sqrt(SS_between / SS_total) cho biến định danh."""
    x = np.asarray(values, dtype=float)
    c = np.asarray(categories)
    ss_tot = float(np.sum((x - np.mean(x)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    grand_mean = float(np.mean(x))
    ss_between = 0.0
    for cat in np.unique(c):
        grp = x[c == cat]
        if grp.size > 0:
            ss_between += float(grp.size) * (float(np.mean(grp)) - grand_mean) ** 2
    return float(np.sqrt(np.clip(ss_between / ss_tot, 0.0, 1.0)))


def proxy_correlations(
    X_after: pd.DataFrame,
    sensitive: pd.DataFrame,
) -> pd.DataFrame:
    """Đo mức độ proxy giữa đặc trưng còn lại và thuộc tính nhạy cảm.

    - ``SEX`` (nhị phân) và ``AGE`` (liên tục): dùng hệ số tương quan Pearson ``r``.
    - ``MARRIAGE`` (định danh 3 lớp không thứ tự): dùng correlation ratio ``eta``
      từ ANOVA một chiều (bất biến với cách gán mã số).
    """
    rows: List[Dict[str, object]] = []
    for sens_name in ["SEX", "MARRIAGE", "AGE"]:
        if sens_name not in sensitive.columns:
            continue
        s_raw = sensitive[sens_name].to_numpy(dtype=float)
        is_nominal = sens_name == "MARRIAGE"
        for feat in X_after.columns:
            x_raw = X_after[feat].to_numpy(dtype=float)
            valid = np.isfinite(x_raw) & np.isfinite(s_raw)
            x = x_raw[valid]
            s = s_raw[valid]
            if x.size < 2 or np.std(x) < 1e-12 or np.std(s) < 1e-12:
                corr = 0.0
            elif is_nominal:
                corr = _correlation_ratio(s, x)
            else:
                corr = float(np.corrcoef(x, s)[0, 1])
            rows.append(
                {
                    "sensitive": sens_name,
                    "feature": feat,
                    "metric": "eta" if is_nominal else "pearson_r",
                    "correlation": corr,
                    "abs_correlation": abs(corr),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["sensitive", "feature", "metric", "correlation", "abs_correlation"]
        )
    df = pd.DataFrame(rows)
    return df.sort_values(
        ["sensitive", "abs_correlation"], ascending=[True, False], kind="stable"
    ).reset_index(drop=True)


def plot_reasons(reason_df: pd.DataFrame, path: str | Path) -> None:
    """Vẽ 5 panel barh cho 3 lý do mất điểm nhiều nhất của 5 khách."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    customers = reason_df["customer_id"].drop_duplicates().tolist()
    fig, axes = plt.subplots(
        1, len(customers), figsize=(4.0 * len(customers), 3.6), squeeze=False
    )
    for ax, cid in zip(axes[0], customers):
        sub = reason_df[reason_df["customer_id"] == cid].sort_values(
            "points_lost", ascending=True
        )
        ax.barh(
            [f"{v} ({b})" for v, b in zip(sub["variable"], sub["bin"])],
            sub["points_lost"].to_numpy(),
            color="#d62728",
            alpha=0.85,
        )
        ax.set_title(f"KH {cid} - PD={sub['pd'].iloc[0]:.3f}", fontsize=10)
        ax.set_xlabel("Điểm bị mất so với bin tốt nhất")
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_fairness(fair_df: pd.DataFrame, path: str | Path) -> None:
    """Vẽ so sánh trước/sau theo nhóm SEX và các chênh lệch parity."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    combos = [
        (m, v)
        for m in fair_df["model"].unique()
        for v in ["before", "after"]
        if not fair_df[
            (fair_df["model"] == m) & (fair_df["variant"] == v)
        ].empty
    ]
    colors = {
        ("Logistic", "before"): "#1f77b4",
        ("Logistic", "after"): "#9ecae1",
        ("MLP", "before"): "#2ca02c",
        ("MLP", "after"): "#a1d99b",
    }
    labels = [f"{m}-{v}" for m, v in combos]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.0))
    metric_panels = [
        ("auc", "AUC theo nhóm SEX"),
        ("flag_rate", "Tỉ lệ bị gắn cờ"),
        ("miss_rate", "Tỉ lệ bỏ sót"),
        ("fpr", "FPR"),
    ]
    for ax, (metric, title) in zip(axes.flat[:4], metric_panels):
        groups = ["SEX=1", "SEX=2"]
        x = np.arange(len(groups))
        width = 0.8 / max(1, len(combos))
        for i, (m, v) in enumerate(combos):
            sub = fair_df[
                (fair_df["model"] == m)
                & (fair_df["variant"] == v)
                & (fair_df["group"].isin(groups))
            ].set_index("group")
            vals = [sub.loc[g, metric] if g in sub.index else np.nan for g in groups]
            ax.bar(
                x + (i - (len(combos) - 1) / 2) * width,
                vals,
                width,
                color=colors.get((m, v), None),
                label=f"{m}-{v}",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=6)

    diff_rows = fair_df[fair_df["group"] == "diff"]
    for ax, metric, title in (
        (axes.flat[4], "demographic_parity_diff", "Chênh lệch tỉ lệ gắn cờ"),
        (axes.flat[5], "equal_opportunity_diff", "Chênh lệch TPR (equal opportunity)"),
    ):
        x = np.arange(len(combos))
        vals = []
        for m, v in combos:
            sub = diff_rows[
                (diff_rows["model"] == m) & (diff_rows["variant"] == v)
            ]
            vals.append(float(sub[metric].iloc[0]) if len(sub) else np.nan)
        ax.bar(
            x,
            vals,
            color=[colors.get(c, None) for c in combos],
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_proxy(proxy_df: pd.DataFrame, path: str | Path) -> None:
    """Barh top-10 |correlation| còn lại với từng thuộc tính nhạy cảm."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sens_list = [s for s in ["SEX", "MARRIAGE", "AGE"] if s in set(proxy_df["sensitive"])]
    if not sens_list:
        return
    fig, axes = plt.subplots(1, len(sens_list), figsize=(15.0, 5.0), squeeze=False)
    for ax, sens in zip(axes[0], sens_list):
        sub = (
            proxy_df[proxy_df["sensitive"] == sens]
            .sort_values("abs_correlation", ascending=False, kind="stable")
            .head(10)
            .iloc[::-1]
        )
        ax.barh(sub["feature"], sub["abs_correlation"], color="#d62728", alpha=0.85)
        ax.set_title(f"Proxy còn lại với {sens}", fontsize=10)
        ax.set_xlabel("|correlation|")
        ax.set_xlim(0.0, max(0.3, float(proxy_df["abs_correlation"].max()) * 1.05))
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def build_discussion(
    reason_df: pd.DataFrame,
    overlap_mean: float,
    fair_df: pd.DataFrame,
    proxy_df: pd.DataFrame,
) -> List[str]:
    """Sinh 5-7 câu thảo luận bám số liệu thực tế."""
    top_vars = (
        reason_df.groupby("variable_vi")["points_lost"].sum().sort_values(ascending=False)
    )
    top_var_text = ", ".join(
        f"{name} (tổng mất {val:.1f} điểm)" for name, val in top_vars.head(2).items()
    )
    cust_pds = reason_df.groupby("customer_id")["pd"].first()
    n_cust = int(len(cust_pds))
    if cust_pds.nunique() == 1:
        pd_desc = (
            f"cùng PD={float(cust_pds.iloc[0]):.3f} do rơi vào bin xấu nhất của thẻ điểm"
        )
    else:
        pd_desc = (
            f"PD từ {float(cust_pds.min()):.3f} đến {float(cust_pds.max()):.3f}"
        )
    sentences: List[str] = [
        (
            f"{n_cust} khách hàng Test có PD cao nhất ({pd_desc}) bị mất điểm chủ yếu "
            f"ở {top_var_text}; đây là các biến hành vi trả nợ/hạn mức, phù hợp trực giác nghiệp vụ."
        ),
        (
            f"Tỉ lệ trùng top-3 giữa thẻ điểm và MLP (gradient×input) là "
            f"{overlap_mean:.2%}; mức trùng này cho thấy hai cách giải thích "
            "thống nhất một phần nhưng không hoàn toàn do thẻ điểm dùng WoE còn "
            "MLP dùng giá trị thô đã chuẩn hoá."
        ),
    ]

    def _get(model: str, variant: str, group: str, col: str) -> float:
        sub = fair_df[
            (fair_df["model"] == model)
            & (fair_df["variant"] == variant)
            & (fair_df["group"] == group)
        ]
        return float(sub[col].iloc[0]) if len(sub) else float("nan")

    for model in ["Logistic", "MLP"]:
        auc_b = _get(model, "before", "diff", "auc")
        auc_a = _get(model, "after", "diff", "auc")
        dp_b = _get(model, "before", "diff", "demographic_parity_diff")
        dp_a = _get(model, "after", "diff", "demographic_parity_diff")
        eo_b = _get(model, "before", "diff", "equal_opportunity_diff")
        eo_a = _get(model, "after", "diff", "equal_opportunity_diff")
        sentences.append(
            f"{model}: AUC tổng {auc_b:.4f} → {auc_a:.4f} sau khi bỏ thuộc tính "
            f"nhạy cảm; demographic parity diff {dp_b:.4f} → {dp_a:.4f}, "
            f"equal opportunity diff {eo_b:.4f} → {eo_a:.4f}."
        )

    for sens in ["SEX", "MARRIAGE", "AGE"]:
        sub = proxy_df[proxy_df["sensitive"] == sens]
        if sub.empty:
            continue
        best = sub.sort_values("abs_correlation", ascending=False).iloc[0]
        metric_lbl = "η" if best.get("metric") == "eta" else "|r|"
        sentences.append(
            f"Proxy còn lại với {sens}: lớn nhất là {best['feature']} "
            f"({metric_lbl}={best['abs_correlation']:.4f}), cho thấy bỏ cột nhạy cảm "
            "không xoá hết thông tin gián tiếp."
        )

    sentences.append(
        "Vì vậy cần theo dõi định kỳ cả metric hiệu năng lẫn parity; bỏ thuộc "
        "tính nhạy cảm chỉ là bước giảm rủi ro, không bảo đảm công bằng tuyệt đối."
    )
    return sentences


def run_r4_explain_fair(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    k_customers: int = 5,
    verbose: bool = True,
    save_txt: bool = True,
) -> Dict[str, object]:
    """Chạy toàn bộ R4: reason codes + fairness + hình/bảng/thảo luận."""
    from cost_policy import select_threshold_on_val
    from mlp import d_relu, predict_mlp_proba, relu, train_mlp
    from optim_linear import predict_proba_linear, train_logistic_regression

    seed_used = SEED_BASE + int(group_g) if seed is None else int(seed)
    outdir = Path(outdir)
    tables_dir = outdir / "tables"
    figures_dir = outdir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- (a) Reason codes ----------------
    X_tr_raw, X_te_raw, score_table, y_tr_pm1, y_te_pm1, spec, info = _fit_scorecard(
        data_path, group_g=group_g, seed=seed_used
    )
    scored = info["scored"]
    features = list(spec.features)
    params, reason_med, reason_mean, reason_std = _train_reason_mlp(
        X_tr_raw, y_tr_pm1, features, seed=seed_used
    )
    X_reason_all = _transform_reason_features(
        X_te_raw, features, reason_mean, reason_std, median=reason_med
    )
    reason_df, overlap_mean = _build_reason_table(
        scored,
        score_table,
        y_te_pm1,
        X_reason_all,
        params,
        features,
        k_customers=k_customers,
    )
    reason_df.to_csv(tables_dir / "r4_reasons.csv", index=False, encoding="utf-8-sig")
    plot_reasons(reason_df, figures_dir / "r4_reasons.png")

    # ---------------- (b) Fairness ----------------
    named = load_named_fairness_data(data_path, group_g=group_g, seed=seed_used)
    sex_test = named.sensitive_test["SEX"].to_numpy()

    all_cols = list(named.X_train.columns)
    kept_cols = drop_sensitive_columns(all_cols)

    fair_rows: List[Dict[str, object]] = []

    for model_name in ["Logistic", "MLP"]:
        for variant, cols in [
            ("before", all_cols),
            ("after", kept_cols),
        ]:
            Xtr = named.X_train[cols]
            Xval = named.X_val[cols]
            Xte = named.X_test[cols]
            Ztr, (Zval, Zte) = standardize_train(Xtr, [Xval, Xte])

            if model_name == "Logistic":
                res = train_logistic_regression(
                    Ztr,
                    named.y_train,
                    Zval,
                    named.y_val,
                    method="momentum",
                    lr=0.1,
                    alpha=1e-4,
                    epochs=2000,
                    seed=seed_used,
                )
                pd_val = predict_proba_linear(Zval, res["w"], res["b"])
                pd_test = predict_proba_linear(Zte, res["w"], res["b"])
            else:
                layers = [Ztr.shape[1], 16, 8, 1]
                params_f, _ = train_mlp(
                    Ztr,
                    named.y_train,
                    layers,
                    act=relu,
                    d_act=d_relu,
                    method="he",
                    eta=0.1,
                    epochs=50,
                    batch_size=64,
                    lam=1e-3,
                    seed=seed_used,
                )
                pd_val = predict_mlp_proba(Zval, params_f, act=relu)
                pd_test = predict_mlp_proba(Zte, params_f, act=relu)

            selection = select_threshold_on_val(
                named.y_val, pd_val, c_fp=1.0, c_fn=5.0
            )
            fair_rows.extend(
                _evaluate_variant(
                    model_name,
                    variant,
                    pd_test,
                    named.y_test,
                    sex_test,
                    tau=selection.tau,
                )
            )

    fair_df = pd.DataFrame(fair_rows)
    fair_df.to_csv(tables_dir / "r4_fairness.csv", index=False, encoding="utf-8-sig")
    # Tính proxy trên Train (18.000 mẫu, không chạm Test) một lần duy nhất.
    proxy_df = proxy_correlations(named.X_train[kept_cols], named.sensitive_train)
    proxy_df.to_csv(tables_dir / "r4_proxy.csv", index=False, encoding="utf-8-sig")
    plot_fairness(fair_df, figures_dir / "r4_fairness.png")
    plot_proxy(proxy_df, figures_dir / "r4_proxy.png")

    discussion = build_discussion(reason_df, overlap_mean, fair_df, proxy_df)
    if save_txt:
        (tables_dir / "r4_discussion.txt").write_text(
            "\n".join(discussion) + "\n", encoding="utf-8"
        )

    if verbose:
        print("\n=== R4 - EXPLAIN & FAIRNESS ===")
        print(f"Số biến thẻ điểm giữ lại: {len(features)} | bỏ: {info['dropped']}")
        print(f"Tỉ lệ trùng top-3 (thẻ điểm vs MLP): {overlap_mean:.2%}")
        print(f"\n{k_customers} khách hàng PD cao nhất - top reason:")
        show = reason_df[reason_df["rank"] == 1][
            ["customer_id", "pd", "total_score", "reason_vi", "mlp_top3", "overlap_ratio"]
        ]
        print(show.to_string(index=False))
        print("\nFairness theo SEX:")
        cols = [
            "model",
            "variant",
            "group",
            "auc",
            "flag_rate",
            "miss_rate",
            "fpr",
            "demographic_parity_diff",
            "equal_opportunity_diff",
        ]
        print(fair_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("\nThảo luận:")
        for line in discussion:
            print(f"- {line}")
        print(f"\nĐã lưu bảng vào {tables_dir} và hình vào {figures_dir}")

    return {
        "reason_df": reason_df,
        "overlap_mean": overlap_mean,
        "fairness": fair_df,
        "proxy": proxy_df,
        "discussion": discussion,
        "scorecard_features": features,
        "dropped": info["dropped"],
        "named_columns": all_cols,
        "kept_columns": kept_cols,
    }


def main() -> None:
    """CLI: ``python explain_fair.py --data ... --outdir . --group 1``."""
    parser = argparse.ArgumentParser(
        description="R4 - reason codes và fairness (bỏ SEX/MARRIAGE/AGE)"
    )
    parser.add_argument("--data", default="default of credit card clients.xls")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=10, help="G để SEED = 2026 + G")
    parser.add_argument("--seed", type=int, default=None, help="SEED trực tiếp (>=2026)")
    parser.add_argument("--top-customers", type=int, default=5)
    args = parser.parse_args()

    run_r4_explain_fair(
        data_path=args.data,
        outdir=args.outdir,
        group_g=args.group,
        seed=args.seed,
        k_customers=args.top_customers,
    )


if __name__ == "__main__":
    main()
