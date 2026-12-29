"""Đánh giá Test tổng hợp (B9) & Yêu cầu riêng Đề 2 (R1–R4).

Nguyên tắc chống rò rỉ: mọi phép fit (z-score, ngưỡng ngoại lai, binning/WoE,
ngưỡng chi phí, chọn mô hình) chỉ thực hiện trên Train/Val; Test chỉ chấm 1 lần.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED_BASE: int = 2026
TARGET: str = "default payment next month"
C_FP_DEFAULT: float = 1.0
C_FN_DEFAULT: float = 5.0
EPS: float = 1e-15

PDO: float = 20.0
BASE_SCORE: float = 600.0
BASE_ODDS: float = 50.0
FACTOR: float = PDO / float(np.log(2.0))
OFFSET: float = BASE_SCORE - FACTOR * float(np.log(BASE_ODDS))

SCORECARD_VARS: Tuple[str, ...] = (
    "LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "BILL_AMT1", "PAY_AMT1",
    "UTIL_1", "UTIL_AVG_6M", "PAY_RATIO_1", "TOTAL_DELAY_MONTHS",
    "MAX_DELAY_MONTHS", "DEBT_TREND_6M",
)
SENSITIVE_COLS: Tuple[str, ...] = ("SEX", "MARRIAGE", "AGE")
VAR_VI: Dict[str, str] = {
    "LIMIT_BAL": "Hạn mức tín dụng",
    "PAY_0": "Tình trạng trễ hạn tháng gần nhất",
    "PAY_2": "Tình trạng trễ hạn tháng t-2",
    "PAY_AMT1": "Số tiền thanh toán tháng gần nhất",
    "UTIL_1": "Tỉ lệ sử dụng hạn mức tháng gần nhất",
    "UTIL_AVG_6M": "Tỉ lệ sử dụng hạn mức TB 6 tháng",
    "PAY_RATIO_1": "Tỉ lệ thanh toán kỳ gần nhất",
    "TOTAL_DELAY_MONTHS": "Tổng số tháng trễ hạn (6 kỳ)",
    "MAX_DELAY_MONTHS": "Mức trễ hạn cao nhất",
    "DEBT_TREND_6M": "Xu hướng dư nợ 6 tháng",
}

_EVAL_STATE: Dict[str, bool] = {"consumed": False}


# ===========================================================================
# 1. CÁC HÀM CHUNG: DỮ LIỆU, METRIC, NGƯỠNG, BOOTSTRAP, PSI, PHÂN TÍCH LỖI
# ===========================================================================

def _to01(y: Iterable[int] | np.ndarray) -> np.ndarray:
    arr = np.asarray(y).ravel()
    uniq = set(np.unique(arr).tolist())
    if uniq <= {0, 1}:
        return arr.astype(int)
    if uniq <= {-1, 1}:
        return (arr == 1).astype(int)
    raise ValueError(f"Nhãn không hợp lệ: {sorted(uniq)}")


def _sigmoid(z: np.ndarray | float) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    return np.where(
        z_arr >= 0,
        1.0 / (1.0 + np.exp(-np.clip(z_arr, -500, 500))),
        np.exp(np.clip(z_arr, -500, 500)) / (1.0 + np.exp(np.clip(z_arr, -500, 500))),
    )


def _ensure_dirs(outdir: str | Path) -> Tuple[Path, Path]:
    out = Path(outdir)
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    return tdir, fdir


def _load_data_bundle(
    data_path: str | Path,
    seed: int,
    max_rows: int | None = None,
) -> Dict[str, object]:
    """Đọc dữ liệu, chia 60/20/20 phân tầng (SEED = 2026 + G), tạo đặc trưng không rò rỉ."""
    from data_prep import clean_hidden_codes, load_raw_dataframe
    from features import FeatureEngineer

    df_raw = load_raw_dataframe(str(data_path))
    df_clean, _ = clean_hidden_codes(df_raw)
    if max_rows is not None and max_rows < len(df_clean):
        idx_sub, _ = train_test_split(
            np.arange(len(df_clean)), train_size=max_rows,
            stratify=df_clean[TARGET].values, random_state=seed,
        )
        df_clean = df_clean.iloc[np.sort(idx_sub)].reset_index(drop=True)

    y_all = df_clean[TARGET].values.astype(int)
    idx_all = np.arange(len(df_clean))
    tr_idx, tmp_idx, y_tr, y_tmp = train_test_split(idx_all, y_all, test_size=0.4, stratify=y_all, random_state=seed)
    val_idx, te_idx, y_val, y_te = train_test_split(tmp_idx, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)

    df_tr_raw = df_clean.iloc[tr_idx].reset_index(drop=True)
    df_val_raw = df_clean.iloc[val_idx].reset_index(drop=True)
    df_te_raw = df_clean.iloc[te_idx].reset_index(drop=True)

    fe = FeatureEngineer().fit(df_tr_raw)
    df_tr_eng = fe.transform(df_tr_raw)
    df_val_eng = fe.transform(df_val_raw)
    df_te_eng = fe.transform(df_te_raw)

    return {
        "df_tr_raw": df_tr_raw, "df_val_raw": df_val_raw, "df_te_raw": df_te_raw,
        "df_tr_eng": df_tr_eng, "df_val_eng": df_val_eng, "df_te_eng": df_te_eng,
        "y_tr": y_tr, "y_val": y_val, "y_te": y_te,
        "orig_cols": [c for c in df_tr_raw.columns if c != TARGET],
        "eng_cols": [c for c in df_tr_eng.columns if c != TARGET],
    }


def _one_hot_and_scale(
    df_tr: pd.DataFrame, df_val: pd.DataFrame, df_te: pd.DataFrame,
    cols: Sequence[str], drop_cols: Sequence[str] = (),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    use_cols = [c for c in cols if c not in set(drop_cols) and c in df_tr.columns]
    cat_cols = [c for c in ("SEX", "EDUCATION", "MARRIAGE") if c in use_cols]
    tr_d = pd.get_dummies(df_tr[use_cols], columns=cat_cols, drop_first=True, dtype=float) if cat_cols else df_tr[use_cols].astype(float)
    fnames = list(tr_d.columns)
    val_d = (pd.get_dummies(df_val[use_cols], columns=cat_cols, drop_first=True, dtype=float) if cat_cols else df_val[use_cols].astype(float)).reindex(columns=fnames, fill_value=0.0)
    te_d = (pd.get_dummies(df_te[use_cols], columns=cat_cols, drop_first=True, dtype=float) if cat_cols else df_te[use_cols].astype(float)).reindex(columns=fnames, fill_value=0.0)

    X_tr = tr_d.to_numpy(dtype=np.float64)
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) < 1e-12, 1.0, X_tr.std(axis=0))
    return (X_tr - mu) / sd, (val_d.to_numpy(dtype=np.float64) - mu) / sd, (te_d.to_numpy(dtype=np.float64) - mu) / sd, fnames


def roc_curve_points(y_true: Iterable[int], y_score: Iterable[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = _to01(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    order = np.argsort(-s, kind="mergesort")
    y_sorted, s_sorted = y[order], s[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (distinct + 1) - tps
    tpr = np.r_[0.0, tps / max(n_pos, 1)]
    fpr = np.r_[0.0, fps / max(n_neg, 1)]
    thr = np.r_[np.inf, s_sorted[distinct]]
    return fpr, tpr, thr


def auc_score(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    fpr, tpr, _ = roc_curve_points(y_true, y_score)
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def gini_from_auc(auc: float) -> float:
    return 2.0 * float(auc) - 1.0


def ks_statistic(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    fpr, tpr, _ = roc_curve_points(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def log_loss_score(y_true: Iterable[int], p_bad: Iterable[float]) -> float:
    y = _to01(y_true)
    p = np.clip(np.asarray(p_bad, dtype=np.float64), EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(y_true: Iterable[int], p_bad: Iterable[float]) -> float:
    y = _to01(y_true)
    p = np.asarray(p_bad, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def classification_metrics_at_threshold(
    y_true: Iterable[int], score: Iterable[float], tau: float,
    c_fp: float = C_FP_DEFAULT, c_fn: float = C_FN_DEFAULT,
) -> Dict[str, float]:
    y = _to01(y_true)
    pred = (np.asarray(score, dtype=np.float64) >= float(tau)).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    n = len(y)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, EPS) if (prec + rec) > 0 else 0.0
    cost = c_fn * fn + c_fp * fp
    return {
        "n": n, "n_bad": tp + fn, "n_good": fp + tn,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": prec, "recall": rec, "f1": f1,
        "accuracy": (tp + tn) / max(n, 1),
        "intervention_rate": (tp + fp) / max(n, 1),
        "miss_rate": fn / max(tp + fn, 1),
        "cost": float(cost), "cost_per_customer": float(cost / max(n, 1)),
    }


def select_threshold_on_val(
    y_val: Iterable[int], val_score: Iterable[float],
    c_fp: float = C_FP_DEFAULT, c_fn: float = C_FN_DEFAULT, kind: str = "probability",
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    y = _to01(y_val)
    s = np.asarray(val_score, dtype=np.float64)
    if kind == "probability":
        grid = np.round(np.arange(0.01, 0.995, 0.005), 4)
    else:
        grid = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 201)))
    order = np.argsort(s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    n_bad, n_good = int(y.sum()), int((1 - y).sum())
    bad_pref = np.r_[0, np.cumsum(y_sorted)]
    good_pref = np.r_[0, np.cumsum(1 - y_sorted)]
    cut = np.searchsorted(s_sorted, grid, side="left")
    fn_arr = bad_pref[cut]
    fp_arr = n_good - good_pref[cut]
    costs = c_fn * fn_arr + c_fp * fp_arr
    best_i = int(np.argmin(costs))
    return float(grid[best_i]), float(costs[best_i]), grid, costs


def bootstrap_auc_ci(y_true: Iterable[int], score: Iterable[float], n_boot: int = 1000, seed: int = 2036) -> Tuple[float, float, float]:
    y = _to01(y_true)
    s = np.asarray(score, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        aucs[b] = auc_score(y[idx], s[idx])
    return auc_score(y, s), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def paired_bootstrap_auc_diff(
    y_true: Iterable[int], score_a: Iterable[float], score_b: Iterable[float],
    n_boot: int = 1000, seed: int = 2036,
) -> Dict[str, object]:
    y = _to01(y_true)
    sa, sb = np.asarray(score_a, dtype=np.float64), np.asarray(score_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        diffs[b] = auc_score(y[idx], sa[idx]) - auc_score(y[idx], sb[idx])
    diff_obs = auc_score(y, sa) - auc_score(y, sb)
    p_val = float((np.sum(np.abs(diffs - diffs.mean()) >= abs(diff_obs)) + 1.0) / (n_boot + 1.0)) if diff_obs != 0 else 1.0
    p_val = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    p_val = float(max(p_val, 1.0 / (n_boot + 1.0))) if np.all(diffs > 0) or np.all(diffs < 0) else float(2.0 * min((np.sum(diffs <= 0) + 1.0) / (n_boot + 1.0), (np.sum(diffs >= 0) + 1.0) / (n_boot + 1.0)))
    return {
        "auc_a": auc_score(y, sa), "auc_b": auc_score(y, sb),
        "diff_obs": diff_obs, "diff_mean": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
        "p_value": min(p_val, 1.0), "samples": diffs,
    }


def population_stability_index(expected: Iterable[float], actual: Iterable[float], n_bins: int = 10) -> Tuple[float, int]:
    exp, act = np.asarray(expected, dtype=np.float64), np.asarray(actual, dtype=np.float64)
    edges = np.unique(np.quantile(exp, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0, 1
    edges[0], edges[-1] = -np.inf, np.inf
    e_cnt = np.histogram(exp, bins=edges)[0]
    a_cnt = np.histogram(act, bins=edges)[0]
    e_pct = np.clip(e_cnt / max(len(exp), 1), 1e-6, None)
    a_pct = np.clip(a_cnt / max(len(act), 1), 1e-6, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct))), len(edges) - 1


def _psi_label(val: float) -> str:
    if val < 0.1:
        return "ổn định (<0.1)"
    if val < 0.25:
        return "lệch nhẹ (0.1–0.25)"
    return "trôi mạnh (>=0.25)"


# ===========================================================================
# 2. R1: WOE / IV & THẺ ĐIỂM TÍN DỤNG
# ===========================================================================

@dataclass(frozen=True)
class BinSpec:
    variable: str
    edges: np.ndarray
    labels: List[str]
    iv: float
    monotonic: bool
    table: pd.DataFrame
    note: str = ""


def _fit_bin_spec(x_tr: np.ndarray, y_tr: np.ndarray, var: str, max_bins: int = 6) -> BinSpec:
    x = np.asarray(x_tr, dtype=np.float64)
    y = _to01(y_tr)
    qs = np.unique(np.quantile(x, np.linspace(0.0, 1.0, max_bins + 1)))
    edges = np.concatenate(([-np.inf], qs[1:-1], [np.inf])) if len(qs) > 2 else np.array([-np.inf, np.inf])

    def _calc_tbl(ed: np.ndarray) -> pd.DataFrame:
        idx = np.clip(np.searchsorted(ed[1:-1], x, side="right"), 0, len(ed) - 2)
        tot_g, tot_b = max(int((y == 0).sum()), 1), max(int((y == 1).sum()), 1)
        rows = []
        for b in range(len(ed) - 1):
            m = idx == b
            cnt = int(m.sum())
            bad = int(y[m].sum())
            good = cnt - bad
            dg = (good + 0.5) / (tot_g + 0.5 * (len(ed) - 1))
            db = (bad + 0.5) / (tot_b + 0.5 * (len(ed) - 1))
            woe = float(np.log(dg / db))
            lbl = f"(-inf, {ed[1]:.4g})" if b == 0 and len(ed) > 2 else (f"[{ed[-2]:.4g}, +inf)" if b == len(ed) - 2 and len(ed) > 2 else (f"[{ed[b]:.4g}, {ed[b+1]:.4g})" if len(ed) > 2 else "(-inf, +inf)"))
            rows.append({"variable": var, "bin_id": b, "bin": lbl, "total": cnt, "good": good, "bad": bad, "bad_rate": bad / max(cnt, 1), "dist_good": dg, "dist_bad": db, "woe": woe, "iv": (dg - db) * woe})
        return pd.DataFrame(rows)

    note_parts = []
    tbl = _calc_tbl(edges)
    # Gộp bin nhỏ (< 5% mẫu) hoặc mất lớp
    while len(edges) > 3 and (tbl["total"].min() < 0.05 * len(x) or (tbl["bad"] == 0).any() or (tbl["good"] == 0).any()):
        i_min = int(np.argmin(tbl["total"].values))
        del_pos = 1 if i_min == 0 else (len(edges) - 2 if i_min == len(tbl) - 1 else (i_min if tbl.iloc[i_min - 1]["total"] <= tbl.iloc[i_min + 1]["total"] else i_min + 1))
        edges = np.delete(edges, del_pos)
        tbl = _calc_tbl(edges)
        if "gộp bin hiếm" not in note_parts:
            note_parts.append("gộp bin hiếm")

    # Gộp liền kề để đảm bảo WoE đơn điệu
    def _mono(w: np.ndarray) -> bool:
        d = np.diff(w)
        return bool(np.all(d >= -1e-12) or np.all(d <= 1e-12))

    merged_mono = False
    while len(edges) > 3 and not _mono(tbl["woe"].values):
        merged_mono = True
        w = tbl["woe"].values
        diffs = np.abs(np.diff(w))
        k = int(np.argmin(diffs))
        edges = np.delete(edges, k + 1)
        tbl = _calc_tbl(edges)
    if merged_mono:
        note_parts.append("WoE không đơn điệu tự nhiên; đã gộp liền kề")

    return BinSpec(var, edges, tbl["bin"].tolist(), float(tbl["iv"].sum()), _mono(tbl["woe"].values), tbl, "; ".join(note_parts))


def _transform_woe(df: pd.DataFrame, specs: Dict[str, BinSpec], cols: Sequence[str]) -> np.ndarray:
    mats = []
    for c in cols:
        sp = specs[c]
        vals = df[c].to_numpy(dtype=np.float64)
        idx = np.clip(np.searchsorted(sp.edges[1:-1], vals, side="right"), 0, len(sp.edges) - 2)
        mats.append(sp.table["woe"].to_numpy(dtype=np.float64)[idx])
    return np.column_stack(mats)


def run_r1_scorecard(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    verbose: bool = True,
) -> Dict[str, object]:
    from optim_linear import predict_proba_linear, train_logistic_regression

    used_seed = SEED_BASE + int(group_g) if seed is None else int(seed)
    tdir, fdir = _ensure_dirs(outdir)
    bundle = _load_data_bundle(data_path, seed=used_seed)
    df_tr, df_val, df_te = bundle["df_tr_eng"], bundle["df_val_eng"], bundle["df_te_eng"]
    y_tr, y_val, y_te = bundle["y_tr"], bundle["y_val"], bundle["y_te"]

    specs = {c: _fit_bin_spec(df_tr[c].to_numpy(), y_tr, c) for c in SCORECARD_VARS}
    iv_rows = [{"variable": c, "iv": specs[c].iv, "n_bins": len(specs[c].labels), "monotonic": specs[c].monotonic, "dropped": False, "note": specs[c].note} for c in SCORECARD_VARS]
    iv_df = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)
    woe_df = pd.concat([specs[c].table for c in iv_df["variable"]], ignore_index=True)

    # Huấn luyện Logistic trên WoE bằng GD tự viết (TV2) và loại biến đảo dấu do đa cộng tuyến
    kept = list(iv_df["variable"])
    dropped: List[str] = []
    for _ in range(len(kept)):
        X_tr_w = _transform_woe(df_tr, specs, kept)
        res_w = train_logistic_regression(X_tr_w, y_tr, method="batch", lr=0.1, epochs=1500, alpha=1e-4, seed=used_seed)
        w, b = res_w["w"], res_w["b"]
        if np.all(w <= 1e-9) or len(kept) <= 8:
            break
        bad_i = int(np.argmax(w))
        dropped.append(kept.pop(bad_i))

    iv_df["dropped"] = iv_df["variable"].isin(dropped)
    X_tr_w = _transform_woe(df_tr, specs, kept)
    X_val_w = _transform_woe(df_val, specs, kept)
    X_te_w = _transform_woe(df_te, specs, kept)
    res_w = train_logistic_regression(X_tr_w, y_tr, method="batch", lr=0.1, epochs=2000, alpha=1e-4, seed=used_seed)
    w, b = res_w["w"], res_w["b"]

    pd_tr = predict_proba_linear(X_tr_w, w, b)
    pd_val = predict_proba_linear(X_val_w, w, b)
    pd_te = predict_proba_linear(X_te_w, w, b)

    base_points = OFFSET - FACTOR * float(b)
    score_rows = []
    for c, wi in zip(kept, w):
        for _, r in specs[c].table.iterrows():
            pts = -FACTOR * float(wi) * float(r["woe"])
            score_rows.append({"variable": c, "bin": r["bin"], "woe": float(r["woe"]), "coef": float(wi), "points": pts, "bad_rate": float(r["bad_rate"]), "total": int(r["total"])})
    score_table = pd.DataFrame(score_rows)
    score_table["max_points_var"] = score_table.groupby("variable")["points"].transform("max")

    # Lưu CSV R1
    woe_df.to_csv(tdir / "woe_iv.csv", index=False, encoding="utf-8-sig")
    iv_df.to_csv(tdir / "iv_summary.csv", index=False, encoding="utf-8-sig")
    score_table.to_csv(tdir / "score_table.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"variable": c, "coef": float(wi), "iv": specs[c].iv, "sign_ok": wi <= 0, "expected_sign": "coef <= 0 (WoE = ln(%good/%bad))"} for c, wi in zip(kept, w)]).to_csv(tdir / "scorecard_coefficients.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([
        {"item": "PDO", "value": PDO}, {"item": "BASE_SCORE", "value": BASE_SCORE},
        {"item": "BASE_ODDS_good_bad", "value": BASE_ODDS}, {"item": "FACTOR", "value": FACTOR},
        {"item": "OFFSET", "value": OFFSET}, {"item": "intercept_b", "value": float(b)},
        {"item": "base_points", "value": base_points}, {"item": "n_features_kept", "value": len(kept)},
        {"item": "auc_train", "value": auc_score(y_tr, pd_tr)}, {"item": "auc_val", "value": auc_score(y_val, pd_val)},
        {"item": "auc_test", "value": auc_score(y_te, pd_te)},
    ]).to_csv(tdir / "scorecard_constants.csv", index=False, encoding="utf-8-sig")

    # Chấm minh họa 3 khách hàng Test (rủi ro cao / trung bình / thấp)
    te_scores = OFFSET + FACTOR * np.log((1.0 - np.clip(pd_te, EPS, 1.0 - EPS)) / np.clip(pd_te, EPS, 1.0 - EPS))
    order_pd = np.argsort(pd_te)
    pick_ids = [int(order_pd[int(0.95 * len(pd_te))]), int(order_pd[int(0.50 * len(pd_te))]), int(order_pd[int(0.05 * len(pd_te))])]
    bands = ["high", "medium", "low"]
    cust_sum, cust_det = [], []
    for cid, band in zip(pick_ids, bands):
        tot_pts = base_points
        for c, wi in zip(kept, w):
            sp = specs[c]
            b_idx = int(np.clip(np.searchsorted(sp.edges[1:-1], float(df_te.iloc[cid][c]), side="right"), 0, len(sp.edges) - 2))
            row_b = sp.table.iloc[b_idx]
            pts = -FACTOR * float(wi) * float(row_b["woe"])
            tot_pts += pts
            cust_det.append({"customer_id": cid, "risk_band": band, "variable": c, "bin": row_b["bin"], "woe": float(row_b["woe"]), "points": pts})
        cust_sum.append({"customer_id": cid, "pd": float(pd_te[cid]), "total_score": float(tot_pts), "base_points": float(base_points), "risk_band": band})
    pd.DataFrame(cust_sum).to_csv(tdir / "test_customers_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cust_det).to_csv(tdir / "test_customers_detail.csv", index=False, encoding="utf-8-sig")

    # Vẽ 3 hình R1
    top6 = kept[:6]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8))
    for ax, c in zip(axes.ravel(), top6):
        tbl = specs[c].table
        ax.plot(range(len(tbl)), tbl["woe"], marker="o", color="#1D3557")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xticks(range(len(tbl)))
        ax.set_xticklabels(tbl["bin"], rotation=25, ha="right", fontsize=7.5)
        ax.set_title(f"{c} (IV={specs[c].iv:.3f})", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("WoE")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fdir / "woe_trends.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    colors = ["#9E9E9E" if d else "#2E86AB" for d in iv_df["dropped"]]
    ax.barh(iv_df["variable"][::-1], iv_df["iv"][::-1], color=colors[::-1], edgecolor="black", linewidth=0.5)
    ax.axvline(0.02, color="#D64045", linestyle="--", linewidth=1.0, label="Ngưỡng yếu (0.02)")
    ax.set_xlabel("Information Value (IV)")
    ax.set_title("Xếp hạng IV các biến đưa vào Thẻ điểm tín dụng (R1)", fontweight="bold")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fdir / "iv_bar.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.hist(te_scores[y_te == 0], bins=30, density=True, alpha=0.55, color="#2E86AB", label="Không vỡ nợ (0)")
    ax.hist(te_scores[y_te == 1], bins=30, density=True, alpha=0.55, color="#D64045", label="Vỡ nợ (1)")
    ax.set_xlabel("Điểm tín dụng (Score)")
    ax.set_ylabel("Mật độ")
    ax.set_title("Phân phối điểm tín dụng trên tập Test (R1)", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fdir / "score_distribution.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"\n=== R1 SCORECARD === Factor={FACTOR:.4f}, Offset={OFFSET:.2f}, Base={base_points:.2f}, Test AUC={auc_score(y_te, pd_te):.4f}")
    return {"specs": specs, "kept": kept, "dropped": dropped, "w": w, "b": float(b), "base_points": base_points, "score_table": score_table, "iv_df": iv_df}


# ===========================================================================
# 3. R2: SORTING SMOOTHING METHOD (SSM) & R3: CHÍNH SÁCH CHI PHÍ
# ===========================================================================

def _train_std_models(bundle: Dict[str, object], seed: int, mlp_epochs: int = 40) -> Dict[str, object]:
    from mlp import d_relu, predict_mlp_proba, relu, train_mlp
    from optim_linear import predict_proba_linear, train_logistic_regression

    X_tr, X_val, X_te, fnames = _one_hot_and_scale(bundle["df_tr_eng"], bundle["df_val_eng"], bundle["df_te_eng"], bundle["eng_cols"])
    y_tr, y_val, y_te = bundle["y_tr"], bundle["y_val"], bundle["y_te"]

    res_log = train_logistic_regression(X_tr, y_tr, method="mini-batch", lr=0.05, epochs=40, batch_size=64, alpha=0.01, seed=seed)
    w_log, b_log = res_log["w"], res_log["b"]
    mlp_params, _ = train_mlp(X_tr, y_tr, [X_tr.shape[1], 32, 16, 1], act=relu, d_act=d_relu, method="he", eta=0.05, epochs=mlp_epochs, batch_size=64, lam=0.001, seed=seed)

    return {
        "X_tr": X_tr, "X_val": X_val, "X_te": X_te, "fnames": fnames,
        "w_log": w_log, "b_log": b_log, "mlp_params": mlp_params,
        "val_pd": {"Logistic": predict_proba_linear(X_val, w_log, b_log), "MLP": predict_mlp_proba(X_val, mlp_params, act=relu)},
        "test_pd": {"Logistic": predict_proba_linear(X_te, w_log, b_log), "MLP": predict_mlp_proba(X_te, mlp_params, act=relu)},
    }


def _compute_ssm(y_true: np.ndarray, pd_pred: np.ndarray, n: int = 50, n_bins: int = 10) -> Dict[str, object]:
    order = np.argsort(pd_pred, kind="mergesort")
    y_s, p_s = y_true[order].astype(np.float64), pd_pred[order].astype(np.float64)
    cs = np.r_[0.0, np.cumsum(y_s)]
    idx = np.arange(n, len(y_s) - n)
    p_smooth = (cs[idx + n + 1] - cs[idx - n]) / float(2 * n + 1)
    x_mid = p_s[idx]
    B, A = np.polyfit(x_mid, p_smooth, 1)
    y_hat_lin = A + B * x_mid
    ss_res = float(np.sum((p_smooth - y_hat_lin) ** 2))
    ss_tot = float(np.sum((p_smooth - p_smooth.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, EPS)

    # Reliability bins (equal-count quantiles)
    edges = np.unique(np.quantile(pd_pred, np.linspace(0.0, 1.0, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    bin_id = np.clip(np.searchsorted(edges[1:-1], pd_pred, side="right"), 0, len(edges) - 2)
    rel_rows = [{"bin": b, "count": int((bin_id == b).sum()), "mean_pd": float(pd_pred[bin_id == b].mean()), "mean_y": float(y_true[bin_id == b].mean())} for b in range(len(edges) - 1)]
    return {"x": x_mid, "p_smooth": p_smooth, "A": float(A), "B": float(B), "R2": float(r2), "brier_pd": brier_score(y_true, pd_pred), "brier_smoothed": float(np.mean((x_mid - p_smooth) ** 2)), "reliability": pd.DataFrame(rel_rows)}


def run_r2_ssm(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    mlp_epochs: int = 40,
    n: int = 50,
    verbose: bool = True,
    models: Dict[str, object] | None = None,
    bundle: Dict[str, object] | None = None,
) -> Dict[str, object]:
    used_seed = SEED_BASE + int(group_g) if seed is None else int(seed)
    tdir, fdir = _ensure_dirs(outdir)
    bundle = bundle or _load_data_bundle(data_path, seed=used_seed)
    models = models or _train_std_models(bundle, seed=used_seed, mlp_epochs=mlp_epochs)
    y_te = bundle["y_te"]

    rows, rel_rows = [], []
    ssm_res: Dict[str, Dict[str, object]] = {}
    for name in ("Logistic", "MLP"):
        res = _compute_ssm(y_te, models["test_pd"][name], n=n)
        ssm_res[name] = res
        rows.append({"model": name, "n": n, "N": len(y_te), "n_points": len(res["x"]), "A": res["A"], "B": res["B"], "R2": res["R2"], "Brier_PD": res["brier_pd"], "Brier_smoothed": res["brier_smoothed"], "warning": ""})
        r_df = res["reliability"].copy()
        r_df.insert(0, "model", name)
        rel_rows.append(r_df)

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        axes[0].scatter(res["x"], res["p_smooth"], s=8, alpha=0.4, color="#2E86AB", label="SSM (n=50)")
        xs = np.linspace(0, max(float(res["x"].max()), 0.8), 100)
        axes[0].plot(xs, res["A"] + res["B"] * xs, color="#D64045", linewidth=2.0, label=f"y={res['A']:+.3f}+{res['B']:.3f}x (R²={res['R2']:.4f})")
        axes[0].plot(xs, xs, color="black", linestyle="--", linewidth=1.0, label="y = x")
        axes[0].set_xlabel("PD dự báo"); axes[0].set_ylabel("PD thực làm trơn (P_i)")
        axes[0].set_title(f"(a) SSM — {name}", fontweight="bold"); axes[0].legend(fontsize=8.5); axes[0].grid(alpha=0.3)

        axes[1].plot(r_df["mean_pd"], r_df["mean_y"], marker="o", color="#1D3557", label=f"Brier={res['brier_pd']:.4f}")
        axes[1].plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0, label="Hiệu chỉnh hoàn hảo")
        axes[1].set_xlabel("PD trung bình theo nhóm"); axes[1].set_ylabel("Tỉ lệ vỡ nợ thực tế")
        axes[1].set_title(f"(b) Reliability Diagram — {name}", fontweight="bold"); axes[1].legend(fontsize=8.5); axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fdir / f"r2_ssm_{name.lower()}.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(tdir / "r2_ssm.csv", index=False, encoding="utf-8-sig")
    pd.concat(rel_rows, ignore_index=True).to_csv(tdir / "r2_reliability.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"\n=== R2 SSM ===\n{summary.to_string(index=False)}")
    return {"summary": summary, "ssm": ssm_res}


def run_r3_cost_policy(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
    mlp_epochs: int = 40,
    verbose: bool = True,
    models: Dict[str, object] | None = None,
    bundle: Dict[str, object] | None = None,
) -> Dict[str, object]:
    used_seed = SEED_BASE + int(group_g) if seed is None else int(seed)
    tdir, fdir = _ensure_dirs(outdir)
    bundle = bundle or _load_data_bundle(data_path, seed=used_seed)
    models = models or _train_std_models(bundle, seed=used_seed, mlp_epochs=mlp_epochs)
    y_val, y_te = bundle["y_val"], bundle["y_te"]
    tau_star = c_fp / (c_fp + c_fn)

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    colors = {"Logistic": "#2E86AB", "MLP": "#D64045"}
    for name in ("Logistic", "MLP"):
        tau_emp, _, grid, val_costs = select_threshold_on_val(y_val, models["val_pd"][name], c_fp=c_fp, c_fn=c_fn)
        policies = [("theoretical", tau_star, f"tau* = {tau_star:.4f}"), ("empirical", tau_emp, f"tau_emp = {tau_emp:.4f} (chọn trên Val)"), ("none", 1.0, "baseline: không can thiệp"), ("all", 0.0, "baseline: can thiệp tất cả")]
        for pol, tau, note in policies:
            m = classification_metrics_at_threshold(y_te, models["test_pd"][name], tau, c_fp=c_fp, c_fn=c_fn)
            rows.append({"model": name, "policy": pol, "tau": tau, "n": m["n"], "n_bad": m["n_bad"], "n_good": m["n_good"], "cost": m["cost"], "cost_per_customer": m["cost_per_customer"], "FN": m["FN"], "FP": m["FP"], "TP": m["TP"], "TN": m["TN"], "precision": m["precision"], "recall": m["recall"], "intervention_rate": m["intervention_rate"], "miss_rate": m["miss_rate"], "note": note})

        # Đường chiến lược trên Test & đường chi phí trên Val
        taus_s = np.linspace(0.01, 0.99, 99)
        ir, mr = zip(*[(classification_metrics_at_threshold(y_te, models["test_pd"][name], t)["intervention_rate"], classification_metrics_at_threshold(y_te, models["test_pd"][name], t)["miss_rate"]) for t in taus_s])
        axes[0].plot(ir, mr, color=colors[name], linewidth=2.0, label=name)
        axes[1].plot(grid, val_costs / len(y_val), color=colors[name], linewidth=2.0, label=f"{name} (tau_emp={tau_emp:.3f})")

    axes[0].set_xlabel("Tỉ lệ khách hàng bị can thiệp"); axes[0].set_ylabel("Tỉ lệ vỡ nợ bị bỏ sót (Miss rate)")
    axes[0].set_title("(a) Đường chiến lược can thiệp (Test)", fontweight="bold"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].axvline(tau_star, color="black", linestyle="--", label=f"tau* = {tau_star:.3f}")
    axes[1].set_xlabel("Ngưỡng quyết định τ"); axes[1].set_ylabel("Chi phí bình quân / khách hàng (Val)")
    axes[1].set_title("(b) Chi phí kỳ vọng theo ngưỡng (Val)", fontweight="bold"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fdir / "r3_strategy.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(tdir / "r3_cost.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"\n=== R3 COST POLICY === tau*={tau_star:.4f}\n{summary[['model','policy','tau','cost','intervention_rate','miss_rate']].to_string(index=False)}")
    return {"summary": summary, "tau_star": tau_star}


# ===========================================================================
# 4. R4: GIẢI THÍCH (XAI) & CÔNG BẰNG (FAIRNESS)
# ===========================================================================

def run_r4_explain_fair(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    k_customers: int = 5,
    verbose: bool = True,
    r1_res: Dict[str, object] | None = None,
    models: Dict[str, object] | None = None,
    bundle: Dict[str, object] | None = None,
) -> Dict[str, object]:
    from mlp import backward, forward, predict_mlp_proba, relu, d_relu, train_mlp
    from optim_linear import predict_proba_linear, train_logistic_regression

    used_seed = SEED_BASE + int(group_g) if seed is None else int(seed)
    tdir, fdir = _ensure_dirs(outdir)
    bundle = bundle or _load_data_bundle(data_path, seed=used_seed)
    r1_res = r1_res or run_r1_scorecard(data_path, outdir, group_g=group_g, seed=used_seed, verbose=False)
    models = models or _train_std_models(bundle, seed=used_seed)

    df_tr, df_val, df_te = bundle["df_tr_eng"], bundle["df_val_eng"], bundle["df_te_eng"]
    y_tr, y_val, y_te = bundle["y_tr"], bundle["y_val"], bundle["y_te"]

    # (a) 5 khách hàng rủi ro cao nhất từ thẻ điểm & đối chiếu gradient*input của MLP
    specs, kept, w_sc, b_sc = r1_res["specs"], r1_res["kept"], r1_res["w"], r1_res["b"]
    X_te_w = _transform_woe(df_te, specs, kept)
    pd_sc = _sigmoid(X_te_w @ w_sc + b_sc)
    top_ids = np.argsort(-pd_sc, kind="mergesort")[:k_customers]

    # Gradient * input cho MLP trên mẫu top_ids
    X_te_std = models["X_te"]
    fnames = models["fnames"]
    mlp_params = models["mlp_params"]
    Z_top, cache = forward(X_te_std[top_ids], mlp_params, act=relu)
    # Truyền ngược ∂Z_out/∂X = W^(1)^T (delta^(1))
    delta = np.ones((len(top_ids), 1), dtype=np.float64)
    for l in range(len(mlp_params) - 1, -1, -1):
        W_l = mlp_params[l][0]
        if l < len(mlp_params) - 1:
            delta = delta * d_relu(cache[l][0])
        delta = delta @ W_l
    attr_mlp = np.abs(delta * X_te_std[top_ids])

    reason_rows = []
    for row_i, cid in enumerate(top_ids):
        sc_items = []
        tot_pts = float(r1_res["base_points"])
        for c, wi in zip(kept, w_sc):
            sp = specs[c]
            bi = int(np.clip(np.searchsorted(sp.edges[1:-1], float(df_te.iloc[cid][c]), side="right"), 0, len(sp.edges) - 2))
            rb = sp.table.iloc[bi]
            pts = -FACTOR * float(wi) * float(rb["woe"])
            max_p = float((-FACTOR * float(wi) * sp.table["woe"]).max())
            tot_pts += pts
            sc_items.append((c, rb["bin"], pts, max_p, max_p - pts))
        sc_items.sort(key=lambda t: t[4], reverse=True)
        sc_top3 = [t[0] for t in sc_items[:3]]

        # Top 3 đặc trưng MLP (gom One-Hot về tên gốc nếu cần)
        mlp_scores: Dict[str, float] = {}
        for fn, val in zip(fnames, attr_mlp[row_i]):
            base_fn = fn.split("_")[0] if fn.startswith(("SEX_", "EDUCATION_", "MARRIAGE_")) else fn
            mlp_scores[base_fn] = mlp_scores.get(base_fn, 0.0) + float(val)
        mlp_top3 = [k for k, _ in sorted(mlp_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]]
        ov = len(set(sc_top3) & set(mlp_top3))
        for rk, (c, b_lbl, pts, max_p, lost) in enumerate(sc_items[:3], start=1):
            c_vi = VAR_VI.get(c, c)
            reason_rows.append({
                "customer_id": int(cid), "rank": rk, "pd": float(pd_sc[cid]), "total_score": tot_pts,
                "variable": c, "variable_vi": c_vi, "bin": b_lbl, "points": pts, "max_points": max_p, "points_lost": lost,
                "reason_vi": f"{c_vi} = {b_lbl} chỉ đạt {pts:.2f}/{max_p:.2f} điểm, mất {lost:.2f} điểm",
                "scorecard_top3": "|".join(sc_top3), "mlp_top3": "|".join(mlp_top3),
                "overlap_count": ov, "overlap_ratio": ov / 3.0, "y_true": int(y_te[cid]),
            })
    reason_df = pd.DataFrame(reason_rows)
    reason_df.to_csv(tdir / "r4_reasons.csv", index=False, encoding="utf-8-sig")

    # (b) Fairness: So sánh có và không dùng SEX, MARRIAGE, AGE
    sex_te = df_te["SEX"].to_numpy(dtype=int)
    X_tr_ns, X_val_ns, X_te_ns, fnames_ns = _one_hot_and_scale(df_tr, df_val, df_te, bundle["eng_cols"], drop_cols=SENSITIVE_COLS)
    res_ns = train_logistic_regression(X_tr_ns, y_tr, method="mini-batch", lr=0.05, epochs=40, batch_size=64, alpha=0.01, seed=used_seed)
    w_ns, b_ns = res_ns["w"], res_ns["b"]
    mlp_ns, _ = train_mlp(X_tr_ns, y_tr, [X_tr_ns.shape[1], 32, 16, 1], act=relu, d_act=d_relu, method="he", eta=0.05, epochs=40, batch_size=64, lam=0.001, seed=used_seed)

    fair_variants = [
        ("Logistic", "before", models["val_pd"]["Logistic"], models["test_pd"]["Logistic"]),
        ("Logistic", "after", predict_proba_linear(X_val_ns, w_ns, b_ns), predict_proba_linear(X_te_ns, w_ns, b_ns)),
        ("MLP", "before", models["val_pd"]["MLP"], models["test_pd"]["MLP"]),
        ("MLP", "after", predict_mlp_proba(X_val_ns, mlp_ns, act=relu), predict_mlp_proba(X_te_ns, mlp_ns, act=relu)),
    ]
    fair_rows = []
    for m_name, var_name, p_val, p_te in fair_variants:
        tau, _, _, _ = select_threshold_on_val(y_val, p_val, c_fp=C_FP_DEFAULT, c_fn=C_FN_DEFAULT)
        all_auc = auc_score(y_te, p_te)
        grp_stats = {}
        for sx in (1, 2):
            m = sex_te == sx
            cm = classification_metrics_at_threshold(y_te[m], p_te[m], tau)
            fpr_g = cm["FP"] / max(cm["FP"] + cm["TN"], 1)
            tpr_g = cm["TP"] / max(cm["TP"] + cm["FN"], 1)
            grp_stats[sx] = (cm["intervention_rate"], tpr_g, fpr_g)
            fair_rows.append({"model": m_name, "variant": var_name, "group": f"SEX={sx}", "n": cm["n"], "n_bad": cm["n_bad"], "n_good": cm["n_good"], "auc": auc_score(y_te[m], p_te[m]), "flag_rate": cm["intervention_rate"], "miss_rate": cm["miss_rate"], "fpr": fpr_g, "tpr": tpr_g, "tau": tau, "overall_auc": all_auc, "demographic_parity_diff": np.nan, "equal_opportunity_diff": np.nan, "fpr_diff": np.nan})
        cm_all = classification_metrics_at_threshold(y_te, p_te, tau)
        fair_rows.append({"model": m_name, "variant": var_name, "group": "diff", "n": cm_all["n"], "n_bad": cm_all["n_bad"], "n_good": cm_all["n_good"], "auc": all_auc, "flag_rate": cm_all["intervention_rate"], "miss_rate": np.nan, "fpr": np.nan, "tpr": np.nan, "tau": tau, "overall_auc": all_auc, "demographic_parity_diff": abs(grp_stats[1][0] - grp_stats[2][0]), "equal_opportunity_diff": abs(grp_stats[1][1] - grp_stats[2][1]), "fpr_diff": abs(grp_stats[1][2] - grp_stats[2][2])})
    fair_df = pd.DataFrame(fair_rows)
    fair_df.to_csv(tdir / "r4_fairness.csv", index=False, encoding="utf-8-sig")

    # Tương quan proxy trên Train giữa các biến còn lại với SEX, MARRIAGE, AGE
    proxy_rows = []
    for s_col in SENSITIVE_COLS:
        s_vals = df_tr[s_col].to_numpy(dtype=np.float64)
        for j, fn in enumerate(fnames_ns):
            x_v = X_tr_ns[:, j]
            if s_col == "MARRIAGE":
                cats = df_tr[s_col].to_numpy()
                mu_all = x_v.mean()
                ss_tot = float(np.sum((x_v - mu_all) ** 2))
                ss_bet = float(sum((cats == c).sum() * (x_v[cats == c].mean() - mu_all) ** 2 for c in np.unique(cats)))
                val, met = float(np.sqrt(ss_bet / max(ss_tot, EPS))), "eta"
            else:
                r = float(np.corrcoef(s_vals, x_v)[0, 1]) if np.std(x_v) > 1e-12 else 0.0
                val, met = r, "pearson_r"
            proxy_rows.append({"sensitive": s_col, "feature": fn, "metric": met, "correlation": val, "abs_correlation": abs(val)})
    proxy_df = pd.DataFrame(proxy_rows).sort_values(["sensitive", "abs_correlation"], ascending=[True, False]).reset_index(drop=True)
    proxy_df.to_csv(tdir / "r4_proxy.csv", index=False, encoding="utf-8-sig")

    # Vẽ 3 hình R4
    top_loss = reason_df.groupby("variable")["points_lost"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.barh(top_loss.index, top_loss.values, color="#E76F51", edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Tổng điểm bị kéo xuống (5 khách hàng PD cao nhất)")
    ax.set_title("Nguyên nhân kéo điểm xuống hàng đầu từ Thẻ điểm (R4a)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(fdir / "r4_reasons.png", dpi=250, bbox_inches="tight"); plt.close(fig)

    sub_f = fair_df[fair_df["group"] != "diff"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for ax, col_m, ttl in zip(axes, ["flag_rate", "miss_rate"], ["Tỉ lệ bị gắn cờ (Flag rate)", "Tỉ lệ bỏ sót vỡ nợ (Miss rate)"]):
        piv = sub_f.pivot(index="model", columns=["variant", "group"], values=col_m)
        piv.plot(kind="bar", ax=ax, rot=0)
        ax.set_title(ttl, fontweight="bold"); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7.2)
    fig.tight_layout(); fig.savefig(fdir / "r4_fairness.png", dpi=250, bbox_inches="tight"); plt.close(fig)

    top_px = proxy_df.groupby("sensitive").head(5)
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.barh([f"{r['sensitive']} ~ {r['feature']}" for _, r in top_px.iloc[::-1].iterrows()], top_px["abs_correlation"].iloc[::-1], color="#457B9D", edgecolor="black", linewidth=0.5)
    ax.set_xlabel("|Tương quan| với thuộc tính nhạy cảm (Train)")
    ax.set_title("Top biến đại diện (Proxy) còn lại sau khi bỏ SEX, MARRIAGE, AGE", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(fdir / "r4_proxy.png", dpi=250, bbox_inches="tight"); plt.close(fig)

    if verbose:
        print(f"\n=== R4 EXPLAIN & FAIRNESS === Overlap Top-3={reason_df.drop_duplicates('customer_id')['overlap_ratio'].mean():.2%}")
    return {"reason_df": reason_df, "fair_df": fair_df, "proxy_df": proxy_df}


# ===========================================================================
# 5. B9: ĐÁNH GIÁ TỔNG HỢP TẬP TEST (1 LẦN), BOOTSTRAP, 10 LỖI & PSI
# ===========================================================================

def run_final_eval(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    n_boot: int = 1000,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
    verbose: bool = True,
    r1_res: Dict[str, object] | None = None,
    models: Dict[str, object] | None = None,
    bundle: Dict[str, object] | None = None,
) -> Dict[str, object]:
    if _EVAL_STATE["consumed"]:
        raise RuntimeError("run_final_eval chỉ được phép chạy 1 lần trên tập Test.")
    _EVAL_STATE["consumed"] = True

    from mlp import predict_mlp_proba, relu
    from optim_linear import predict_proba_linear, train_logistic_regression
    from perceptron import perceptron_train, pocket_train

    used_seed = SEED_BASE + int(group_g) if seed is None else int(seed)
    tdir, fdir = _ensure_dirs(outdir)
    bundle = bundle or _load_data_bundle(data_path, seed=used_seed)
    r1_res = r1_res or run_r1_scorecard(data_path, outdir, group_g=group_g, seed=used_seed, verbose=False)
    models = models or _train_std_models(bundle, seed=used_seed)

    df_tr_eng, df_val_eng, df_te_eng = bundle["df_tr_eng"], bundle["df_val_eng"], bundle["df_te_eng"]
    y_tr, y_val, y_te = bundle["y_tr"], bundle["y_val"], bundle["y_te"]

    # 1) Majority baseline
    p_maj_tr = np.zeros_like(y_tr, dtype=np.float64)
    p_maj_val = np.zeros_like(y_val, dtype=np.float64)
    p_maj_te = np.zeros_like(y_te, dtype=np.float64)

    # 2) Logistic (biến gốc)
    X_tr_o, X_val_o, X_te_o, _ = _one_hot_and_scale(bundle["df_tr_raw"], bundle["df_val_raw"], bundle["df_te_raw"], bundle["orig_cols"])
    res_o = train_logistic_regression(X_tr_o, y_tr, method="mini-batch", lr=0.05, epochs=40, batch_size=64, alpha=0.01, seed=used_seed)
    w_o, b_o = res_o["w"], res_o["b"]

    # 3) Logistic (WoE)
    specs, kept, w_sc, b_sc = r1_res["specs"], r1_res["kept"], r1_res["w"], r1_res["b"]
    X_tr_w, X_val_w, X_te_w = _transform_woe(df_tr_eng, specs, kept), _transform_woe(df_val_eng, specs, kept), _transform_woe(df_te_eng, specs, kept)

    # 4) PLA & Pocket
    y_tr_pm = np.where(y_tr == 1, 1, -1)
    res_pla = perceptron_train(models["X_tr"], y_tr_pm, max_epochs=20, lr=1.0, shuffle=True, seed=used_seed)
    w_pla, b_pla = res_pla["w"], res_pla["b"]
    res_pkt = pocket_train(models["X_tr"], y_tr_pm, max_epochs=20, lr=1.0, shuffle=True, seed=used_seed)
    w_pkt, b_pkt = res_pkt["w"], res_pkt["b"]

    specs_eval = [
        ("Majority baseline", "probability", p_maj_tr, p_maj_val, p_maj_te, 0.5, "luật đa số 0.5"),
        ("Logistic (biến gốc)", "probability", predict_proba_linear(X_tr_o, w_o, b_o), predict_proba_linear(X_val_o, w_o, b_o), predict_proba_linear(X_te_o, w_o, b_o), None, "chọn trên Val (C_FN=5, C_FP=1)"),
        ("Logistic (biến mới)", "probability", predict_proba_linear(models["X_tr"], models["w_log"], models["b_log"]), models["val_pd"]["Logistic"], models["test_pd"]["Logistic"], None, "chọn trên Val (C_FN=5, C_FP=1)"),
        ("Logistic WoE", "probability", _sigmoid(X_tr_w @ w_sc + b_sc), _sigmoid(X_val_w @ w_sc + b_sc), _sigmoid(X_te_w @ w_sc + b_sc), None, "chọn trên Val (C_FN=5, C_FP=1)"),
        ("PLA", "margin", models["X_tr"] @ w_pla + b_pla, models["X_val"] @ w_pla + b_pla, models["X_te"] @ w_pla + b_pla, None, "chọn trên Val (C_FN=5, C_FP=1)"),
        ("Pocket", "margin", models["X_tr"] @ w_pkt + b_pkt, models["X_val"] @ w_pkt + b_pkt, models["X_te"] @ w_pkt + b_pkt, None, "chọn trên Val (C_FN=5, C_FP=1)"),
        ("MLP", "probability", predict_mlp_proba(models["X_tr"], models["mlp_params"], act=relu), models["val_pd"]["MLP"], models["test_pd"]["MLP"], None, "chọn trên Val (C_FN=5, C_FP=1)"),
    ]

    summary_rows, roc_curves = [], []
    test_scores_map: Dict[str, np.ndarray] = {}
    val_aucs: Dict[str, float] = {}
    best_tau_map: Dict[str, float] = {}
    for name, kind, s_tr, s_val, s_te, fixed_tau, note in specs_eval:
        tau = float(fixed_tau) if fixed_tau is not None else select_threshold_on_val(y_val, s_val, c_fp=c_fp, c_fn=c_fn, kind=kind)[0]
        auc_te, ci_lo, ci_hi = bootstrap_auc_ci(y_te, s_te, n_boot=n_boot, seed=used_seed)
        cm = classification_metrics_at_threshold(y_te, s_te, tau, c_fp=c_fp, c_fn=c_fn)
        v_auc = auc_score(y_val, s_val)
        val_aucs[name] = v_auc
        test_scores_map[name] = s_te
        best_tau_map[name] = tau
        fpr, tpr, _ = roc_curve_points(y_te, s_te)
        roc_curves.append((name, fpr, tpr, auc_te))
        summary_rows.append({
            "model": name, "kind": kind, "tau": tau, "n_test": cm["n"], "n_bad": cm["n_bad"], "n_good": cm["n_good"],
            "auc": auc_te, "gini": gini_from_auc(auc_te), "ks": ks_statistic(y_te, s_te),
            "log_loss": log_loss_score(y_te, s_te) if kind == "probability" else np.nan,
            "brier": brier_score(y_te, s_te) if kind == "probability" else np.nan,
            "precision": cm["precision"], "recall": cm["recall"], "f1": cm["f1"], "accuracy": cm["accuracy"],
            "intervention_rate": cm["intervention_rate"], "miss_rate": cm["miss_rate"],
            "auc_ci_low": ci_lo, "auc_ci_high": ci_hi, "bootstrap_n": n_boot,
            "val_auc": v_auc, "train_auc": auc_score(y_tr, s_tr), "threshold_note": note,
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(tdir / "test_summary.csv", index=False, encoding="utf-8-sig")

    # Paired bootstrap giữa 2 mô hình có Val AUC cao nhất
    top2 = sorted([(n, v) for n, v in val_aucs.items() if n != "Majority baseline"], key=lambda x: x[1], reverse=True)[:2]
    m_a, m_b = top2[0][0], top2[1][0]
    pb = paired_bootstrap_auc_diff(y_te, test_scores_map[m_a], test_scores_map[m_b], n_boot=n_boot, seed=used_seed)
    pd.DataFrame([{"model_a": m_a, "model_b": m_b, "auc_a": pb["auc_a"], "auc_b": pb["auc_b"], "diff_obs": pb["diff_obs"], "diff_mean": pb["diff_mean"], "ci_low": pb["ci_low"], "ci_high": pb["ci_high"], "p_value": pb["p_value"], "n_boot": n_boot, "selection": "2 mô hình AUC Val cao nhất"}]).to_csv(tdir / "bootstrap_paired.csv", index=False, encoding="utf-8-sig")

    # Phân tích 10 lỗi (5 FP + 5 FN tự tin nhất của mô hình tốt nhất)
    best_s, best_tau = test_scores_map[m_a], best_tau_map[m_a]
    pred_best = (best_s >= best_tau).astype(int)
    fp_ids = np.flatnonzero((pred_best == 1) & (y_te == 0))
    fn_ids = np.flatnonzero((pred_best == 0) & (y_te == 1))
    fp_pick = fp_ids[np.argsort(-best_s[fp_ids])[:5]]
    fn_pick = fn_ids[np.argsort(best_s[fn_ids])[:5]]
    lim_med = float(df_te_eng["LIMIT_BAL"].median())
    err_rows = []
    for etype, ids in [("FP", fp_pick), ("FN", fn_pick)]:
        for rk, cid in enumerate(ids, start=1):
            r = df_te_eng.iloc[cid]
            if r["TOTAL_DELAY_MONTHS"] >= 2 or r["PAY_0"] >= 1:
                grp = "Lịch sử trễ hạn"
            elif r["DEBT_TREND_6M"] > 0 and r["LIMIT_BAL"] >= lim_med:
                grp = "Dư nợ tăng gần đây"
            elif r["PAY_AMT1"] <= 500:
                grp = "Thanh toán thấp"
            else:
                grp = "Khác"
            err_rows.append({"customer_id": int(cid), "error_type": etype, "rank": rk, "y_true": int(y_te[cid]), "score": float(best_s[cid]), "tau": best_tau, "confidence": abs(float(best_s[cid]) - best_tau), "TOTAL_DELAY_MONTHS": float(r["TOTAL_DELAY_MONTHS"]), "PAY_0": float(r["PAY_0"]), "PAY_AMT1": float(r["PAY_AMT1"]), "CONSECUTIVE_DELAY_RECENT": float(r["CONSECUTIVE_DELAY_RECENT"]), "LIMIT_BAL": float(r["LIMIT_BAL"]), "reason_group": grp})
    err_df = pd.DataFrame(err_rows)
    grp_df = err_df.groupby(["error_type", "reason_group"]).size().reset_index(name="count")
    err_df = err_df.merge(grp_df.rename(columns={"count": "group_count"}), on=["error_type", "reason_group"], how="left")
    err_df.to_csv(tdir / "errors_10.csv", index=False, encoding="utf-8-sig")
    grp_df.to_csv(tdir / "error_groups.csv", index=False, encoding="utf-8-sig")

    # PSI giám sát trôi dữ liệu (Train vs Test)
    psi_rows = []
    psi_pd, nb_pd = population_stability_index(models["val_pd"]["MLP"], test_scores_map["MLP"])
    psi_rows.append({"variable": "PD", "kind": "PD", "source_model": "MLP", "psi": psi_pd, "interpretation": _psi_label(psi_pd), "n_bins": nb_pd})
    for col in ("TOTAL_DELAY_MONTHS", "PAY_0", "PAY_AMT1", "CONSECUTIVE_DELAY_RECENT", "LIMIT_BAL"):
        pv, nb = population_stability_index(df_tr_eng[col].to_numpy(), df_te_eng[col].to_numpy())
        psi_rows.append({"variable": col, "kind": "feature", "source_model": "-", "psi": pv, "interpretation": _psi_label(pv), "n_bins": nb})
    pd.DataFrame(psi_rows).to_csv(tdir / "psi.csv", index=False, encoding="utf-8-sig")

    # Vẽ 2 hình B9
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for name, fpr, tpr, auc_v in roc_curves:
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC={auc_v:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.0)
    ax.set_xlabel("False Positive Rate (FPR)"); ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("Đường cong ROC các mô hình trên tập Test (B9.1)", fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fdir / "roc_all.png", dpi=250, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.hist(pb["samples"], bins=30, color="#2A9D8F", alpha=0.75, edgecolor="black", linewidth=0.4)
    ax.axvline(pb["diff_obs"], color="#D64045", linewidth=2.0, label=f"diff={pb['diff_obs']:+.4f}")
    ax.axvline(pb["ci_low"], color="black", linestyle="--", linewidth=1.2, label=f"95% CI [{pb['ci_low']:+.4f}, {pb['ci_high']:+.4f}]")
    ax.axvline(pb["ci_high"], color="black", linestyle="--", linewidth=1.2)
    ax.set_xlabel(f"Chênh lệch AUC ({m_a} − {m_b})"); ax.set_ylabel("Tần suất")
    ax.set_title("Kiểm định Bootstrap ghép cặp trên tập Test", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fdir / "bootstrap_diff.png", dpi=250, bbox_inches="tight"); plt.close(fig)

    if verbose:
        print(f"\n=== TEST SUMMARY (B9.1) ===\n{summary[['model','auc','gini','ks','tau','auc_ci_low','auc_ci_high']].to_string(index=False)}")
    return {"summary": summary, "paired_bootstrap": pb, "errors": err_df}


def run_all_tv4(
    data_path: str | Path = "default of credit card clients.xls",
    outdir: str | Path = ".",
    group_g: int = 10,
    seed: int | None = None,
    n_boot: int = 1000,
    c_fp: float = C_FP_DEFAULT,
    c_fn: float = C_FN_DEFAULT,
    verbose: bool = True,
    save_txt: bool = False,
) -> Dict[str, object]:
    """Chạy trọn bộ phần Thành viên 4: R1 → R2 → R3 → R4 → Đánh giá Test (1 lần)."""
    _EVAL_STATE["consumed"] = False
    used_seed = SEED_BASE + int(group_g) if seed is None else int(seed)
    bundle = _load_data_bundle(data_path, seed=used_seed)
    models = _train_std_models(bundle, seed=used_seed)

    r1 = run_r1_scorecard(data_path=data_path, outdir=outdir, group_g=group_g, seed=used_seed, verbose=verbose)
    r2 = run_r2_ssm(data_path=data_path, outdir=outdir, group_g=group_g, seed=used_seed, verbose=verbose, models=models, bundle=bundle)
    r3 = run_r3_cost_policy(data_path=data_path, outdir=outdir, group_g=group_g, seed=used_seed, c_fp=c_fp, c_fn=c_fn, verbose=verbose, models=models, bundle=bundle)
    r4 = run_r4_explain_fair(data_path=data_path, outdir=outdir, group_g=group_g, seed=used_seed, verbose=verbose, r1_res=r1, models=models, bundle=bundle)
    final = run_final_eval(data_path=data_path, outdir=outdir, group_g=group_g, seed=used_seed, n_boot=n_boot, c_fp=c_fp, c_fn=c_fn, verbose=verbose, r1_res=r1, models=models, bundle=bundle)
    return {"r1": r1, "r2": r2, "r3": r3, "r4": r4, "final": final}


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá Test tổng hợp R1–R4 & B9")
    parser.add_argument("--all", action="store_true", help="Chạy trọn bộ R1–R4 & B9")
    parser.add_argument("--data", default="default of credit card clients.xls")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--boot", type=int, default=1000)
    args = parser.parse_args()
    if args.all:
        run_all_tv4(data_path=args.data, outdir=args.outdir, group_g=args.group, seed=args.seed, n_boot=args.boot, verbose=True)
    else:
        run_final_eval(data_path=args.data, outdir=args.outdir, group_g=args.group, seed=args.seed, n_boot=args.boot, verbose=True)


if __name__ == "__main__":
    main()
