"""
features.py - Khối B6: Xây dựng đặc trưng nghiệp vụ, tự cài đặt PCA (6 BILL_AMT, 6 PAY_AMT, 12 kết hợp)
& LDA hai lớp bằng NumPy, chọn đặc trưng 3 họ (IV, SFS, L1) và đối chiếu hiệu năng B6.5 (3 hạt giống,
gắn hiện tượng Hughes).
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import linalg as scipy_linalg
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SklearnLDA
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from data_prep import (
    BILL_AMT_COLS,
    CATEGORICAL_COLS,
    DEFAULT_GROUP_G,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
    RAW_FEATURE_COLS,
    encode_and_scale_split,
    prepare_data_bundle,
)
from mlp import d_relu, predict_mlp_proba, relu, train_mlp
from optim_linear import predict_proba_linear, train_logistic_regression

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

PCA_12_COLS = BILL_AMT_COLS + PAY_AMT_COLS

ENGINEERED_FEATURE_META = {
    "UTIL_1": ("Tỉ lệ sử dụng hạn mức tháng 1", "BILL_AMT1 / LIMIT_BAL", "Tỉ lệ"),
    "UTIL_AVG_6M": ("Tỉ lệ sử dụng hạn mức TB 6 tháng", "mean(BILL_AMT1..6) / LIMIT_BAL", "Tỉ lệ"),
    "UTIL_MAX_6M": ("Tỉ lệ sử dụng hạn mức tối đa 6 tháng", "max(BILL_AMT1..6) / LIMIT_BAL", "Tỉ lệ"),
    "PAY_RATIO_1": ("Tỉ lệ thanh toán kỳ 1 (cắt ngoại lai Train)", "clip(PAY_AMT1 / BILL_AMT2, 0, cap_1)", "Tỉ lệ"),
    "PAY_RATIO_2": ("Tỉ lệ thanh toán kỳ 2 (cắt ngoại lai Train)", "clip(PAY_AMT2 / BILL_AMT3, 0, cap_2)", "Tỉ lệ"),
    "PAY_RATIO_3": ("Tỉ lệ thanh toán kỳ 3 (cắt ngoại lai Train)", "clip(PAY_AMT3 / BILL_AMT4, 0, cap_3)", "Tỉ lệ"),
    "PAY_RATIO_4": ("Tỉ lệ thanh toán kỳ 4 (cắt ngoại lai Train)", "clip(PAY_AMT4 / BILL_AMT5, 0, cap_4)", "Tỉ lệ"),
    "PAY_RATIO_5": ("Tỉ lệ thanh toán kỳ 5 (cắt ngoại lai Train)", "clip(PAY_AMT5 / BILL_AMT6, 0, cap_5)", "Tỉ lệ"),
    "PAY_RATIO_AVG_5M": ("Tỉ lệ thanh toán trung bình 5 kỳ", "mean(PAY_RATIO_1..5)", "Tỉ lệ"),
    "TOTAL_DELAY_MONTHS": ("Tổng số tháng chậm trả trong 6 kỳ", "sum(PAY_x > 0)", "Tỉ lệ"),
    "MAX_DELAY_MONTHS": ("Mức chậm trả lớn nhất 6 kỳ", "max(PAY_0, PAY_2..PAY_6)", "Thứ tự"),
    "CONSECUTIVE_DELAY_RECENT": ("Số tháng chậm trả liên tiếp gần nhất", "chuỗi liên tiếp PAY_x > 0 từ PAY_0", "Tỉ lệ"),
    "DEBT_TREND_6M": ("Xu hướng dư nợ 6 kỳ (hệ số góc OLS)", "slope(BILL_AMT6..1 theo t=1..6)", "Khoảng"),
    "DEBT_TREND_RATIO": ("Xu hướng dư nợ chuẩn hóa theo hạn mức", "DEBT_TREND_6M / LIMIT_BAL", "Tỉ lệ"),
}


def _make_l1_logistic(C: float, seed: int, max_iter: int = 1000) -> LogisticRegression:
    """Khởi tạo LogisticRegression L1 tương thích sạch với cả sklearn < 1.8 và >= 1.8."""
    sig = inspect.signature(LogisticRegression.__init__).parameters
    penalty_param = sig.get("penalty")
    if penalty_param is not None and penalty_param.default == "deprecated":
        return LogisticRegression(
            l1_ratio=1.0, solver="liblinear", C=C, max_iter=max_iter, random_state=seed
        )
    return LogisticRegression(
        penalty="l1", solver="liblinear", C=C, max_iter=max_iter, random_state=seed
    )


def calc_fisher_score(x: np.ndarray, y: np.ndarray) -> float:
    """Tính tiêu chí Fisher F = (mu1 - mu0)^2 / (var1 + var0) cho phân loại hai lớp."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    x1 = x_arr[y_arr == 1]
    x0 = x_arr[y_arr == 0]
    if len(x1) == 0 or len(x0) == 0:
        return 0.0
    var_sum = float(x1.var(ddof=0) + x0.var(ddof=0))
    if var_sum <= 1e-15:
        return 0.0
    return float(((x1.mean() - x0.mean()) ** 2) / var_sum)


def interpret_iv(iv: float) -> str:
    """Phân loại sức mạnh dự báo theo chuẩn Siddiqi."""
    if iv < 0.02:
        return "Không hữu ích (<0.02)"
    if iv < 0.10:
        return "Yếu (0.02–0.10)"
    if iv < 0.30:
        return "Trung bình (0.10–0.30)"
    if iv < 0.50:
        return "Mạnh (0.30–0.50)"
    return "Rất mạnh (≥0.50)"


def compute_woe_iv(
    x: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    is_categorical: bool = False,
    n_bins: int = 10,
    eps: float = 0.5,
) -> tuple[float, pd.DataFrame]:
    """Tính WoE và IV (chỉ gọi trên tập Huấn luyện để chống rò rỉ dữ liệu)."""
    s_x = pd.Series(x).reset_index(drop=True)
    s_y = pd.Series(y).astype(int).reset_index(drop=True)

    if is_categorical or s_x.nunique(dropna=False) <= 12:
        bins = s_x.astype(str)
    else:
        try:
            bins = pd.qcut(s_x, q=n_bins, duplicates="drop").astype(str)
        except ValueError:
            bins = pd.cut(s_x, bins=min(n_bins, max(int(s_x.nunique()), 1))).astype(str)

    grouped = pd.DataFrame({"bin": bins, "y": s_y}).groupby("bin", observed=False)["y"]
    agg = grouped.agg(total="count", bad="sum").reset_index()
    agg["good"] = agg["total"] - agg["bad"]

    total_good = float(agg["good"].sum())
    total_bad = float(agg["bad"].sum())
    k = max(len(agg), 1)

    agg["good_dist"] = (agg["good"] + eps) / (total_good + eps * k)
    agg["bad_dist"] = (agg["bad"] + eps) / (total_bad + eps * k)
    agg["woe"] = np.log(agg["good_dist"] / agg["bad_dist"])
    agg["iv_bin"] = (agg["good_dist"] - agg["bad_dist"]) * agg["woe"]
    return float(agg["iv_bin"].sum()), agg


def evaluate_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Tính bộ thước đo chuẩn rủi ro tín dụng: ROC-AUC, Gini, KS, Log-loss, Brier."""
    y_t = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-12, 1.0 - 1e-12)
    auc = float(roc_auc_score(y_t, p))
    fpr, tpr, _ = roc_curve(y_t, p)
    ks = float(np.max(tpr - fpr))
    return {
        "roc_auc": auc,
        "gini": float(2.0 * auc - 1.0),
        "ks": ks,
        "log_loss": float(log_loss(y_t, p)),
        "brier": float(brier_score_loss(y_t, p)),
    }


def analyze_original_features(df_tr: pd.DataFrame, y_tr: np.ndarray) -> pd.DataFrame:
    """Tính thang đo, chỉ số Fisher và IV của toàn bộ 23 biến gốc trên tập Train."""
    scale_map = {
        "LIMIT_BAL": "Tỉ lệ",
        "SEX": "Định danh",
        "EDUCATION": "Định danh",
        "MARRIAGE": "Định danh",
        "AGE": "Tỉ lệ",
    }
    for c in PAY_STATUS_COLS:
        scale_map[c] = "Thứ tự"
    for c in BILL_AMT_COLS + PAY_AMT_COLS:
        scale_map[c] = "Tỉ lệ"

    rows = []
    for col in RAW_FEATURE_COLS:
        is_cat = col in CATEGORICAL_COLS or col in PAY_STATUS_COLS
        fisher = calc_fisher_score(df_tr[col].values, y_tr)
        iv, _ = compute_woe_iv(df_tr[col].values, y_tr, is_categorical=is_cat, n_bins=10)
        rows.append(
            {
                "Ten_Bien": col,
                "Thang_Do": scale_map[col],
                "Fisher_Score": round(fisher, 6),
                "IV": round(iv, 6),
                "Muc_Manh_IV": interpret_iv(iv),
            }
        )
    out = pd.DataFrame(rows).sort_values("IV", ascending=False).reset_index(drop=True)
    out["Hang_IV"] = np.arange(1, len(out) + 1)
    return out


def verify_payment_alignment(df_tr: pd.DataFrame) -> pd.DataFrame:
    """Kiểm chứng giả định khoản trả tháng t (PAY_AMTk) thanh toán cho sao kê tháng t+1 (BILL_AMT{k+1})."""
    rows = []
    for k in range(1, 6):
        pay_col = f"PAY_AMT{k}"
        bill_same = f"BILL_AMT{k}"
        bill_prev = f"BILL_AMT{k + 1}"
        status_col = "PAY_0" if k == 1 else f"PAY_{k}"

        r_same = float(df_tr[pay_col].corr(df_tr[bill_same], method="pearson"))
        r_prev = float(df_tr[pay_col].corr(df_tr[bill_prev], method="pearson"))
        rho_same = float(df_tr[pay_col].corr(df_tr[bill_same], method="spearman"))
        rho_prev = float(df_tr[pay_col].corr(df_tr[bill_prev], method="spearman"))

        sub = df_tr[(df_tr[status_col] == -1) & (df_tr[bill_prev] > 0)]
        match_prev = float((np.abs(sub[pay_col] - sub[bill_prev]) <= 10.0).mean()) if len(sub) else 0.0
        match_same = float((np.abs(sub[pay_col] - sub[bill_same]) <= 10.0).mean()) if len(sub) else 0.0

        rows.append(
            {
                "Ky_K": f"PAY_AMT{k}",
                "Pearson_Cung_Ky": round(r_same, 4),
                "Pearson_Ky_Truoc_BILL_k_plus_1": round(r_prev, 4),
                "Spearman_Cung_Ky": round(rho_same, 4),
                "Spearman_Ky_Truoc": round(rho_prev, 4),
                "So_Mau_Tra_Du_PAY_eq_m1": int(len(sub)),
                "Khop_Cung_Ky_Pct": round(100.0 * match_same, 2),
                "Khop_Ky_Truoc_Pct": round(100.0 * match_prev, 2),
            }
        )
    return pd.DataFrame(rows)


class FeatureEngineer:
    """Tạo 14 đặc trưng nghiệp vụ tín dụng không rò rỉ (học ngưỡng cắt ngoại lai trên Train)."""

    def __init__(self) -> None:
        self.pay_ratio_caps_: dict[int, float] = {}
        self.new_feature_names_: list[str] = list(ENGINEERED_FEATURE_META.keys())

    @staticmethod
    def _raw_pay_ratio(df: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
        pay = df[f"PAY_AMT{k}"].values.astype(float)
        bill_prev = df[f"BILL_AMT{k + 1}"].values.astype(float)
        pos_mask = bill_prev > 0.0
        ratio = np.ones(len(df), dtype=float)
        ratio[pos_mask] = pay[pos_mask] / bill_prev[pos_mask]
        return ratio, pos_mask

    def fit(self, df_tr: pd.DataFrame) -> "FeatureEngineer":
        self.pay_ratio_caps_ = {}
        for k in range(1, 6):
            ratio, pos_mask = self._raw_pay_ratio(df_tr, k)
            pos_vals = ratio[pos_mask]
            if len(pos_vals) > 0:
                q99 = float(np.quantile(pos_vals, 0.99))
                self.pay_ratio_caps_[k] = float(min(max(q99, 1.0), 5.0))
            else:
                self.pay_ratio_caps_[k] = 5.0
        return self

    def transform(self, df_in: pd.DataFrame) -> pd.DataFrame:
        if not self.pay_ratio_caps_:
            raise RuntimeError("FeatureEngineer chưa được fit trên tập huấn luyện.")
        df = df_in.copy()
        limit = df["LIMIT_BAL"].values.astype(float) + 1e-5
        bills = df[BILL_AMT_COLS].values.astype(float)

        # 1. Tỉ lệ sử dụng hạn mức
        df["UTIL_1"] = df["BILL_AMT1"].values.astype(float) / limit
        df["UTIL_AVG_6M"] = bills.mean(axis=1) / limit
        df["UTIL_MAX_6M"] = bills.max(axis=1) / limit

        # 2. Tỉ lệ thanh toán PAY_AMTk / BILL_AMT{k+1} (cắt ngoại lai theo Train)
        ratio_cols = []
        for k in range(1, 6):
            ratio, _ = self._raw_pay_ratio(df, k)
            cap = self.pay_ratio_caps_[k]
            col_name = f"PAY_RATIO_{k}"
            df[col_name] = np.clip(ratio, 0.0, cap)
            ratio_cols.append(col_name)
        df["PAY_RATIO_AVG_5M"] = df[ratio_cols].mean(axis=1)

        # 3 & 4. Tổng số tháng chậm trả & Mức chậm trả lớn nhất
        pay_mat = df[PAY_STATUS_COLS].values.astype(float)
        delay_flags = (pay_mat > 0).astype(int)
        df["TOTAL_DELAY_MONTHS"] = delay_flags.sum(axis=1).astype(float)
        df["MAX_DELAY_MONTHS"] = pay_mat.max(axis=1).astype(float)

        # 5. Số tháng chậm trả liên tiếp gần nhất (từ PAY_0 lùi về PAY_6)
        df["CONSECUTIVE_DELAY_RECENT"] = np.cumprod(delay_flags, axis=1).sum(axis=1).astype(float)

        # 6. Xu hướng dư nợ (hệ số góc hồi quy tuyến tính OLS qua 6 kỳ sao kê)
        t = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
        t_c = t - t.mean()
        denom = float(np.sum(t_c ** 2))
        bills_c = bills - bills.mean(axis=1, keepdims=True)
        slope = (bills_c @ t_c) / denom
        df["DEBT_TREND_6M"] = slope
        df["DEBT_TREND_RATIO"] = slope / limit

        return df

    def fit_transform(self, df_tr: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df_tr).transform(df_tr)


def engineer_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Hàm tương thích ngược gọi bởi scorecard.py / evaluate.py."""
    return FeatureEngineer().fit_transform(df_raw)


def analyze_engineered_features(
    df_tr_eng: pd.DataFrame, y_tr: np.ndarray, orig_stats_df: pd.DataFrame
) -> pd.DataFrame:
    """Tính Fisher & IV của 14 đặc trưng mới trên tập Train và so sánh với biến gốc."""
    best_orig_iv = float(orig_stats_df["IV"].max())
    best_orig_fisher = float(orig_stats_df["Fisher_Score"].max())
    mean_bill_iv = float(orig_stats_df.loc[orig_stats_df["Ten_Bien"].isin(BILL_AMT_COLS), "IV"].mean())
    mean_payamt_iv = float(orig_stats_df.loc[orig_stats_df["Ten_Bien"].isin(PAY_AMT_COLS), "IV"].mean())

    rows = []
    for col, (desc, formula, scale) in ENGINEERED_FEATURE_META.items():
        is_cat = col in ("TOTAL_DELAY_MONTHS", "MAX_DELAY_MONTHS", "CONSECUTIVE_DELAY_RECENT")
        fisher = calc_fisher_score(df_tr_eng[col].values, y_tr)
        iv, _ = compute_woe_iv(df_tr_eng[col].values, y_tr, is_categorical=is_cat, n_bins=10)

        if col.startswith("UTIL") or col.startswith("DEBT_TREND"):
            ref_iv, ref_name = mean_bill_iv, "TB BILL_AMT"
        elif col.startswith("PAY_RATIO"):
            ref_iv, ref_name = mean_payamt_iv, "TB PAY_AMT"
        else:
            ref_iv, ref_name = best_orig_iv, "PAY_0 (tốt nhất gốc)"

        rows.append(
            {
                "Ten_Dac_Trung": col,
                "Y_Nghia": desc,
                "Cong_Thuc": formula,
                "Thang_Do": scale,
                "Fisher_Score": round(fisher, 6),
                "IV": round(iv, 6),
                "Muc_Manh_IV": interpret_iv(iv),
                "Bien_Doi_Chieu": ref_name,
                "IV_Doi_Chieu": round(ref_iv, 6),
                "Chenh_Lech_IV": round(iv - ref_iv, 6),
                "Ty_Le_Fisher_So_MaxGoc": round(fisher / max(best_orig_fisher, 1e-12), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("IV", ascending=False).reset_index(drop=True)


class NumpyPCA:
    """Tự cài đặt thuật toán PCA hoàn toàn bằng NumPy qua trị riêng ma trận hiệp phương sai."""

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.all_components_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "NumpyPCA":
        X_arr = np.asarray(X, dtype=np.float64)
        n, d = X_arr.shape
        self.mean_ = X_arr.mean(axis=0)
        X_centered = X_arr - self.mean_

        cov_matrix = (X_centered.T @ X_centered) / float(n - 1)
        eigvals, eigvecs = np.linalg.eigh(cov_matrix)

        idx = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[idx], 0.0)
        eigvecs = eigvecs[:, idx]

        for j in range(eigvecs.shape[1]):
            max_idx = int(np.argmax(np.abs(eigvecs[:, j])))
            if eigvecs[max_idx, j] < 0:
                eigvecs[:, j] *= -1.0

        k = d if self.n_components is None else min(int(self.n_components), d)
        self.eigenvalues_ = eigvals[:k]
        total_var = float(np.sum(eigvals))
        self.explained_variance_ratio_ = (eigvals / total_var)[:k] if total_var > 0 else np.zeros(k)
        self.all_components_ = eigvecs.T
        self.components_ = eigvecs[:, :k].T
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("NumpyPCA chưa được fit.")
        X_centered = np.asarray(X, dtype=np.float64) - self.mean_
        return X_centered @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("NumpyPCA chưa được fit.")
        return Z @ self.components_ + self.mean_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def run_pca_numpy(X_mat: np.ndarray, n_components: int = 2):
    """Hàm tương thích ngược: trả về (X_projected, eigenvalues, explained_variance_ratio, loadings)."""
    pca = NumpyPCA(n_components=n_components).fit(X_mat)
    return pca.transform(X_mat), pca.eigenvalues_, pca.explained_variance_ratio_, pca.components_.T


def _pca_block_summary(X_tr_scaled: np.ndarray, X_val_scaled: np.ndarray, prefix: str) -> tuple[NumpyPCA, pd.DataFrame, dict]:
    d = X_tr_scaled.shape[1]
    pca_np = NumpyPCA(n_components=d).fit(X_tr_scaled)
    pca_sk = SklearnPCA(n_components=d).fit(X_tr_scaled)

    eig_abs_err = float(np.max(np.abs(pca_np.eigenvalues_ - pca_sk.explained_variance_)))
    eig_rel_err = float(
        np.max(
            np.abs(pca_np.eigenvalues_ - pca_sk.explained_variance_)
            / (np.abs(pca_sk.explained_variance_) + 1e-12)
        )
    )
    assert eig_abs_err <= 1e-6, f"[{prefix}] Sai số trị riêng PCA vượt 1e-6: {eig_abs_err}"

    cum_var = np.cumsum(pca_np.explained_variance_ratio_)
    var_tbl = pd.DataFrame(
        {
            "Thanh_Phan": [f"PC{i}" for i in range(1, d + 1)],
            "Tri_Rieng_NumPy": np.round(pca_np.eigenvalues_, 6),
            "Tri_Rieng_Sklearn": np.round(pca_sk.explained_variance_, 6),
            "Sai_So_Tuyet_Doi": np.abs(pca_np.eigenvalues_ - pca_sk.explained_variance_),
            "Ti_Le_Phuong_Sai_Pct": np.round(pca_np.explained_variance_ratio_ * 100.0, 3),
            "Phuong_Sai_Tich_Luy_Pct": np.round(cum_var * 100.0, 3),
        }
    )

    stats = {
        "max_eigval_abs_err": eig_abs_err,
        "max_eigval_rel_err": eig_rel_err,
        "k_90": int(np.searchsorted(cum_var, 0.90) + 1),
        "k_95": int(np.searchsorted(cum_var, 0.95) + 1),
        "pc1_var_pct": float(pca_np.explained_variance_ratio_[0] * 100.0),
        "pc2_var_pct": float(pca_np.explained_variance_ratio_[1] * 100.0) if d >= 2 else 0.0,
    }
    return pca_np, var_tbl, stats


def run_pca_analysis(df_tr: pd.DataFrame, df_val: pd.DataFrame, df_te: pd.DataFrame) -> dict:
    """Thực hiện PCA trên cả 3 khối: 6 BILL_AMT, 6 PAY_AMT, và 12 kết hợp BILL+PAY (fit trên Train)."""
    # 1. Khối 12 biến kết hợp BILL_AMT1..6 + PAY_AMT1..6
    scaler_12 = StandardScaler()
    X12_tr = scaler_12.fit_transform(df_tr[PCA_12_COLS].values.astype(np.float64))
    X12_val = scaler_12.transform(df_val[PCA_12_COLS].values.astype(np.float64))
    X12_te = scaler_12.transform(df_te[PCA_12_COLS].values.astype(np.float64))

    pca_np, variance_table, stats_12 = _pca_block_summary(X12_tr, X12_val, "BILL+PAY(12)")
    pca_sk = SklearnPCA(n_components=12).fit(X12_tr)

    loading_errs = [
        min(np.max(np.abs(pca_np.components_[i] - pca_sk.components_[i])),
            np.max(np.abs(pca_np.components_[i] + pca_sk.components_[i])))
        for i in range(12)
    ]
    Z_tr_np = pca_np.transform(X12_tr)
    Z_tr_sk = pca_sk.transform(X12_tr)
    proj_errs = [
        min(np.max(np.abs(Z_tr_np[:, i] - Z_tr_sk[:, i])),
            np.max(np.abs(Z_tr_np[:, i] + Z_tr_sk[:, i])))
        for i in range(12)
    ]

    # Sai số tái tạo (reconstruction error) trên Train và Validation theo k = 1..12
    recon_rows = []
    for k in range(1, 13):
        W_k = pca_np.components_[:k]
        X_tr_rec = (X12_tr - pca_np.mean_) @ W_k.T @ W_k + pca_np.mean_
        X_val_rec = (X12_val - pca_np.mean_) @ W_k.T @ W_k + pca_np.mean_
        mse_tr = float(np.mean((X12_tr - X_tr_rec) ** 2))
        mse_val = float(np.mean((X12_val - X_val_rec) ** 2))
        recon_rows.append(
            {
                "So_PC_k": k,
                "Phuong_Sai_Tich_Luy_Pct": round(float(np.sum(pca_np.explained_variance_ratio_[:k]) * 100.0), 3),
                "MSE_Tai_Tao_Train": round(mse_tr, 6),
                "RMSE_Tai_Tao_Train": round(float(np.sqrt(mse_tr)), 6),
                "MSE_Tai_Tao_Val": round(mse_val, 6),
                "RMSE_Tai_Tao_Val": round(float(np.sqrt(mse_val)), 6),
            }
        )
    recon_table = pd.DataFrame(recon_rows)

    loadings_df = pd.DataFrame(
        pca_np.components_[:4].T,
        index=PCA_12_COLS,
        columns=["PC1", "PC2", "PC3", "PC4"],
    ).reset_index().rename(columns={"index": "Bien"})

    # 2. Khối 6 cột BILL_AMT1..6
    scaler_b6 = StandardScaler()
    Xb6_tr = scaler_b6.fit_transform(df_tr[BILL_AMT_COLS].values.astype(np.float64))
    Xb6_val = scaler_b6.transform(df_val[BILL_AMT_COLS].values.astype(np.float64))
    _, bill6_var_table, stats_b6 = _pca_block_summary(Xb6_tr, Xb6_val, "BILL_AMT(6)")

    # 3. Khối 6 cột PAY_AMT1..6
    scaler_p6 = StandardScaler()
    Xp6_tr = scaler_p6.fit_transform(df_tr[PAY_AMT_COLS].values.astype(np.float64))
    Xp6_val = scaler_p6.transform(df_val[PAY_AMT_COLS].values.astype(np.float64))
    _, pay6_var_table, stats_p6 = _pca_block_summary(Xp6_tr, Xp6_val, "PAY_AMT(6)")

    verification_dict = {
        "max_eigval_abs_err": stats_12["max_eigval_abs_err"],
        "max_eigval_rel_err": stats_12["max_eigval_rel_err"],
        "max_evr_abs_err": float(np.max(np.abs(pca_np.explained_variance_ratio_ - pca_sk.explained_variance_ratio_))),
        "max_loading_abs_err": float(np.max(loading_errs)),
        "max_proj_abs_err": float(np.max(proj_errs)),
        "k_90": stats_12["k_90"],
        "k_95": stats_12["k_95"],
        "pc1_var_pct": stats_12["pc1_var_pct"],
        "pc2_var_pct": stats_12["pc2_var_pct"],
        "pc12_cum_pct": float(np.sum(pca_np.explained_variance_ratio_[:2]) * 100.0),
        "bill6_pc1_var_pct": stats_b6["pc1_var_pct"],
        "bill6_eig_err": stats_b6["max_eigval_abs_err"],
        "pay6_pc1_var_pct": stats_p6["pc1_var_pct"],
        "pay6_k90": stats_p6["k_90"],
        "pay6_eig_err": stats_p6["max_eigval_abs_err"],
    }

    return {
        "pca": pca_np,
        "scaler_12": scaler_12,
        "verification": verification_dict,
        "variance_table": variance_table,
        "loadings_df": loadings_df,
        "reconstruction_table": recon_table,
        "bill6_variance_table": bill6_var_table,
        "pay6_variance_table": pay6_var_table,
        "Z_tr_12": Z_tr_np,
        "Z_val_12": pca_np.transform(X12_val),
        "Z_te_12": pca_np.transform(X12_te),
    }


class NumpyBinaryLDA:
    """Tự cài đặt LDA hai lớp bằng NumPy: tính S_W, S_B và giải bài toán trị riêng tổng quát."""

    def __init__(self, reg: float = 1e-6) -> None:
        self.reg = reg
        self.m0_: np.ndarray | None = None
        self.m1_: np.ndarray | None = None
        self.overall_mean_: np.ndarray | None = None
        self.Sw_: np.ndarray | None = None
        self.Sb_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.w_closed_: np.ndarray | None = None
        self.max_eigval_: float = 0.0
        self.fisher_ratio_: float = 0.0
        self.cos_eig_vs_closed_: float = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyBinaryLDA":
        X_arr = np.asarray(X, dtype=np.float64)
        y_bin = np.where(np.asarray(y) == 1, 1, 0)
        X0 = X_arr[y_bin == 0]
        X1 = X_arr[y_bin == 1]

        self.overall_mean_ = X_arr.mean(axis=0)
        self.m0_ = X0.mean(axis=0)
        self.m1_ = X1.mean(axis=0)

        diff0 = X0 - self.m0_
        diff1 = X1 - self.m1_
        self.Sw_ = diff0.T @ diff0 + diff1.T @ diff1

        delta_m = (self.m1_ - self.m0_).reshape(-1, 1)
        self.Sb_ = delta_m @ delta_m.T

        cond = np.linalg.cond(self.Sw_)
        Sw_reg = self.Sw_ + (self.reg * np.eye(self.Sw_.shape[0]) if cond > 1e8 else 1e-9 * np.eye(self.Sw_.shape[0]))

        eigvals, eigvecs = scipy_linalg.eigh(self.Sb_, Sw_reg)
        top_idx = int(np.argmax(eigvals))
        self.max_eigval_ = float(eigvals[top_idx])
        w_eig = eigvecs[:, top_idx].astype(np.float64)
        if np.dot(w_eig, self.m1_ - self.m0_) < 0:
            w_eig *= -1.0
        w_eig = w_eig / (np.linalg.norm(w_eig) + 1e-12)

        w_closed = np.linalg.solve(Sw_reg, self.m1_ - self.m0_)
        w_closed = w_closed / (np.linalg.norm(w_closed) + 1e-12)

        self.cos_eig_vs_closed_ = float(np.abs(np.dot(w_eig, w_closed)))
        self.w_ = w_eig
        self.w_closed_ = w_closed
        self.fisher_ratio_ = float(self.w_ @ self.Sb_ @ self.w_) / max(float(self.w_ @ Sw_reg @ self.w_), 1e-15)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None or self.overall_mean_ is None:
            raise RuntimeError("NumpyBinaryLDA chưa được fit.")
        return ((np.asarray(X, dtype=np.float64) - self.overall_mean_) @ self.w_).reshape(-1, 1)

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)


def run_lda_two_class_numpy(X_mat: np.ndarray, y_labels: np.ndarray):
    """Hàm tương thích ngược: trả về (w_lda, m0, m1, Sw)."""
    lda = NumpyBinaryLDA().fit(X_mat, y_labels)
    return lda.w_, lda.m0_, lda.m1_, lda.Sw_


def run_lda_analysis(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    feature_names: list[str],
) -> dict:
    """Chạy LDA hai lớp NumPy trên Train và đối chiếu với scikit-learn."""
    lda_np = NumpyBinaryLDA().fit(X_tr, y_tr)
    z_tr_np = lda_np.transform(X_tr).ravel()
    z_val_np = lda_np.transform(X_val).ravel()
    z_te_np = lda_np.transform(X_te).ravel()

    lda_sk = SklearnLDA(solver="svd").fit(X_tr, y_tr)
    z_tr_sk = lda_sk.transform(X_tr).ravel()
    z_val_sk = lda_sk.transform(X_val).ravel()

    corr_tr = float(np.abs(np.corrcoef(z_tr_np, z_tr_sk)[0, 1]))
    corr_val = float(np.abs(np.corrcoef(z_val_np, z_val_sk)[0, 1]))
    auc_tr_np = float(roc_auc_score(y_tr, z_tr_np))
    auc_val_np = float(roc_auc_score(y_val, z_val_np))
    auc_val_sk = float(roc_auc_score(y_val, lda_sk.predict_proba(X_val)[:, 1]))

    assert lda_np.cos_eig_vs_closed_ > 0.999999
    assert corr_val > 0.9999

    weights_df = pd.DataFrame(
        {
            "Dac_Trung": feature_names,
            "Trong_So_LDA_w": lda_np.w_,
            "Tri_Tuyet_Doi_w": np.abs(lda_np.w_),
        }
    ).sort_values("Tri_Tuyet_Doi_w", ascending=False).reset_index(drop=True)

    verification_table = pd.DataFrame(
        [
            {"Chi_So": "Cosin(w_tong_quat, w_nghiem_dong)", "Gia_Tri": round(lda_np.cos_eig_vs_closed_, 10)},
            {"Chi_So": "Tuong_quan_chieu_Train_NumPy_vs_Sklearn", "Gia_Tri": round(corr_tr, 8)},
            {"Chi_So": "Tuong_quan_chieu_Val_NumPy_vs_Sklearn", "Gia_Tri": round(corr_val, 8)},
            {"Chi_So": "ROC_AUC_Train_LDA_1D", "Gia_Tri": round(auc_tr_np, 6)},
            {"Chi_So": "ROC_AUC_Val_LDA_NumPy", "Gia_Tri": round(auc_val_np, 6)},
            {"Chi_So": "ROC_AUC_Val_LDA_Sklearn", "Gia_Tri": round(auc_val_sk, 6)},
            {"Chi_So": "Chenh_Lech_AUC_Val", "Gia_Tri": round(abs(auc_val_np - auc_val_sk), 8)},
            {"Chi_So": "Ty_So_Fisher_Sau_Chieu_Train", "Gia_Tri": round(lda_np.fisher_ratio_, 6)},
        ]
    )

    return {
        "lda": lda_np,
        "z_tr": z_tr_np,
        "z_val": z_val_np,
        "z_te": z_te_np,
        "weights_df": weights_df,
        "verification_table": verification_table,
        "auc_val": auc_val_np,
        "corr_val": corr_val,
    }


def select_features_three_families(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    feature_names: list[str],
    seed: int = 2036,
    top_k: int = 12,
) -> dict:
    """Chọn đặc trưng trên tập Train theo 3 họ: Lọc (IV), Bọc (SFS), Nhúng (Logistic L1)."""
    # 1. Lọc (Filter - IV & Fisher)
    filter_rows = []
    for j, fn in enumerate(feature_names):
        col_vals = X_tr[:, j]
        is_cat = len(np.unique(col_vals)) <= 12
        iv_val, _ = compute_woe_iv(col_vals, y_tr, is_categorical=is_cat, n_bins=10)
        fisher_val = calc_fisher_score(col_vals, y_tr)
        filter_rows.append({"Dac_Trung": fn, "IV_Train": iv_val, "Fisher_Train": fisher_val})
    filter_df = pd.DataFrame(filter_rows).sort_values("IV_Train", ascending=False).reset_index(drop=True)
    filter_iv_ge_002 = filter_df.loc[filter_df["IV_Train"] >= 0.02, "Dac_Trung"].tolist()
    filter_topk = filter_df["Dac_Trung"].head(top_k).tolist()
    filter_selected = filter_iv_ge_002 if len(filter_iv_ge_002) >= 5 else filter_topk

    # 2. Bọc (Wrapper - SFS trên mẫu con phân tầng tái lập)
    sub_size = min(6000, len(y_tr))
    if sub_size < len(y_tr):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=sub_size, random_state=seed)
        sub_idx, _ = next(sss.split(X_tr, y_tr))
    else:
        sub_idx = np.arange(len(y_tr))

    sfs = SequentialFeatureSelector(
        LogisticRegression(max_iter=500, random_state=seed),
        n_features_to_select=min(top_k, len(feature_names) - 1),
        direction="forward",
        scoring="roc_auc",
        cv=3,
        n_jobs=-1,
    )
    sfs.fit(X_tr[sub_idx], y_tr[sub_idx])
    wrapper_selected = [feature_names[i] for i, sel in enumerate(sfs.get_support()) if sel]

    # 3. Nhúng (Embedded - Logistic Regression L1)
    c_grid = [0.005, 0.01, 0.02, 0.05, 0.1, 0.5]
    l1_path_rows = []
    coef_at_target = None
    for c_val in c_grid:
        l1_clf = _make_l1_logistic(C=c_val, seed=seed)
        l1_clf.fit(X_tr, y_tr)
        coefs = l1_clf.coef_[0]
        nz = int(np.sum(np.abs(coefs) > 1e-4))
        auc_tr = float(roc_auc_score(y_tr, l1_clf.predict_proba(X_tr)[:, 1]))
        l1_path_rows.append({"C": c_val, "So_Dac_Trung_Khac_0": nz, "ROC_AUC_Train": round(auc_tr, 6)})
        if abs(c_val - 0.02) < 1e-9:
            coef_at_target = coefs.copy()

    l1_path_df = pd.DataFrame(l1_path_rows)
    if coef_at_target is None:
        l1_clf = _make_l1_logistic(C=0.02, seed=seed).fit(X_tr, y_tr)
        coef_at_target = l1_clf.coef_[0]

    l1_df = pd.DataFrame(
        {
            "Dac_Trung": feature_names,
            "He_So_L1_C002": coef_at_target,
            "Tri_Tuyet_Doi_L1": np.abs(coef_at_target),
        }
    ).sort_values("Tri_Tuyet_Doi_L1", ascending=False).reset_index(drop=True)
    embedded_nz = l1_df.loc[l1_df["Tri_Tuyet_Doi_L1"] > 1e-4, "Dac_Trung"].tolist()
    embedded_selected = embedded_nz[: max(top_k, min(len(embedded_nz), 18))]

    summary_df = filter_df.merge(l1_df[["Dac_Trung", "He_So_L1_C002", "Tri_Tuyet_Doi_L1"]], on="Dac_Trung")
    summary_df["Chon_Loc_IV"] = summary_df["Dac_Trung"].isin(filter_selected)
    summary_df["Chon_Boc_SFS"] = summary_df["Dac_Trung"].isin(wrapper_selected)
    summary_df["Chon_Nhung_L1"] = summary_df["Dac_Trung"].isin(embedded_selected)
    summary_df["So_Ho_Chon"] = (
        summary_df["Chon_Loc_IV"].astype(int)
        + summary_df["Chon_Boc_SFS"].astype(int)
        + summary_df["Chon_Nhung_L1"].astype(int)
    )
    summary_df = summary_df.sort_values(["So_Ho_Chon", "IV_Train"], ascending=[False, False]).reset_index(drop=True)

    return {
        "filter_selected": filter_selected,
        "wrapper_selected": wrapper_selected,
        "embedded_selected": embedded_selected,
        "summary_df": summary_df,
        "l1_path_df": l1_path_df,
    }


def build_engineered_matrices(
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
) -> dict:
    """Tạo bộ dữ liệu đầy đủ gồm 23 biến gốc + 14 đặc trưng nghiệp vụ mới (fit hoàn toàn trên Train)."""
    fe = FeatureEngineer().fit(df_tr)
    df_tr_eng = fe.transform(df_tr)
    df_val_eng = fe.transform(df_val)
    df_te_eng = fe.transform(df_te)

    X_tr_eng, X_val_eng, X_te_eng, eng_feature_names, scaler_eng = encode_and_scale_split(
        df_tr_eng, df_val_eng, df_te_eng, categorical_cols=CATEGORICAL_COLS
    )
    return {
        "fe": fe,
        "df_tr_eng": df_tr_eng,
        "df_val_eng": df_val_eng,
        "df_te_eng": df_te_eng,
        "X_tr_eng": X_tr_eng,
        "X_val_eng": X_val_eng,
        "X_te_eng": X_te_eng,
        "eng_feature_names": eng_feature_names,
        "scaler_eng": scaler_eng,
    }


def _evaluate_pair_on_feature_set(
    set_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seeds: list[int],
) -> list[dict]:
    """Huấn luyện Logistic (TV2) & MLP (TV3) qua nhiều hạt giống để báo cáo mean ± std (B6.5)."""
    d = X_tr.shape[1]
    rows = []

    # 1. Logistic Regression (API mới của optim_linear.py)
    t0 = time.perf_counter()
    log_tr_aucs, log_val_aucs, log_ginis, log_ks, log_losses, log_briers = [], [], [], [], [], []
    for s in seeds:
        res_log = train_logistic_regression(
            X_tr, y_tr, method="mini-batch", lr=0.05, alpha=0.01, epochs=35, batch_size=64, seed=s
        )
        m_tr = evaluate_binary_metrics(y_tr, predict_proba_linear(X_tr, res_log["w"], res_log["b"]))
        m_val = evaluate_binary_metrics(y_val, predict_proba_linear(X_val, res_log["w"], res_log["b"]))
        log_tr_aucs.append(m_tr["roc_auc"])
        log_val_aucs.append(m_val["roc_auc"])
        log_ginis.append(m_val["gini"])
        log_ks.append(m_val["ks"])
        log_losses.append(m_val["log_loss"])
        log_briers.append(m_val["brier"])
    t_log = time.perf_counter() - t0
    rows.append(
        {
            "Bo_Dac_Trung": set_name,
            "Mo_Hinh": "Logistic Regression",
            "So_Chieu_d": int(d),
            "Train_AUC": round(float(np.mean(log_tr_aucs)), 4),
            "Val_AUC": round(float(np.mean(log_val_aucs)), 4),
            "Val_AUC_Std": round(float(np.std(log_val_aucs)), 4),
            "AUC_Gap": round(float(np.mean(log_tr_aucs) - np.mean(log_val_aucs)), 4),
            "Val_Gini": round(float(np.mean(log_ginis)), 4),
            "Val_KS": round(float(np.mean(log_ks)), 4),
            "Val_LogLoss": round(float(np.mean(log_losses)), 4),
            "Val_Brier": round(float(np.mean(log_briers)), 4),
            "So_Hat_Giong": len(seeds),
            "Thoi_Gian_s": round(t_log, 3),
        }
    )

    # 2. MLP 2 tầng ẩn [d, 32, 16, 1] (API hiện hành của mlp.py)
    t0 = time.perf_counter()
    layers = [d, 32, 16, 1]
    mlp_tr_aucs, mlp_val_aucs, mlp_ginis, mlp_ks, mlp_losses, mlp_briers = [], [], [], [], [], []
    for s in seeds:
        params, _ = train_mlp(
            X_tr, y_tr, layers, act=relu, d_act=d_relu, method="he",
            eta=0.05, epochs=30, batch_size=64, lam=0.001, seed=s,
        )
        m_tr = evaluate_binary_metrics(y_tr, predict_mlp_proba(X_tr, params, act=relu))
        m_val = evaluate_binary_metrics(y_val, predict_mlp_proba(X_val, params, act=relu))
        mlp_tr_aucs.append(m_tr["roc_auc"])
        mlp_val_aucs.append(m_val["roc_auc"])
        mlp_ginis.append(m_val["gini"])
        mlp_ks.append(m_val["ks"])
        mlp_losses.append(m_val["log_loss"])
        mlp_briers.append(m_val["brier"])
    t_mlp = time.perf_counter() - t0
    rows.append(
        {
            "Bo_Dac_Trung": set_name,
            "Mo_Hinh": "MLP [32, 16]",
            "So_Chieu_d": int(d),
            "Train_AUC": round(float(np.mean(mlp_tr_aucs)), 4),
            "Val_AUC": round(float(np.mean(mlp_val_aucs)), 4),
            "Val_AUC_Std": round(float(np.std(mlp_val_aucs)), 4),
            "AUC_Gap": round(float(np.mean(mlp_tr_aucs) - np.mean(mlp_val_aucs)), 4),
            "Val_Gini": round(float(np.mean(mlp_ginis)), 4),
            "Val_KS": round(float(np.mean(mlp_ks)), 4),
            "Val_LogLoss": round(float(np.mean(mlp_losses)), 4),
            "Val_Brier": round(float(np.mean(mlp_briers)), 4),
            "So_Hat_Giong": len(seeds),
            "Thoi_Gian_s": round(t_mlp, 3),
        }
    )
    return rows


def run_b65_feature_set_comparison(
    bundle: dict,
    eng_bundle: dict,
    pca_bundle: dict,
    lda_bundle: dict,
    sel_bundle: dict,
    n_seeds: int = 3,
) -> pd.DataFrame:
    """Thực nghiệm B6.5: So sánh mô hình tuyến tính & MLP trên 8 bộ đặc trưng (Train/Val, mean ± std)."""
    base_seed = int(bundle["seed"])
    seeds = [base_seed + i for i in range(n_seeds)]
    y_tr, y_val = bundle["y_tr"], bundle["y_val"]
    orig_names = bundle["feature_names"]
    eng_names = eng_bundle["eng_feature_names"]
    name_to_idx_eng = {n: i for i, n in enumerate(eng_names)}

    k95 = int(pca_bundle["verification"]["k_95"])
    pc_scaler = StandardScaler()
    Z_tr_k95_s = pc_scaler.fit_transform(pca_bundle["Z_tr_12"][:, :k95])
    Z_val_k95_s = pc_scaler.transform(pca_bundle["Z_val_12"][:, :k95])

    non_pca_orig_idx = [i for i, n in enumerate(orig_names) if n not in PCA_12_COLS]
    non_pca_eng_idx = [i for i, n in enumerate(eng_names) if n not in PCA_12_COLS]

    idx_iv = [name_to_idx_eng[n] for n in sel_bundle["filter_selected"]]
    idx_sfs = [name_to_idx_eng[n] for n in sel_bundle["wrapper_selected"]]
    idx_l1 = [name_to_idx_eng[n] for n in sel_bundle["embedded_selected"]]

    lda_scaler = StandardScaler()
    z_tr_lda = lda_scaler.fit_transform(lda_bundle["z_tr"].reshape(-1, 1))
    z_val_lda = lda_scaler.transform(lda_bundle["z_val"].reshape(-1, 1))

    feature_sets = [
        ("F1_Goc (26d)", bundle["X_tr"], bundle["X_val"]),
        (f"F2_DayDu_Moi ({eng_bundle['X_tr_eng'].shape[1]}d)", eng_bundle["X_tr_eng"], eng_bundle["X_val_eng"]),
        ("F3a_Loc_IV", eng_bundle["X_tr_eng"][:, idx_iv], eng_bundle["X_val_eng"][:, idx_iv]),
        ("F3b_Boc_SFS", eng_bundle["X_tr_eng"][:, idx_sfs], eng_bundle["X_val_eng"][:, idx_sfs]),
        ("F3c_Nhung_L1", eng_bundle["X_tr_eng"][:, idx_l1], eng_bundle["X_val_eng"][:, idx_l1]),
        (
            f"F4a_Goc_PCA95 (k={k95})",
            np.hstack([bundle["X_tr"][:, non_pca_orig_idx], Z_tr_k95_s]),
            np.hstack([bundle["X_val"][:, non_pca_orig_idx], Z_val_k95_s]),
        ),
        (
            f"F4b_Moi_PCA95 (k={k95})",
            np.hstack([eng_bundle["X_tr_eng"][:, non_pca_eng_idx], Z_tr_k95_s]),
            np.hstack([eng_bundle["X_val_eng"][:, non_pca_eng_idx], Z_val_k95_s]),
        ),
        ("F4c_LDA_1D (1d)", z_tr_lda, z_val_lda),
    ]

    all_rows = []
    for set_name, Xtr_s, Xval_s in feature_sets:
        all_rows.extend(_evaluate_pair_on_feature_set(set_name, Xtr_s, y_tr, Xval_s, y_val, seeds=seeds))
    return pd.DataFrame(all_rows)


def generate_feature_plots(
    orig_stats_df: pd.DataFrame,
    eng_stats_df: pd.DataFrame,
    pca_bundle: dict,
    lda_bundle: dict,
    b65_df: pd.DataFrame,
    y_tr: np.ndarray,
    y_val: np.ndarray,
    fig_dir: str = "figures",
) -> list[str]:
    """Sinh 5 biểu đồ cho Khối B6 (Chương 3) ở độ phân giải 300 DPI."""
    os.makedirs(fig_dir, exist_ok=True)
    saved_paths: list[str] = []

    # --- Hình 1: So sánh IV & Fisher ---
    comb_orig = orig_stats_df[["Ten_Bien", "IV", "Fisher_Score"]].rename(columns={"Ten_Bien": "Ten"})
    comb_orig["Nhom"] = "Biến gốc"
    comb_new = eng_stats_df[["Ten_Dac_Trung", "IV", "Fisher_Score"]].rename(columns={"Ten_Dac_Trung": "Ten"})
    comb_new["Nhom"] = "Đặc trưng mới"
    comb = pd.concat([comb_orig, comb_new], ignore_index=True)

    top_iv = comb.sort_values("IV", ascending=False).head(15).iloc[::-1]
    top_f = comb.sort_values("Fisher_Score", ascending=False).head(15).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))
    axes[0].barh(top_iv["Ten"], top_iv["IV"], color=["#E76F51" if g == "Đặc trưng mới" else "#457B9D" for g in top_iv["Nhom"]], edgecolor="black", linewidth=0.5)
    for idx_b, (_, r) in enumerate(top_iv.iterrows()):
        axes[0].text(r["IV"] + 0.015, idx_b, f"{r['IV']:.3f}", va="center", fontsize=8.0)
    axes[0].axvline(0.30, color="#6C757D", linestyle="--", linewidth=1.0, label="Ngưỡng mạnh (0.30)")
    axes[0].set_xlim(0, top_iv["IV"].max() * 1.18)
    axes[0].set_xlabel("Information Value (IV) trên tập Train")
    axes[0].set_title("(a) Top 15 biến/đặc trưng theo IV", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    axes[1].barh(top_f["Ten"], top_f["Fisher_Score"], color=["#E76F51" if g == "Đặc trưng mới" else "#457B9D" for g in top_f["Nhom"]], edgecolor="black", linewidth=0.5)
    for idx_b, (_, r) in enumerate(top_f.iterrows()):
        axes[1].text(r["Fisher_Score"] + 0.005, idx_b, f"{r['Fisher_Score']:.3f}", va="center", fontsize=8.0)
    axes[1].set_xlim(0, top_f["Fisher_Score"].max() * 1.18)
    axes[1].set_xlabel("Tiêu chí Fisher F trên tập Train")
    axes[1].set_title("(b) Top 15 biến/đặc trưng theo Fisher Score", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].legend(
        handles=[
            Patch(facecolor="#457B9D", edgecolor="black", label="Biến gốc (UCI 350)"),
            Patch(facecolor="#E76F51", edgecolor="black", label="Đặc trưng nghiệp vụ mới"),
        ],
        loc="lower right",
        fontsize=8.6,
        frameon=True,
    )
    fig.tight_layout()
    p1 = os.path.join(fig_dir, "b6_fisher_iv_comparison.png")
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # --- Hình 2: PCA Scree plot & Phương sai tích lũy (12 biến, 6 BILL_AMT, 6 PAY_AMT) ---
    vt12 = pca_bundle["variance_table"]
    vt_b6 = pca_bundle["bill6_variance_table"]
    vt_p6 = pca_bundle["pay6_variance_table"]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))

    x12 = np.arange(1, 13)
    axes[0].bar(x12, vt12["Ti_Le_Phuong_Sai_Pct"], color="#2A9D8F", edgecolor="black", linewidth=0.5, label="Riêng lẻ (%)")
    axes[0].plot(x12, vt12["Phuong_Sai_Tich_Luy_Pct"], color="#D64045", marker="o", linewidth=2.0, label="Tích lũy (%)")
    axes[0].axhline(95, color="#343A40", linestyle=":", linewidth=1.1)
    k95 = pca_bundle["verification"]["k_95"]
    axes[0].annotate(
        f"k95={k95} ({vt12.loc[k95-1, 'Phuong_Sai_Tich_Luy_Pct']:.1f}%)",
        xy=(k95, vt12.loc[k95 - 1, "Phuong_Sai_Tich_Luy_Pct"]),
        xytext=(k95 - 2.8, 70),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=8.0,
        fontweight="bold",
    )
    axes[0].set_xticks(x12)
    axes[0].set_ylim(0, 108)
    axes[0].set_xlabel("Thành phần chính (PC)")
    axes[0].set_ylabel("Phương sai giải thích (%)")
    axes[0].set_title("(a) 12 biến BILL_AMT + PAY_AMT", fontsize=10.0, fontweight="bold")
    axes[0].legend(fontsize=8.0, loc="center right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    for ax, vt, title, bar_col in [
        (axes[1], vt_b6, "(b) 6 biến dư nợ BILL_AMT1..6", "#457B9D"),
        (axes[2], vt_p6, "(c) 6 biến thanh toán PAY_AMT1..6", "#E76F51"),
    ]:
        x6 = np.arange(1, 7)
        ax.bar(x6, vt["Ti_Le_Phuong_Sai_Pct"], color=bar_col, edgecolor="black", linewidth=0.5, label="Riêng lẻ (%)")
        ax.plot(x6, vt["Phuong_Sai_Tich_Luy_Pct"], color="#1D3557", marker="s", linewidth=2.0, label="Tích lũy (%)")
        ax.text(1, vt.loc[0, "Ti_Le_Phuong_Sai_Pct"] + 2.2, f"PC1={vt.loc[0, 'Ti_Le_Phuong_Sai_Pct']:.1f}%", ha="center", fontsize=8.3, fontweight="bold")
        ax.set_xticks(x6)
        ax.set_ylim(0, 108)
        ax.set_xlabel("Thành phần chính (PC)")
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.legend(fontsize=8.0, loc="center right")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p2 = os.path.join(fig_dir, "b6_pca_scree_cumulative.png")
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # --- Hình 3: Loadings PC1 & PC2 ---
    ldf = pca_bundle["loadings_df"]
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    x_l = np.arange(len(ldf))
    w_l = 0.36
    ax.bar(x_l - w_l / 2, ldf["PC1"], w_l, color="#1D3557", label=f"PC1 ({pca_bundle['verification']['pc1_var_pct']:.2f}% phương sai)")
    ax.bar(x_l + w_l / 2, ldf["PC2"], w_l, color="#E76F51", label=f"PC2 ({pca_bundle['verification']['pc2_var_pct']:.2f}% phương sai)")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.axvline(5.5, color="#6C757D", linestyle="--", linewidth=1.1)
    ax.text(2.5, 0.525, "Nhóm dư nợ sao kê (BILL_AMT1..6)", ha="center", fontsize=9.0, fontweight="bold", color="#1D3557")
    ax.text(8.5, 0.525, "Nhóm thanh toán (PAY_AMT1..6)", ha="center", fontsize=9.0, fontweight="bold", color="#B84A2E")
    ax.set_xticks(x_l)
    ax.set_xticklabels(ldf["Bien"], rotation=30, ha="right", fontsize=8.8)
    ax.set_ylim(-0.30, 0.58)
    ax.set_ylabel("Hệ số tải (PCA Loading)")
    ax.set_title("Hệ số tải (Loadings) của PC1 và PC2 trên 12 biến sao kê & thanh toán", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=9.0, loc="lower left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p3 = os.path.join(fig_dir, "b6_pca_loadings_pc1_pc2.png")
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # --- Hình 4: Phân bố chiếu LDA 1D ---
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    for ax, (z_vec, y_vec, split_name) in zip(
        axes,
        [(lda_bundle["z_tr"], y_tr, "Tập Train (n=18.000)"), (lda_bundle["z_val"], y_val, "Tập Validation (n=6.000)")],
    ):
        z0, z1 = z_vec[y_vec == 0], z_vec[y_vec == 1]
        lo, hi = np.percentile(z_vec, [0.5, 99.5])
        bins = np.linspace(lo, hi, 36)
        ax.hist(z0, bins=bins, density=True, alpha=0.55, color="#2E86AB", label=f"Không vỡ nợ (TB={z0.mean():.2f})")
        ax.hist(z1, bins=bins, density=True, alpha=0.55, color="#D64045", label=f"Vỡ nợ (TB={z1.mean():.2f})")
        ax.axvline(z0.mean(), color="#1B4F72", linestyle="--", linewidth=1.3)
        ax.axvline(z1.mean(), color="#922B21", linestyle="--", linewidth=1.3)
        ax.set_title(f"{split_name} — ROC-AUC = {roc_auc_score(y_vec, z_vec):.4f}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Tọa độ chiếu 1D LDA (z = wᵀ(x − μ))")
        ax.set_ylabel("Mật độ xác suất")
        ax.legend(fontsize=8.4)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    p4 = os.path.join(fig_dir, "b6_lda_projection_distribution.png")
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # --- Hình 5: So sánh B6.5 (mean ± std) & hiện tượng Hughes ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    order_sets = b65_df["Bo_Dac_Trung"].drop_duplicates().tolist()
    short_labels = [s.split(" (")[0] for s in order_sets]
    dims_map = b65_df.groupby("Bo_Dac_Trung")["So_Chieu_d"].first().to_dict()
    x_labels = [f"{sl}\n(d={dims_map[oset]})" for sl, oset in zip(short_labels, order_sets)]
    xp = np.arange(len(order_sets))
    w_b = 0.36

    log_sub = b65_df[b65_df["Mo_Hinh"] == "Logistic Regression"].set_index("Bo_Dac_Trung").loc[order_sets]
    mlp_sub = b65_df[b65_df["Mo_Hinh"] == "MLP [32, 16]"].set_index("Bo_Dac_Trung").loc[order_sets]

    axes[0].bar(xp - w_b / 2, log_sub["Val_AUC"], w_b, yerr=log_sub["Val_AUC_Std"], capsize=2.5, color="#457B9D", edgecolor="black", linewidth=0.5, label="Logistic (Val AUC ± std)")
    axes[0].bar(xp + w_b / 2, mlp_sub["Val_AUC"], w_b, yerr=mlp_sub["Val_AUC_Std"], capsize=2.5, color="#E76F51", edgecolor="black", linewidth=0.5, label="MLP [32, 16] (Val AUC ± std)")
    for xi, (v1, v2) in enumerate(zip(log_sub["Val_AUC"], mlp_sub["Val_AUC"])):
        axes[0].text(xi - w_b / 2, v1 + 0.004, f"{v1:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=45)
        axes[0].text(xi + w_b / 2, v2 + 0.004, f"{v2:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=45)
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(x_labels, fontsize=7.8, rotation=20, ha="right")
    axes[0].set_ylim(0.65, max(log_sub["Val_AUC"].max(), mlp_sub["Val_AUC"].max()) + 0.055)
    axes[0].set_ylabel("ROC-AUC trên tập Validation")
    axes[0].set_title("(a) Hiệu năng Validation qua các bộ đặc trưng (B6.5)", fontsize=10.2, fontweight="bold")
    axes[0].legend(fontsize=8.3, loc="lower right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].plot(xp, log_sub["AUC_Gap"], marker="o", linewidth=1.8, color="#457B9D", label="Logistic (Train − Val AUC)")
    axes[1].plot(xp, mlp_sub["AUC_Gap"], marker="s", linewidth=1.8, color="#E76F51", label="MLP [32, 16] (Train − Val AUC)")
    for xi, g_mlp in enumerate(mlp_sub["AUC_Gap"]):
        axes[1].text(xi, g_mlp + 0.002, f"{g_mlp:.3f}", ha="center", va="bottom", fontsize=7.5, color="#B84A2E")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(x_labels, fontsize=7.8, rotation=20, ha="right")
    y_lo = min(float(mlp_sub["AUC_Gap"].min()), float(log_sub["AUC_Gap"].min()), 0.0) - 0.005
    y_hi = max(float(mlp_sub["AUC_Gap"].max()), float(log_sub["AUC_Gap"].max())) + 0.008
    axes[1].set_ylim(y_lo, y_hi)
    axes[1].set_ylabel("Khoảng cách quá khớp (Train AUC − Val AUC)")
    axes[1].set_title("(b) Chênh lệch Train–Val & dấu hiệu hiện tượng Hughes", fontsize=10.2, fontweight="bold")
    axes[1].legend(fontsize=8.3, loc="upper right")
    axes[1].grid(alpha=0.35)
    fig.tight_layout()
    p5 = os.path.join(fig_dir, "b6_b65_feature_sets_hughes.png")
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def run_b6_pipeline(bundle: dict, outdir: str = ".") -> dict:
    """Chạy trọn bộ Khối B6: đặc trưng mới, PCA (3 khối + sai số tái tạo), LDA, chọn đặc trưng & B6.5."""
    tab_dir = os.path.join(outdir, "tables")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(tab_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    seed = int(bundle["seed"])
    orig_stats_df = analyze_original_features(bundle["df_tr"], bundle["y_tr"])
    pay_align_df = verify_payment_alignment(bundle["df_tr"])
    eng_bundle = build_engineered_matrices(bundle["df_tr"], bundle["df_val"], bundle["df_te"])
    eng_stats_df = analyze_engineered_features(eng_bundle["df_tr_eng"], bundle["y_tr"], orig_stats_df)

    pca_bundle = run_pca_analysis(bundle["df_tr"], bundle["df_val"], bundle["df_te"])
    lda_bundle = run_lda_analysis(
        eng_bundle["X_tr_eng"],
        bundle["y_tr"],
        eng_bundle["X_val_eng"],
        bundle["y_val"],
        eng_bundle["X_te_eng"],
        eng_bundle["eng_feature_names"],
    )
    sel_bundle = select_features_three_families(
        eng_bundle["X_tr_eng"], bundle["y_tr"], eng_bundle["eng_feature_names"], seed=seed, top_k=12
    )
    b65_df = run_b65_feature_set_comparison(bundle, eng_bundle, pca_bundle, lda_bundle, sel_bundle, n_seeds=3)

    orig_stats_df.to_csv(os.path.join(tab_dir, "b6_orig_fisher_iv.csv"), index=False, encoding="utf-8-sig")
    pay_align_df.to_csv(os.path.join(tab_dir, "b6_payment_alignment.csv"), index=False, encoding="utf-8-sig")
    eng_stats_df.to_csv(os.path.join(tab_dir, "b6_new_features_fisher_iv.csv"), index=False, encoding="utf-8-sig")
    pca_bundle["variance_table"].to_csv(os.path.join(tab_dir, "b6_pca_variance_12.csv"), index=False, encoding="utf-8-sig")
    pca_bundle["bill6_variance_table"].to_csv(os.path.join(tab_dir, "b6_pca_bill6_variance.csv"), index=False, encoding="utf-8-sig")
    pca_bundle["pay6_variance_table"].to_csv(os.path.join(tab_dir, "b6_pca_pay6_variance.csv"), index=False, encoding="utf-8-sig")
    pca_bundle["loadings_df"].to_csv(os.path.join(tab_dir, "b6_pca_loadings_12.csv"), index=False, encoding="utf-8-sig")
    pca_bundle["reconstruction_table"].to_csv(os.path.join(tab_dir, "b6_pca_reconstruction.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([pca_bundle["verification"]]).to_csv(os.path.join(tab_dir, "b6_pca_verification.csv"), index=False, encoding="utf-8-sig")
    lda_bundle["verification_table"].to_csv(os.path.join(tab_dir, "b6_lda_verification.csv"), index=False, encoding="utf-8-sig")
    lda_bundle["weights_df"].to_csv(os.path.join(tab_dir, "b6_lda_weights.csv"), index=False, encoding="utf-8-sig")
    sel_bundle["summary_df"].to_csv(os.path.join(tab_dir, "b6_feature_selection.csv"), index=False, encoding="utf-8-sig")
    sel_bundle["l1_path_df"].to_csv(os.path.join(tab_dir, "b6_l1_path.csv"), index=False, encoding="utf-8-sig")
    b65_df.to_csv(os.path.join(tab_dir, "b6_b65_comparison.csv"), index=False, encoding="utf-8-sig")

    feat_figs = generate_feature_plots(
        orig_stats_df, eng_stats_df, pca_bundle, lda_bundle, b65_df, bundle["y_tr"], bundle["y_val"], fig_dir=fig_dir
    )

    return {
        "pca_verification": pca_bundle["verification"],
        "lda_auc_val": lda_bundle["auc_val"],
        "lda_corr_val": lda_bundle["corr_val"],
        "feature_selection": {
            "filter_iv": sel_bundle["filter_selected"],
            "wrapper_sfs": sel_bundle["wrapper_selected"],
            "embedded_l1": sel_bundle["embedded_selected"],
        },
        "b65_df": b65_df,
        "figures": feat_figs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Khối B6 — Đặc trưng nghiệp vụ, PCA/LDA NumPy & B6.5")
    parser.add_argument("--data", default="default of credit card clients.xls")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=DEFAULT_GROUP_G)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    bundle = prepare_data_bundle(args.data, group_g=args.group, seed=args.seed)
    res = run_b6_pipeline(bundle, outdir=args.outdir)
    print(f"Hoàn tất B6 (G={bundle['group_g']}, SEED={bundle['seed']})")
    print(f" - PCA vs sklearn max_eigval_abs_err = {res['pca_verification']['max_eigval_abs_err']:.2e}")
    print(f" - BILL_AMT PC1 = {res['pca_verification']['bill6_pc1_var_pct']:.2f}% | PAY_AMT PC1 = {res['pca_verification']['pay6_pc1_var_pct']:.2f}%")
    print(f" - LDA Val AUC = {res['lda_auc_val']:.4f}, corr sklearn = {res['lda_corr_val']:.8f}")
    print(res["b65_df"][["Bo_Dac_Trung", "Mo_Hinh", "So_Chieu_d", "Val_AUC", "Val_AUC_Std", "AUC_Gap"]].to_string(index=False))


if __name__ == "__main__":
    main()
