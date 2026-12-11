# -*- coding: utf-8 -*-
"""
Module của Thành viên 3: Phân tích đặc trưng gốc, Kỹ nghệ đặc trưng mới,
Tính tiêu chí Fisher & Information Value (IV), Chọn lọc đặc trưng theo 3 họ (Lọc, Bọc, Nhúng)
và Đánh giá hiện tượng Hughes (Khối B6.1, B6.2, B6.4, B6.5).
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression

from optim_linear import train_logistic_regression, predict_proba_linear
from sklearn.metrics import roc_auc_score


TARGET_COL = "default payment next month"

# Bảng mô tả thang đo cho 23 biến gốc (Khối B6.1)
ORIGINAL_FEATURE_SCALES: Dict[str, str] = {
    "LIMIT_BAL": "Tỉ lệ (Ratio)",
    "SEX": "Định danh (Nominal)",
    "EDUCATION": "Định danh / Thứ bậc (Nominal/Ordinal)",
    "MARRIAGE": "Định danh (Nominal)",
    "AGE": "Tỉ lệ (Ratio)",
    "PAY_0": "Thứ bậc (Ordinal)",
    "PAY_2": "Thứ bậc (Ordinal)",
    "PAY_3": "Thứ bậc (Ordinal)",
    "PAY_4": "Thứ bậc (Ordinal)",
    "PAY_5": "Thứ bậc (Ordinal)",
    "PAY_6": "Thứ bậc (Ordinal)",
    "BILL_AMT1": "Khoảng (Interval - có giá trị âm)",
    "BILL_AMT2": "Khoảng (Interval - có giá trị âm)",
    "BILL_AMT3": "Khoảng (Interval - có giá trị âm)",
    "BILL_AMT4": "Khoảng (Interval - có giá trị âm)",
    "BILL_AMT5": "Khoảng (Interval - có giá trị âm)",
    "BILL_AMT6": "Khoảng (Interval - có giá trị âm)",
    "PAY_AMT1": "Tỉ lệ (Ratio)",
    "PAY_AMT2": "Tỉ lệ (Ratio)",
    "PAY_AMT3": "Tỉ lệ (Ratio)",
    "PAY_AMT4": "Tỉ lệ (Ratio)",
    "PAY_AMT5": "Tỉ lệ (Ratio)",
    "PAY_AMT6": "Tỉ lệ (Ratio)",
}


def load_clean_splits_df(filepath: str, group_g: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """
    Đọc dữ liệu gốc, làm sạch mã dị thường (EDUCATION, MARRIAGE) và chia 60/20/20
    phân tầng với SEED = 2026 + G (giống hệt quy ước data_prep.py của nhóm).
    Giữ lại dạng DataFrame để phục vụ Feature Engineering và WoE/IV không rò rỉ.
    """
    seed = 2026 + group_g
    xls = pd.ExcelFile(filepath)
    df = pd.read_excel(filepath, sheet_name=xls.sheet_names[0], header=1)
    df.columns = [str(c).strip() for c in df.columns]
    if "ID" in df.columns:
        df = df.drop("ID", axis=1)

    # Làm sạch mã dị thường theo Đề 2
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    y = df[TARGET_COL].values
    df_tr, df_temp, _, y_temp = train_test_split(
        df, y, test_size=0.4, stratify=y, random_state=seed
    )
    df_val, df_te = train_test_split(
        df_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    return (
        df_tr.reset_index(drop=True),
        df_val.reset_index(drop=True),
        df_te.reset_index(drop=True),
        seed,
    )


def calc_fisher_score(x: np.ndarray, y: np.ndarray) -> float:
    """Tiêu chí Fisher F cho bài toán 2 lớp: (mu1 - mu0)^2 / (var1 + var0)."""
    x1 = x[y == 1]
    x0 = x[y == 0]
    denom = float(np.var(x1) + np.var(x0))
    if denom <= 1e-12:
        return 0.0
    return float(((np.mean(x1) - np.mean(x0)) ** 2) / denom)


def calc_iv_single(
    series: pd.Series,
    y: np.ndarray,
    is_categorical: bool = False,
    n_bins: int = 10,
    eps: float = 0.5,
) -> float:
    """
    Tính Information Value (IV) cho một biến trên tập Train:
    IV = sum_i (%Good_i - %Bad_i) * ln(%Good_i / %Bad_i)
    Dùng Laplace smoothing (eps=0.5) để tránh chia 0.
    """
    s = series.copy()
    if not is_categorical and s.nunique() > 12:
        try:
            bins = pd.qcut(s, q=n_bins, duplicates="drop")
        except Exception:
            bins = pd.cut(s, bins=min(n_bins, max(2, s.nunique())), duplicates="drop")
    else:
        bins = s.astype(str)

    df_tmp = pd.DataFrame({"bin": bins, "y": y})
    grp = df_tmp.groupby("bin", observed=False)["y"].agg(["count", "sum"])
    grp["good"] = grp["count"] - grp["sum"]
    grp["bad"] = grp["sum"]

    total_good = max(float(grp["good"].sum()), 1.0)
    total_bad = max(float(grp["bad"].sum()), 1.0)

    dist_good = (grp["good"] + eps) / (total_good + eps * len(grp))
    dist_bad = (grp["bad"] + eps) / (total_bad + eps * len(grp))

    woe = np.log(dist_good / dist_bad)
    iv = float(np.sum((dist_good - dist_bad) * woe))
    return iv


def engineer_domain_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Xây dựng >= 5 đặc trưng nghiệp vụ mới (Khối B6.2) hoàn toàn tính theo từng dòng
    (không sử dụng thống kê chéo giữa các khách hàng -> không gây rò rỉ dữ liệu):
      1. UTIL_1: Tỉ lệ sử dụng hạn mức tháng 9 (BILL_AMT1 / LIMIT_BAL)
      2. UTIL_AVG_6M: Trung bình tỉ lệ sử dụng hạn mức 6 tháng
      3. PAY_RATIO_1..5 & PAY_RATIO_AVG: Tỉ lệ thanh toán thực tế PAY_AMTk / max(BILL_AMT_{k+1}, 0)
      4. TOTAL_DELAY_MONTHS: Số tháng chậm trả (PAY_x > 0)
      5. MAX_DELAY_MONTHS: Mức chậm trả lớn nhất trong 6 tháng
      6. RECENT_CONSEC_DELAY: Số tháng chậm trả liên tiếp tính từ tháng 9 lùi về trước
      7. DEBT_TREND_6M: Hệ số góc hồi quy tuyến tính của dư nợ 6 tháng (từ tháng 4 -> tháng 9)
      8. PAY_TO_LIMIT_AVG: Trung bình tỉ lệ số tiền trả hàng tháng trên hạn mức
    """
    df = df_in.copy()
    limit_safe = df["LIMIT_BAL"].astype(float) + 1.0

    # 1. Tỉ lệ sử dụng hạn mức tháng gần nhất & trung bình 6 tháng
    df["UTIL_1"] = df["BILL_AMT1"] / limit_safe
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    df["UTIL_AVG_6M"] = df[bill_cols].mean(axis=1) / limit_safe

    # 2. Tỉ lệ thanh toán PAY_AMTk / BILL_AMT_{k+1}
    pay_ratios = []
    for k in range(1, 6):
        denom = np.maximum(df[f"BILL_AMT{k+1}"].values, 0.0) + 100.0
        ratio = np.clip(df[f"PAY_AMT{k}"].values / denom, 0.0, 5.0)
        col_name = f"PAY_RATIO_{k}"
        df[col_name] = ratio
        pay_ratios.append(col_name)
    df["PAY_RATIO_AVG"] = df[pay_ratios].mean(axis=1)

    # 3. Các đặc trưng lịch sử chậm trả
    pay_status_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    pay_mat = df[pay_status_cols].values
    df["TOTAL_DELAY_MONTHS"] = (pay_mat > 0).sum(axis=1)
    df["MAX_DELAY_MONTHS"] = pay_mat.max(axis=1)

    # Số tháng chậm trả liên tiếp gần nhất (bắt đầu từ PAY_0)
    consec = np.zeros(len(df), dtype=int)
    still_delayed = np.ones(len(df), dtype=bool)
    for col_idx in range(pay_mat.shape[1]):
        is_del = pay_mat[:, col_idx] > 0
        still_delayed = still_delayed & is_del
        consec += still_delayed.astype(int)
    df["RECENT_CONSEC_DELAY"] = consec

    # 4. Xu hướng dư nợ 6 tháng (thời gian t = 1..6 ứng với BILL_AMT6..BILL_AMT1)
    # BILL_AMT6 là tháng 4 (t=1), ..., BILL_AMT1 là tháng 9 (t=6)
    bills_chrono = df[["BILL_AMT6", "BILL_AMT5", "BILL_AMT4", "BILL_AMT3", "BILL_AMT2", "BILL_AMT1"]].values.astype(float)
    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    t_centered = t - t.mean()
    denom_t = np.sum(t_centered ** 2)
    bills_centered = bills_chrono - bills_chrono.mean(axis=1, keepdims=True)
    df["DEBT_TREND_6M"] = (bills_centered @ t_centered) / denom_t

    # 5. Tỉ lệ thanh toán trung bình trên hạn mức
    pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
    df["PAY_TO_LIMIT_AVG"] = df[pay_amt_cols].mean(axis=1) / limit_safe

    return df


def verify_payment_alignment(df_train: pd.DataFrame) -> pd.DataFrame:
    """
    Kiểm chứng giả định trong Đề 2: PAY_AMT_k thanh toán cho sao kê BILL_AMT_{k+1}.
    Tính tương quan giữa PAY_AMT_k với BILL_AMT_{k+1} so với BILL_AMT_k.
    """
    rows = []
    for k in range(1, 6):
        c_next = float(df_train[f"PAY_AMT{k}"].corr(df_train[f"BILL_AMT{k+1}"]))
        c_curr = float(df_train[f"PAY_AMT{k}"].corr(df_train[f"BILL_AMT{k}"]))
        rows.append({
            "Cặp thanh toán": f"PAY_AMT{k}",
            "Tương quan với BILL_AMT{k+1} (tháng trước)": round(c_next, 4),
            "Tương quan với BILL_AMT{k} (cùng tháng)": round(c_curr, 4),
            "Kết luận": "Khớp kỳ sao kê tháng trước" if c_next >= c_curr else "Tương đương"
        })
    return pd.DataFrame(rows)


def rank_features_fisher_iv(df_train: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Tính Fisher Score và IV cho danh sách đặc trưng trên tập Train (Khối B6.1 & B6.2)."""
    y_tr = df_train[TARGET_COL].values
    cat_cols = {"SEX", "EDUCATION", "MARRIAGE"}
    rows = []
    for col in feature_cols:
        is_cat = col in cat_cols
        f_score = calc_fisher_score(df_train[col].values.astype(float), y_tr)
        iv_val = calc_iv_single(df_train[col], y_tr, is_categorical=is_cat)
        if iv_val < 0.02:
            strength = "Rất yếu (Vô ích)"
        elif iv_val < 0.10:
            strength = "Yếu"
        elif iv_val < 0.30:
            strength = "Trung bình"
        elif iv_val < 0.50:
            strength = "Mạnh"
        else:
            strength = "Rất mạnh"
        rows.append({
            "Đặc trưng": col,
            "Thang đo": ORIGINAL_FEATURE_SCALES.get(col, "Tỉ lệ / Thứ bậc (Mới)"),
            "Nhóm": "Biến gốc" if col in ORIGINAL_FEATURE_SCALES else "Đặc trưng mới",
            "Fisher Score": f_score,
            "IV": iv_val,
            "Sức mạnh dự báo (theo IV)": strength,
        })
    res = pd.DataFrame(rows).sort_values(by="IV", ascending=False).reset_index(drop=True)
    return res


def select_features_three_families(
    df_train_fe: pd.DataFrame,
    feature_cols: List[str],
    top_k: int = 12,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Chọn đặc trưng theo 3 họ trên tập Train (Khối B6.4):
      1. Lọc (Filter): Top-K theo Information Value (IV) và Fisher.
      2. Nhúng (Embedded): Hồi quy Logistic với chính quy hóa L1 (Lasso).
      3. Bọc (Wrapper): Sequential Forward Selection (SFS) với k-fold trên Train.
    """
    # Mã hóa one-hot cho biến định danh trước khi đưa vào L1 và SFS
    df_enc = pd.get_dummies(df_train_fe[feature_cols], columns=["SEX", "EDUCATION", "MARRIAGE"], drop_first=True, dtype=float)
    enc_cols = df_enc.columns.tolist()
    X_tr = df_enc.values
    y_tr = df_train_fe[TARGET_COL].values

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)

    # 1. Filter: IV
    rank_df = rank_features_fisher_iv(df_train_fe, feature_cols)
    filter_selected = rank_df["Đặc trưng"].head(top_k).tolist()

    # 2. Embedded: L1 Logistic Regression
    l1_clf = LogisticRegression(penalty="l1", solver="liblinear", C=0.05, random_state=seed, max_iter=500)
    l1_clf.fit(X_tr_sc, y_tr)
    coefs = np.abs(l1_clf.coef_[0])
    l1_order = np.argsort(coefs)[::-1]
    embedded_selected = [enc_cols[i] for i in l1_order[:top_k] if coefs[i] > 1e-4]

    # 3. Wrapper: Sequential Forward Selection (dùng mẫu con phân tầng 3000 từ Train để tối ưu thời gian)
    rng = np.random.default_rng(seed)
    sub_n = min(3000, len(y_tr))
    sub_idx = rng.choice(len(y_tr), size=sub_n, replace=False)
    sfs = SequentialFeatureSelector(
        LogisticRegression(max_iter=300, random_state=seed),
        n_features_to_select=min(8, len(enc_cols)),
        direction="forward",
        scoring="roc_auc",
        cv=3,
        n_jobs=1,
    )
    sfs.fit(X_tr_sc[sub_idx], y_tr[sub_idx])
    wrapper_selected = [enc_cols[i] for i, sel in enumerate(sfs.get_support()) if sel]

    return {
        "ranking_df": rank_df,
        "filter_iv_top": filter_selected,
        "embedded_l1": embedded_selected,
        "wrapper_sfs": wrapper_selected,
        "encoded_feature_names": enc_cols,
        "l1_coefs": pd.DataFrame({"Đặc trưng (mã hóa)": enc_cols, "|Hệ số L1|": coefs}).sort_values("|Hệ số L1|", ascending=False),
    }


def evaluate_feature_sets_hughes(
    df_train_fe: pd.DataFrame,
    df_val_fe: pd.DataFrame,
    orig_cols: List[str],
    all_cols: List[str],
    selected_cols: List[str],
    seed: int = 2027,
) -> pd.DataFrame:
    """
    So sánh hiệu năng mô hình Hồi quy Logistic (tự cài đặt GD từ optim_linear.py)
    trên các tập đặc trưng để đánh giá hiện tượng Hughes (Khối B6.5):
      (i) Đặc trưng gốc
      (ii) Gốc + Đặc trưng mới
      (iii) Tập đặc trưng sau chọn lọc (Selected)
    Kèm độ lệch chuẩn qua 5 hạt giống mini-batch (hoặc bootstrap trên Val).
    """
    y_tr = df_train_fe[TARGET_COL].values
    y_val = df_val_fe[TARGET_COL].values

    configs = [
        ("(i) Đặc trưng gốc (One-hot)", orig_cols),
        ("(ii) Gốc + Đặc trưng mới (One-hot)", all_cols),
        ("(iii) Sau chọn lọc IV Top-12", selected_cols),
    ]

    rows = []
    for name, cols in configs:
        cat_in = [c for c in ["SEX", "EDUCATION", "MARRIAGE"] if c in cols]
        df_tr_sub = pd.get_dummies(df_train_fe[cols], columns=cat_in, drop_first=True, dtype=float)
        df_val_sub = pd.get_dummies(df_val_fe[cols], columns=cat_in, drop_first=True, dtype=float)
        df_val_sub = df_val_sub.reindex(columns=df_tr_sub.columns, fill_value=0.0)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(df_tr_sub.values)
        X_val = scaler.transform(df_val_sub.values)

        aucs = []
        for s_offset in range(5):
            res_lr = train_logistic_regression(
                X_tr, y_tr, method="mini-batch", lr=0.05, epochs=40, batch_size=256, alpha=0.01, seed=seed + s_offset
            )
            p_val = predict_proba_linear(X_val, res_lr["w"], res_lr["b"])
            aucs.append(float(roc_auc_score(y_val, p_val)))

        mean_auc = float(np.mean(aucs))
        std_auc = float(np.std(aucs, ddof=1))
        rows.append({
            "Tập đặc trưng": name,
            "Số chiều (sau One-hot)": X_tr.shape[1],
            "ROC-AUC (Val) Trung bình": round(mean_auc, 4),
            "Độ lệch chuẩn (5 seeds)": round(std_auc, 5),
            "Gini": round(2 * mean_auc - 1, 4),
        })
    return pd.DataFrame(rows)


def extract_b7_hand_calc_samples(
    df_train: pd.DataFrame,
    orig_cols: List[str],
    seed: int = 2027,
) -> Tuple[List[str], pd.DataFrame]:
    """
    Hỗ trợ Khối B7 (Phụ lục A - Tính tay đối chiếu):
    Chọn đúng 2 đặc trưng gốc có tiêu chí Fisher lớn nhất trên tập huấn luyện,
    chuẩn hóa z-score theo tập huấn luyện, và lấy 6 mẫu (3 mẫu +1, 3 mẫu -1)
    theo đúng đoạn mã quy định trong Đề bài (thứ tự xen kẽ +, -, +, -, +, -).
    """
    y_train = df_train[TARGET_COL].values
    fisher_scores = {
        col: calc_fisher_score(df_train[col].values.astype(float), y_train)
        for col in orig_cols
    }
    top2_cols = [k for k, _ in sorted(fisher_scores.items(), key=lambda kv: kv[1], reverse=True)[:2]]

    X_top2 = df_train[top2_cols].values.astype(float)
    mu = X_top2.mean(axis=0)
    sigma = X_top2.std(axis=0)
    X_z = (X_top2 - mu) / np.where(sigma == 0, 1.0, sigma)

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    idx = [int(p[0]), int(n[0]), int(p[1]), int(n[1]), int(p[2]), int(n[2])]

    rows = []
    for order_i, row_i in enumerate(idx, start=1):
        y01 = int(y_train[row_i])
        rows.append({
            "Thứ tự duyệt": order_i,
            "Chỉ số trong Train": row_i,
            "Nhãn y (Logistic {0,1})": y01,
            "Nhãn y (PLA ±1)": 1 if y01 == 1 else -1,
            f"{top2_cols[0]} (gốc)": float(X_top2[row_i, 0]),
            f"{top2_cols[1]} (gốc)": float(X_top2[row_i, 1]),
            f"x1 = {top2_cols[0]} (z-score)": round(float(X_z[row_i, 0]), 4),
            f"x2 = {top2_cols[1]} (z-score)": round(float(X_z[row_i, 1]), 4),
        })
    return top2_cols, pd.DataFrame(rows)
