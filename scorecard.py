# -*- coding: utf-8 -*-
"""
Module của Thành viên 3: Thẻ điểm tín dụng (WoE/IV Scorecard - R1),
Chính sách can thiệp theo chi phí (R3), và Giải thích Top 5 rủi ro cao nhất (R4.a).
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd

from optim_linear import train_logistic_regression, predict_proba_linear
from mlp import forward as mlp_forward, relu, d_relu


TARGET_COL = "default payment next month"

# Hằng số quy đổi điểm chuẩn Đề 2 (R1): PDO = 20, 600 điểm tại odds 50:1
PDO = 20.0
BASE_POINTS = 600.0
BASE_ODDS = 50.0
FACTOR = PDO / np.log(2.0)                     # ~ 28.8539
OFFSET = BASE_POINTS - FACTOR * np.log(BASE_ODDS)  # ~ 487.1229


def _define_bins_and_fit_woe(
    df_train: pd.DataFrame,
    var_specs: List[Dict[str, Any]],
    eps: float = 0.5,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """
    Học ranh giới phân nhóm (binning) và giá trị WoE/IV CHỈ TRÊN TẬP TRAIN (không rò rỉ dữ liệu).
    Quy ước WoE: ln(%Good / %Bad), với Good = (y == 0), Bad = (y == 1).
    """
    y = df_train[TARGET_COL].values
    total_good = float((y == 0).sum())
    total_bad = float((y == 1).sum())

    woe_tables: Dict[str, pd.DataFrame] = {}
    bin_rules: Dict[str, Any] = {}

    for spec in var_specs:
        col = spec["col"]
        kind = spec["kind"]  # 'custom_cuts', 'quantile', 'categorical_map'
        s = df_train[col]

        if kind == "custom_cuts":
            edges = spec["edges"]
            labels = spec["labels"]
            binned = pd.cut(s, bins=edges, labels=labels, include_lowest=True)
            bin_rules[col] = {"kind": "custom_cuts", "edges": edges, "labels": labels}
        elif kind == "quantile":
            q = spec.get("q", 5)
            # Học các điểm cắt phân vị từ Train
            _, edges = pd.qcut(s, q=q, retbins=True, duplicates="drop")
            edges[0] = -np.inf
            edges[-1] = np.inf
            labels = [f"[{edges[i]:.2f}, {edges[i+1]:.2f}]" if i == 0 else f"({edges[i]:.2f}, {edges[i+1]:.2f}]" for i in range(len(edges) - 1)]
            binned = pd.cut(s, bins=edges, labels=labels, include_lowest=True)
            bin_rules[col] = {"kind": "custom_cuts", "edges": edges, "labels": labels}
        elif kind == "categorical_map":
            mapping = spec["mapping"]
            binned = s.map(mapping).fillna("Khác")
            bin_rules[col] = {"kind": "categorical_map", "mapping": mapping}
        else:
            raise ValueError(f"Không hỗ trợ kiểu binning: {kind}")

        df_tmp = pd.DataFrame({"bin": binned.astype(str), "y": y})
        grp = df_tmp.groupby("bin", sort=False)["y"].agg(["count", "sum"]).reset_index()

        # Sắp xếp lại theo thứ tự nhãn nếu có labels
        if "labels" in bin_rules[col]:
            order_map = {str(lbl): idx for idx, lbl in enumerate(bin_rules[col]["labels"])}
            grp["_ord"] = grp["bin"].map(order_map).fillna(999)
            grp = grp.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

        grp["good"] = grp["count"] - grp["sum"]
        grp["bad"] = grp["sum"]
        grp["bad_rate"] = grp["bad"] / np.maximum(grp["count"], 1)

        dist_good = (grp["good"] + eps) / (total_good + eps * len(grp))
        dist_bad = (grp["bad"] + eps) / (total_bad + eps * len(grp))
        grp["woe"] = np.log(dist_good / dist_bad)
        grp["iv_bin"] = (dist_good - dist_bad) * grp["woe"]
        grp["iv_total"] = grp["iv_bin"].sum()
        grp["feature"] = col

        woe_tables[col] = grp
        bin_rules[col]["woe_map"] = dict(zip(grp["bin"], grp["woe"]))
        bin_rules[col]["default_woe"] = 0.0

    return woe_tables, bin_rules


def transform_woe(df: pd.DataFrame, bin_rules: Dict[str, Any], features: List[str]) -> Tuple[np.ndarray, pd.DataFrame]:
    """Áp dụng ranh giới phân nhóm & WoE đã học từ Train lên bất kỳ tập nào (Train/Val/Test)."""
    X_woe = np.zeros((len(df), len(features)), dtype=float)
    bin_labels_df = pd.DataFrame(index=df.index)

    for j, col in enumerate(features):
        rule = bin_rules[col]
        s = df[col]
        if rule["kind"] == "custom_cuts":
            binned = pd.cut(s, bins=rule["edges"], labels=rule["labels"], include_lowest=True).astype(str)
        elif rule["kind"] == "categorical_map":
            binned = s.map(rule["mapping"]).fillna("Khác").astype(str)
        else:
            raise ValueError(f"Unknown rule kind: {rule['kind']}")

        bin_labels_df[col] = binned
        woe_vals = binned.map(rule["woe_map"]).fillna(rule["default_woe"]).values.astype(float)
        X_woe[:, j] = woe_vals

    return X_woe, bin_labels_df


def build_default_scorecard_specs() -> List[Dict[str, Any]]:
    """
    Cấu hình phân nhóm >= 8 biến (gồm biến gốc và biến tự xây dựng) theo nghiệp vụ tín dụng Đề 2,
    bảo đảm tính đơn điệu WoE cho các biến thứ bậc/tỉ lệ.
    """
    return [
        {
            "col": "PAY_0",
            "kind": "custom_cuts",
            "edges": [-np.inf, -2, -1, 0, 1, np.inf],
            "labels": ["[-2] Không dư nợ", "[-1] Trả đủ", "[0] Trả tối thiểu", "[1] Chậm 1 tháng", "[>=2] Chậm >=2 tháng"],
        },
        {
            "col": "MAX_DELAY_MONTHS",
            "kind": "custom_cuts",
            "edges": [-np.inf, -1, 0, 1, np.inf],
            "labels": ["<= -1 (Không chậm)", "0 (Trả tối thiểu)", "1 (Chậm tối đa 1T)", ">= 2 (Chậm >=2T)"],
        },
        {
            "col": "TOTAL_DELAY_MONTHS",
            "kind": "custom_cuts",
            "edges": [-np.inf, 0, 1, 3, np.inf],
            "labels": ["0 tháng chậm", "1 tháng chậm", "2-3 tháng chậm", ">= 4 tháng chậm"],
        },
        {
            "col": "LIMIT_BAL",
            "kind": "custom_cuts",
            "edges": [-np.inf, 50000, 140000, 240000, np.inf],
            "labels": ["<= 50k", "(50k, 140k]", "(140k, 240k]", "> 240k"],
        },
        {
            "col": "UTIL_1",
            "kind": "custom_cuts",
            "edges": [-np.inf, 0.1, 0.5, 0.85, np.inf],
            "labels": ["<= 10%", "(10%, 50%]", "(50%, 85%]", "> 85%"],
        },
        {
            "col": "UTIL_AVG_6M",
            "kind": "custom_cuts",
            "edges": [-np.inf, 0.1, 0.5, 0.85, np.inf],
            "labels": ["<= 10%", "(10%, 50%]", "(50%, 85%]", "> 85%"],
        },
        {
            "col": "PAY_AMT1",
            "kind": "custom_cuts",
            "edges": [-np.inf, 0, 2000, 5000, np.inf],
            "labels": ["= 0", "(0, 2.000]", "(2.000, 5.000]", "> 5.000"],
        },
        {
            "col": "PAY_RATIO_AVG",
            "kind": "custom_cuts",
            "edges": [-np.inf, 0.03, 0.10, 0.50, np.inf],
            "labels": ["<= 3%", "(3%, 10%]", "(10%, 50%]", "> 50%"],
        },
        {
            "col": "AGE",
            "kind": "custom_cuts",
            "edges": [-np.inf, 25, 35, 45, np.inf],
            "labels": ["<= 25 tuổi", "(25, 35]", "(35, 45]", "> 45 tuổi"],
        },
        {
            "col": "EDUCATION",
            "kind": "categorical_map",
            "mapping": {1: "1. Sau đại học", 2: "2. Đại học", 3: "3. THPT", 4: "4. Khác"},
        },
    ]


class CreditScorecard:
    """
    Thẻ điểm tín dụng chuẩn công nghiệp (R1):
    - Học WoE/IV trên tập Train.
    - Huấn luyện Hồi quy Logistic bằng Gradient Descent tự viết (optim_linear.py) trên ma trận WoE.
    - Quy đổi điểm theo PDO = 20, 600 điểm tại odds 50:1.
    """
    def __init__(self, specs: List[Dict[str, Any]] | None = None, eta: float = 0.05, epochs: int = 120, alpha: float = 0.005, seed: int = 2027):
        self.specs = specs if specs is not None else build_default_scorecard_specs()
        self.features = [s["col"] for s in self.specs]
        self.eta = eta
        self.epochs = epochs
        self.alpha = alpha
        self.seed = seed

        self.woe_tables: Dict[str, pd.DataFrame] = {}
        self.bin_rules: Dict[str, Any] = {}
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.loss_history: List[float] = []
        self.base_score: float = 0.0
        self.scorecard_table: pd.DataFrame = pd.DataFrame()

    def fit(self, df_train: pd.DataFrame) -> "CreditScorecard":
        # 1. Học WoE/IV trên Train
        self.woe_tables, self.bin_rules = _define_bins_and_fit_woe(df_train, self.specs)
        X_woe_tr, _ = transform_woe(df_train, self.bin_rules, self.features)
        y_tr = df_train[TARGET_COL].values.astype(float)

        # 2. Huấn luyện Logistic Regression bằng GD tự viết (Mini-batch từ optim_linear.py)
        res_lr = train_logistic_regression(
            X_woe_tr, y_tr, method="mini-batch", lr=self.eta, epochs=self.epochs, batch_size=256, alpha=self.alpha, seed=self.seed
        )
        self.w = res_lr["w"]
        self.b = float(res_lr["b"])
        self.loss_history = list(res_lr["loss_history"])

        # 3. Quy đổi sang bảng điểm thành phần
        # ln(odds tốt/xấu) = -(w^T * WoE + b)
        # Score = Offset + Factor * (-(w^T * WoE + b)) = (Offset - Factor * b) + sum_j (-Factor * w_j * WoE_j)
        self.base_score = float(OFFSET - FACTOR * self.b)
        m = len(self.features)
        base_per_feat = self.base_score / m

        rows = []
        for j, col in enumerate(self.features):
            tbl = self.woe_tables[col].copy()
            w_j = float(self.w[j])
            tbl["weight_w"] = w_j
            tbl["points_var_only"] = -FACTOR * w_j * tbl["woe"]
            tbl["points_with_base"] = base_per_feat + tbl["points_var_only"]
            rows.append(tbl)

        self.scorecard_table = pd.concat(rows, ignore_index=True)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X_woe, _ = transform_woe(df, self.bin_rules, self.features)
        return predict_proba_linear(X_woe, self.w, self.b)

    def score_customers(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Trả về:
          - model_scores: điểm tính trực tiếp từ công thức Offset + Factor * ln(odds tốt/xấu)
          - sum_component_scores: tổng điểm từ các thành phần (khớp model_scores đến 1e-6)
          - detail_points_df: bảng điểm thành phần của từng biến (chưa gồm base_score, và có cột tổng)
        """
        X_woe, bin_labels_df = transform_woe(df, self.bin_rules, self.features)
        logit_bad = X_woe @ self.w + self.b
        ln_odds_good_bad = -logit_bad
        model_scores = OFFSET + FACTOR * ln_odds_good_bad

        m = len(self.features)
        base_per_feat = self.base_score / m
        comp_points = np.zeros_like(X_woe)
        var_only_points = np.zeros_like(X_woe)
        for j in range(m):
            var_only_points[:, j] = -FACTOR * float(self.w[j]) * X_woe[:, j]
            comp_points[:, j] = base_per_feat + var_only_points[:, j]

        sum_component_scores = comp_points.sum(axis=1)
        detail_df = pd.DataFrame(var_only_points, columns=[f"pts_{c}" for c in self.features], index=df.index)
        for c in self.features:
            detail_df[f"bin_{c}"] = bin_labels_df[c].values
        detail_df["Base_Score"] = self.base_score
        detail_df["Model_Score"] = model_scores
        detail_df["Sum_Components_Score"] = sum_component_scores
        detail_df["PD_Pred"] = predict_proba_linear(X_woe, self.w, self.b)
        return model_scores, sum_component_scores, detail_df


def evaluate_cost_policy(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    c_fn: float = 5.0,
    c_fp: float = 1.0,
    tau: float = 1.0 / 6.0,
) -> Dict[str, float]:
    """
    Đánh giá chính sách can thiệp theo chi phí (R3):
    - Dự đoán can thiệp (flag = 1) nếu y_prob >= tau.
    - Bỏ sót 1 khách hàng vỡ nợ (FN: y_true=1, flag=0) tốn c_fn = 5.
    - Can thiệp nhầm 1 khách hàng tốt (FP: y_true=0, flag=1) tốn c_fp = 1.
    """
    y_flag = (y_prob >= tau).astype(int)
    fn = float(np.sum((y_true == 1) & (y_flag == 0)))
    fp = float(np.sum((y_true == 0) & (y_flag == 1)))
    tp = float(np.sum((y_true == 1) & (y_flag == 1)))
    total_pos = max(float(np.sum(y_true == 1)), 1.0)
    n = float(len(y_true))

    total_cost = c_fn * fn + c_fp * fp
    avg_cost = total_cost / n
    intervention_rate = float(np.mean(y_flag))
    missed_default_rate = fn / total_pos  # = 1 - Recall

    return {
        "tau": float(tau),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "total_cost": total_cost,
        "avg_cost_per_customer": avg_cost,
        "intervention_rate": intervention_rate,
        "missed_default_rate": missed_default_rate,
        "recall": tp / total_pos,
    }


def find_optimal_tau_on_val(
    y_val: np.ndarray,
    p_val: np.ndarray,
    c_fn: float = 5.0,
    c_fp: float = 1.0,
) -> Tuple[float, pd.DataFrame]:
    """Tìm ngưỡng tối ưu thực nghiệm trên tập Validation và xuất đường cong chiến lược."""
    taus = np.linspace(0.02, 0.80, 157)
    records = [evaluate_cost_policy(y_val, p_val, c_fn=c_fn, c_fp=c_fp, tau=float(t)) for t in taus]
    curve_df = pd.DataFrame(records)
    best_idx = int(curve_df["total_cost"].idxmin())
    best_tau = float(curve_df.loc[best_idx, "tau"])
    return best_tau, curve_df


def explain_top_risk_customers(
    scorecard: CreditScorecard,
    df_test: pd.DataFrame,
    top_n: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Yêu cầu R4 (phần a): Lấy top_n (5) khách hàng rủi ro cao nhất trong tập kiểm tra
    (điểm Scorecard thấp nhất / PD cao nhất) và nêu 3 lý do hàng đầu kéo điểm xuống nhiều nhất.
    """
    model_scores, _, detail_df = scorecard.score_customers(df_test)
    df_work = df_test.copy()
    df_work["Score"] = model_scores
    df_work["PD_Pred"] = detail_df["PD_Pred"].values
    df_work["Test_Row_Index"] = df_test.index

    # Sắp xếp điểm tăng dần (rủi ro cao nhất ở đầu)
    top_risk_idx = np.argsort(model_scores)[:top_n]

    # Tính điểm tối đa (best-case) hoặc điểm trung bình của từng biến để đo mức "kéo điểm xuống"
    # Dùng mức kéo xuống so với điểm tối đa của biến đó (hoặc phần đóng góp âm -Factor * w_j * WoE_j < 0)
    # Điểm kéo xuống = (Điểm biến tốt nhất - Điểm biến hiện tại)
    max_var_pts = {}
    for col in scorecard.features:
        sub = scorecard.scorecard_table[scorecard.scorecard_table["feature"] == col]
        max_var_pts[col] = float(sub["points_var_only"].max())

    summary_rows = []
    reason_rows = []

    for rank_i, idx in enumerate(top_risk_idx, start=1):
        row_detail = detail_df.loc[idx]
        drops = []
        for col in scorecard.features:
            pts = float(row_detail[f"pts_{col}"])
            drop_from_best = max_var_pts[col] - pts
            bin_lbl = row_detail[f"bin_{col}"]
            drops.append((col, bin_lbl, pts, drop_from_best))

        # Sắp xếp theo mức kéo tụt điểm giảm dần (hoặc pts thấp nhất)
        drops_sorted = sorted(drops, key=lambda x: (-x[3], x[2]))
        top3 = drops_sorted[:3]

        summary_rows.append({
            "Hạng rủi ro": rank_i,
            "Chỉ số mẫu (Test)": int(idx),
            "Nhãn thực tế": int(df_test.loc[idx, TARGET_COL]),
            "Điểm Scorecard": round(float(model_scores[idx]), 2),
            "PD dự báo": round(float(row_detail["PD_Pred"]), 4),
            "Lý do 1 (kéo tụt nhiều nhất)": f"{top3[0][0]} = {top3[0][1]} (lệch -{top3[0][3]:.1f}đ)",
            "Lý do 2": f"{top3[1][0]} = {top3[1][1]} (lệch -{top3[1][3]:.1f}đ)",
            "Lý do 3": f"{top3[2][0]} = {top3[2][1]} (lệch -{top3[2][3]:.1f}đ)",
        })
        for r_idx, (col, b_lbl, pts, drop) in enumerate(top3, start=1):
            reason_rows.append({
                "Hạng rủi ro": rank_i,
                "Chỉ số mẫu (Test)": int(idx),
                "Điểm Scorecard": round(float(model_scores[idx]), 2),
                "Thứ tự lý do": r_idx,
                "Đặc trưng": col,
                "Nhóm giá trị": b_lbl,
                "Điểm thành phần (biến)": round(pts, 2),
                "Mức kéo tụt so với nhóm tốt nhất": round(-drop, 2),
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(reason_rows)


def compute_mlp_grad_x_input(
    X_sample: np.ndarray,
    mlp_params: List[List[np.ndarray]],
    act=relu,
    d_act=d_relu,
) -> np.ndarray:
    """
    Tính độ nhạy (gradient × đầu vào) của logit đầu ra z^(L) theo từng đặc trưng đầu vào x_j
    cho mạng MLP (phục vụ đối chiếu giải thích R4.a).
    Giá trị dương lớn => đặc trưng đó đang đẩy xác suất vỡ nợ lên cao nhất.
    """
    _, cache = mlp_forward(X_sample, mlp_params, act=act)
    L = len(mlp_params)
    # Đạo hàm của logit tầng ra z^(L) theo chính nó là 1
    delta = np.ones((X_sample.shape[0], 1), dtype=float)
    for l in range(L - 1, -1, -1):
        W = mlp_params[l][0]
        if l > 0:
            delta = (delta @ W) * d_act(cache[l - 1][0])
        else:
            grad_x = delta @ W
    return grad_x * X_sample


def compare_top_risk_scorecard_vs_mlp(
    top5_summary: pd.DataFrame,
    X_test_scaled: np.ndarray,
    feature_names: List[str],
    mlp_params: List[List[np.ndarray]],
    p_mlp_test: np.ndarray,
    act=relu,
    d_act=d_relu,
) -> pd.DataFrame:
    """
    Đối chiếu trực tiếp Top 3 lý do hàng đầu từ Thẻ điểm (Scorecard) với
    Top 3 đặc trưng đẩy rủi ro lên mạnh nhất theo MLP (gradient × đầu vào) cho 5 khách hàng R4.a.
    """
    indices = top5_summary["Chỉ số mẫu (Test)"].astype(int).tolist()
    X_sub = X_test_scaled[indices]
    attributions = compute_mlp_grad_x_input(X_sub, mlp_params, act=act, d_act=d_act)

    rows = []
    for i, idx in enumerate(indices):
        attr_i = attributions[i]
        # Lấy 3 đặc trưng có đóng góp dương lớn nhất (đẩy xác suất vỡ nợ tăng mạnh nhất)
        top3_j = np.argsort(attr_i)[::-1][:3]
        mlp_reasons = [f"{feature_names[j]} ({attr_i[j]:+.2f})" for j in top3_j]

        sc_row = top5_summary.iloc[i]
        rows.append({
            "Hạng": int(sc_row["Hạng rủi ro"]),
            "Mẫu Test": idx,
            "Nhãn": int(sc_row["Nhãn thực tế"]),
            "PD Scorecard": round(float(sc_row["PD dự báo"]), 4),
            "PD MLP": round(float(p_mlp_test[idx]), 4),
            "Top 3 lý do từ Thẻ điểm (Scorecard)": "; ".join([
                str(sc_row["Lý do 1 (kéo tụt nhiều nhất)"]).split(" (")[0],
                str(sc_row["Lý do 2"]).split(" (")[0],
                str(sc_row["Lý do 3"]).split(" (")[0],
            ]),
            "Top 3 đặc trưng từ MLP (grad × input)": "; ".join(mlp_reasons),
        })
    return pd.DataFrame(rows)
