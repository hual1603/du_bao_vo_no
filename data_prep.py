"""
data_prep.py - Làm sạch dữ liệu, kiểm chứng mã ẩn, chia 60/20/20 chống rò rỉ và vẽ EDA (Khối B1).
Bộ dữ liệu: Default of Credit Card Clients (UCI ID 350).
Mã nhóm mặc định: G = 10 -> SEED = 2026 + 10 = 2036.
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

DEFAULT_GROUP_G = 10
DEFAULT_SEED = 2026 + DEFAULT_GROUP_G

TARGET_COL = "default payment next month"
CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMT_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
RAW_FEATURE_COLS = (
    ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    + PAY_STATUS_COLS
    + BILL_AMT_COLS
    + PAY_AMT_COLS
)

_VAR_META = {
    "LIMIT_BAL": ("X1", "Tỉ lệ", "NT$", "Hạn mức tín dụng cấp cho khách hàng", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "SEX": ("X2", "Định danh", "Mã phân loại", "Giới tính (1 = Nam, 2 = Nữ)", "Mã hóa One-Hot (drop_first=True)"),
    "EDUCATION": ("X3", "Định danh", "Mã phân loại", "Trình độ học vấn (1=Sau ĐH, 2=ĐH, 3=THPT, 4=Khác)", "Gộp mã ẩn {0, 5, 6} -> 4 ('Khác'), One-Hot"),
    "MARRIAGE": ("X4", "Định danh", "Mã phân loại", "Tình trạng hôn nhân (1=Kết hôn, 2=Độc thân, 3=Khác)", "Gộp mã ẩn {0} -> 3 ('Khác'), One-Hot"),
    "AGE": ("X5", "Tỉ lệ", "Năm", "Tuổi khách hàng tại thời điểm quan sát", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "PAY_0": ("X6", "Thứ tự", "Tháng", "Trạng thái trả nợ tháng 09/2005 (-2,-1,0,1..8; tên gốc PAY_0)", "Giữ nguyên mã gốc sau khi kiểm chứng -2/-1/0"),
    "PAY_2": ("X7", "Thứ tự", "Tháng", "Trạng thái trả nợ tháng 08/2005", "Giữ nguyên mã gốc, chuẩn hóa z-score theo Train"),
    "PAY_3": ("X8", "Thứ tự", "Tháng", "Trạng thái trả nợ tháng 07/2005", "Giữ nguyên mã gốc, chuẩn hóa z-score theo Train"),
    "PAY_4": ("X9", "Thứ tự", "Tháng", "Trạng thái trả nợ tháng 06/2005", "Giữ nguyên mã gốc, chuẩn hóa z-score theo Train"),
    "PAY_5": ("X10", "Thứ tự", "Tháng", "Trạng thái trả nợ tháng 05/2005", "Giữ nguyên mã gốc, chuẩn hóa z-score theo Train"),
    "PAY_6": ("X11", "Thứ tự", "Tháng", "Trạng thái trả nợ tháng 04/2005", "Giữ nguyên mã gốc, chuẩn hóa z-score theo Train"),
    "BILL_AMT1": ("X12", "Tỉ lệ", "NT$", "Dư nợ sao kê tháng 09/2005", "Giữ nguyên (kể cả số âm trả dư), z-score theo Train"),
    "BILL_AMT2": ("X13", "Tỉ lệ", "NT$", "Dư nợ sao kê tháng 08/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "BILL_AMT3": ("X14", "Tỉ lệ", "NT$", "Dư nợ sao kê tháng 07/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "BILL_AMT4": ("X15", "Tỉ lệ", "NT$", "Dư nợ sao kê tháng 06/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "BILL_AMT5": ("X16", "Tỉ lệ", "NT$", "Dư nợ sao kê tháng 05/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "BILL_AMT6": ("X17", "Tỉ lệ", "NT$", "Dư nợ sao kê tháng 04/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "PAY_AMT1": ("X18", "Tỉ lệ", "NT$", "Số tiền thanh toán thực tế tháng 09/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "PAY_AMT2": ("X19", "Tỉ lệ", "NT$", "Số tiền thanh toán thực tế tháng 08/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "PAY_AMT3": ("X20", "Tỉ lệ", "NT$", "Số tiền thanh toán thực tế tháng 07/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "PAY_AMT4": ("X21", "Tỉ lệ", "NT$", "Số tiền thanh toán thực tế tháng 06/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "PAY_AMT5": ("X22", "Tỉ lệ", "NT$", "Số tiền thanh toán thực tế tháng 05/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
    "PAY_AMT6": ("X23", "Tỉ lệ", "NT$", "Số tiền thanh toán thực tế tháng 04/2005", "Giữ nguyên, chuẩn hóa z-score theo Train"),
}


def load_raw_dataframe(filepath: str) -> pd.DataFrame:
    """Đọc tệp UCI .xls/.csv, xử lý cấu trúc 2 dòng tiêu đề và loại bỏ cột ID."""
    if filepath.lower().endswith(".csv"):
        df = pd.read_csv(filepath)
    else:
        xls = pd.ExcelFile(filepath)
        sheet_name = xls.sheet_names[0]
        header_preview = pd.read_excel(filepath, sheet_name=sheet_name, header=None, nrows=2)
        first_row_vals = [str(v) for v in header_preview.iloc[0].tolist()]
        has_two_headers = any(v.startswith("X1") for v in first_row_vals)
        header_row = 1 if has_two_headers else 0
        df = pd.read_excel(filepath, sheet_name=sheet_name, header=header_row)

    df.columns = [str(c).strip() for c in df.columns]
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    assert "PAY_0" in df.columns, "Thiếu cột PAY_0 trong cấu trúc dữ liệu."
    assert TARGET_COL in df.columns, f"Thiếu cột nhãn '{TARGET_COL}'."
    assert df.shape[0] == 30000 and df.shape[1] == 24, f"Kích thước bất thường: {df.shape}"
    assert int(df.isnull().sum().sum()) == 0, "Phát hiện giá trị thiếu trong dữ liệu gốc."
    return df


def clean_hidden_codes(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Chuẩn hóa các mã ẩn của EDUCATION {0,5,6}->4 và MARRIAGE {0}->3."""
    df = df_raw.copy()

    edu_before = {int(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()}
    mar_before = {int(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()}

    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    edu_after = {int(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()}
    mar_after = {int(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()}

    cleaning_stats = {
        "education_before": edu_before,
        "education_after": edu_after,
        "education_merged_count": int(sum(edu_before.get(k, 0) for k in (0, 5, 6))),
        "marriage_before": mar_before,
        "marriage_after": mar_after,
        "marriage_merged_count": int(mar_before.get(0, 0)),
        "missing_values": int(df.isnull().sum().sum()),
    }
    return df, cleaning_stats


def analyze_hidden_pay_codes(df: pd.DataFrame, pay_col: str = "PAY_0") -> pd.DataFrame:
    """Kiểm chứng ý nghĩa mã ẩn {-2, -1, 0} của PAY_x bằng đối chiếu BILL_AMT và PAY_AMT."""
    if pay_col == "PAY_0":
        bill_curr, bill_prev, pay_curr = "BILL_AMT1", "BILL_AMT2", "PAY_AMT1"
    else:
        idx = int(pay_col.split("_")[1])
        bill_curr = f"BILL_AMT{idx}"
        bill_prev = f"BILL_AMT{min(idx + 1, 6)}"
        pay_curr = f"PAY_AMT{idx}"

    total_n = len(df)
    rows = []
    for code in sorted(df[pay_col].unique()):
        sub = df[df[pay_col] == code]
        ratio_med = float((sub[pay_curr] / sub[bill_prev].clip(lower=1)).median())
        if code == -2:
            meaning = "Không tiêu dùng / không phát sinh dư nợ phải trả"
        elif code == -1:
            meaning = "Thanh toán đầy đủ đúng hạn"
        elif code == 0:
            meaning = "Sử dụng tín dụng quay vòng (trả tối thiểu ~5-6% sao kê)"
        else:
            meaning = f"Chậm thanh toán {int(code)} tháng"

        rows.append(
            {
                "PAY_0": int(code),
                "So_Mau": int(len(sub)),
                "Ti_Le_Mau_Pct": round(100.0 * len(sub) / total_n, 2),
                "Ti_Le_Vo_No_Pct": round(100.0 * float(sub[TARGET_COL].mean()), 2),
                "BILL1_Trung_Vi": round(float(sub[bill_curr].median()), 1),
                "BILL2_Trung_Vi": round(float(sub[bill_prev].median()), 1),
                "PAY1_Trung_Vi": round(float(sub[pay_curr].median()), 1),
                "Ty_Le_BILL1_Le0_Pct": round(100.0 * float((sub[bill_curr] <= 0).mean()), 2),
                "Ty_Le_PAY1_Eq0_Pct": round(100.0 * float((sub[pay_curr] == 0).mean()), 2),
                "Trung_Vi_PAY1_Tren_BILL2": round(ratio_med, 4),
                "Dien_Giai_Nghiep_Vu": meaning,
            }
        )
    return pd.DataFrame(rows)


def build_data_dictionary(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Lập bảng từ điển đầy đủ 23 biến gốc kèm đơn vị, kiểu dữ liệu, thang đo và miền giá trị."""
    rows = []
    for col in RAW_FEATURE_COLS:
        code, scale_type, unit, desc, prep = _VAR_META[col]
        if col in ("SEX", "EDUCATION", "MARRIAGE") or (col.startswith("PAY_") and not col.startswith("PAY_AMT")):
            uniq = sorted(int(v) for v in df_raw[col].unique())
            domain = "{" + ", ".join(str(u) for u in uniq) + "}"
        else:
            vmin, vmax = df_raw[col].min(), df_raw[col].max()
            domain = f"[{vmin:,.0f}; {vmax:,.0f}] (trung vị {df_raw[col].median():,.0f})"
        rows.append(
            {
                "Ma_Bien": code,
                "Ten_Cot": col,
                "Kieu_Du_Lieu": str(df_raw[col].dtype),
                "Don_Vi": unit,
                "Thang_Do": scale_type,
                "Mien_Gia_Tri": domain,
                "Y_Nghia_Nghiep_Vu": desc,
                "Xu_Ly_Tien_Xu_Ly": prep,
            }
        )
    return pd.DataFrame(rows)


def encode_and_scale_split(
    df_tr: pd.DataFrame,
    df_val: pd.DataFrame,
    df_te: pd.DataFrame,
    categorical_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], StandardScaler]:
    """Mã hóa One-Hot (dựa trên tập Train) và chuẩn hóa z-score (chỉ fit trên tập Train)."""
    cat_cols = CATEGORICAL_COLS if categorical_cols is None else categorical_cols
    drop_cols = [TARGET_COL] if TARGET_COL in df_tr.columns else []

    tr_feat = df_tr.drop(columns=drop_cols)
    val_feat = df_val.drop(columns=[c for c in drop_cols if c in df_val.columns])
    te_feat = df_te.drop(columns=[c for c in drop_cols if c in df_te.columns])

    active_cats = [c for c in cat_cols if c in tr_feat.columns]
    if active_cats:
        tr_enc = pd.get_dummies(tr_feat, columns=active_cats, drop_first=True, dtype=float)
        feature_names = list(tr_enc.columns)
        val_enc = pd.get_dummies(val_feat, columns=active_cats, drop_first=True, dtype=float).reindex(
            columns=feature_names, fill_value=0.0
        )
        te_enc = pd.get_dummies(te_feat, columns=active_cats, drop_first=True, dtype=float).reindex(
            columns=feature_names, fill_value=0.0
        )
    else:
        tr_enc, val_enc, te_enc = tr_feat, val_feat, te_feat
        feature_names = list(tr_enc.columns)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(tr_enc.values.astype(float))
    X_val = scaler.transform(val_enc.values.astype(float))
    X_te = scaler.transform(te_enc.values.astype(float))
    return X_tr, X_val, X_te, feature_names, scaler


def prepare_data_bundle(
    filepath: str,
    group_g: int = DEFAULT_GROUP_G,
    seed: int | None = None,
) -> dict:
    """Thực hiện toàn bộ tiền xử lý chống rò rỉ và đóng gói dữ liệu cho các mô-đun."""
    resolved_seed = (2026 + int(group_g)) if seed is None else int(seed)
    df_raw = load_raw_dataframe(filepath)
    df_clean, cleaning_stats = clean_hidden_codes(df_raw)

    y_all = df_clean[TARGET_COL].values.astype(int)
    idx_all = np.arange(len(df_clean))

    train_idx, temp_idx, y_tr, y_temp = train_test_split(
        idx_all, y_all, test_size=0.4, stratify=y_all, random_state=resolved_seed
    )
    val_idx, test_idx, y_val, y_te = train_test_split(
        temp_idx, y_temp, test_size=0.5, stratify=y_temp, random_state=resolved_seed
    )

    assert len(train_idx) == 18000 and len(val_idx) == 6000 and len(test_idx) == 6000
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0
    assert abs(y_tr.mean() - y_val.mean()) < 1e-3 and abs(y_tr.mean() - y_te.mean()) < 1e-3

    df_tr = df_clean.iloc[train_idx].reset_index(drop=True)
    df_val = df_clean.iloc[val_idx].reset_index(drop=True)
    df_te = df_clean.iloc[test_idx].reset_index(drop=True)

    X_tr, X_val, X_te, feature_names, scaler = encode_and_scale_split(df_tr, df_val, df_te)

    # Cũng giữ bản chưa chuẩn hóa (unscaled) cho thí nghiệm B3.3 & B4.3
    tr_unsc = pd.get_dummies(
        df_tr.drop(columns=[TARGET_COL]), columns=CATEGORICAL_COLS, drop_first=True, dtype=float
    )
    val_unsc = pd.get_dummies(
        df_val.drop(columns=[TARGET_COL]), columns=CATEGORICAL_COLS, drop_first=True, dtype=float
    ).reindex(columns=feature_names, fill_value=0.0)
    te_unsc = pd.get_dummies(
        df_te.drop(columns=[TARGET_COL]), columns=CATEGORICAL_COLS, drop_first=True, dtype=float
    ).reindex(columns=feature_names, fill_value=0.0)

    assert np.max(np.abs(X_tr.mean(axis=0))) < 1e-12
    assert np.max(np.abs(X_tr.std(axis=0, ddof=0) - 1.0)) < 1e-12

    split_rows = []
    for name, y_sub in [
        ("Huấn luyện (Train)", y_tr),
        ("Kiểm định (Validation)", y_val),
        ("Kiểm tra (Test)", y_te),
        ("Toàn bộ (Total)", y_all),
    ]:
        n_sub = len(y_sub)
        n_pos = int(y_sub.sum())
        n_neg = int(n_sub - n_pos)
        split_rows.append(
            {
                "Tap_Du_Lieu": name,
                "So_Mau": n_sub,
                "Ty_Le_Tap_Pct": round(100.0 * n_sub / len(y_all), 2),
                "Khong_Vo_No_0": n_neg,
                "Vo_No_1": n_pos,
                "Ty_Le_Vo_No_Pct": round(100.0 * n_pos / n_sub, 2),
            }
        )
    split_summary = pd.DataFrame(split_rows)

    hidden_pay_table = analyze_hidden_pay_codes(df_tr, pay_col="PAY_0")
    data_dictionary = build_data_dictionary(df_raw)

    return {
        "seed": resolved_seed,
        "group_g": int(group_g),
        "df_raw": df_raw,
        "df_clean": df_clean,
        "df_tr": df_tr,
        "df_val": df_val,
        "df_te": df_te,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "X_tr": X_tr,
        "X_val": X_val,
        "X_te": X_te,
        "X_tr_raw_enc": tr_unsc.values.astype(float),
        "X_val_raw_enc": val_unsc.values.astype(float),
        "X_te_raw_enc": te_unsc.values.astype(float),
        "y_tr": y_tr,
        "y_val": y_val,
        "y_te": y_te,
        "feature_names": feature_names,
        "scaler": scaler,
        "cleaning_stats": cleaning_stats,
        "split_summary": split_summary,
        "hidden_pay_table": hidden_pay_table,
        "data_dictionary": data_dictionary,
    }


def load_and_clean_data(
    filepath: str,
    group_g: int = DEFAULT_GROUP_G,
    seed: int | None = None,
):
    """Hàm tương thích ngược trả về 6 mảng (X_tr, X_val, X_te, y_tr, y_val, y_te)."""
    bundle = prepare_data_bundle(filepath, group_g=group_g, seed=seed)
    return (
        bundle["X_tr"],
        bundle["X_val"],
        bundle["X_te"],
        bundle["y_tr"],
        bundle["y_val"],
        bundle["y_te"],
    )


def _proportion_ci95(p: float, n: int) -> float:
    return 1.96 * float(np.sqrt(max(p * (1.0 - p), 0.0) / max(n, 1)))


def generate_eda_plots(bundle: dict, fig_dir: str = "figures") -> list[str]:
    """Sinh 5 biểu đồ EDA chuẩn xuất báo cáo ở độ phân giải 300 DPI."""
    os.makedirs(fig_dir, exist_ok=True)
    df_tr = bundle["df_tr"]
    df_clean = bundle["df_clean"]
    split_df = bundle["split_summary"]
    pay_tbl = bundle["hidden_pay_table"]
    saved_paths: list[str] = []

    # --- Hình 1: Phân bố nhãn & chia phân tầng 60/20/20 ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    counts_all = df_clean[TARGET_COL].value_counts().sort_index()
    labels_all = ["Không vỡ nợ (y=0)", "Vỡ nợ (y=1)"]
    colors_all = ["#2E86AB", "#D64045"]
    bars0 = axes[0].bar(labels_all, counts_all.values, color=colors_all, width=0.52, edgecolor="black", linewidth=0.6)
    for bar, cnt in zip(bars0, counts_all.values):
        pct = 100.0 * cnt / len(df_clean)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + 450,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(counts_all.values) * 1.18)
    axes[0].set_title("(a) Mất cân bằng nhãn toàn bộ dữ liệu (N = 30.000)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Số lượng khách hàng")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    sub_splits = split_df.iloc[:3]
    x_pos = np.arange(3)
    width = 0.36
    axes[1].bar(x_pos - width / 2, sub_splits["Khong_Vo_No_0"], width, label="Không vỡ nợ (0)", color="#2E86AB", edgecolor="black", linewidth=0.5)
    axes[1].bar(x_pos + width / 2, sub_splits["Vo_No_1"], width, label="Vỡ nợ (1)", color="#D64045", edgecolor="black", linewidth=0.5)
    for idx_s, row in sub_splits.iterrows():
        axes[1].text(
            x_pos[idx_s] + width / 2,
            row["Vo_No_1"] + 300,
            f"{row['Ty_Le_Vo_No_Pct']:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#9E1C20",
            fontweight="bold",
        )
        axes[1].text(
            x_pos[idx_s] - width / 2,
            row["Khong_Vo_No_0"] + 300,
            f"{int(row['Khong_Vo_No_0']):,}",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(["Train (60%)\nn=18.000", "Validation (20%)\nn=6.000", "Test (20%)\nn=6.000"])
    axes[1].set_ylim(0, sub_splits["Khong_Vo_No_0"].max() * 1.18)
    axes[1].set_title(f"(b) Kiểm chứng chia phân tầng 60/20/20 (G={bundle['group_g']}, SEED={bundle['seed']})", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Số lượng mẫu")
    axes[1].legend(frameon=True, fontsize=8.8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p1 = os.path.join(fig_dir, "b1_target_and_split.png")
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p1)

    # --- Hình 2: Phân tích PAY_0 và kiểm chứng mã ẩn {-2, -1, 0} trên Train ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x_codes = np.arange(len(pay_tbl))
    axes[0].bar(x_codes, pay_tbl["So_Mau"], color="#A8DADC", edgecolor="#1D3557", linewidth=0.6, label="Số mẫu (Train)")
    axes[0].set_xticks(x_codes)
    axes[0].set_xticklabels([str(c) for c in pay_tbl["PAY_0"]])
    axes[0].set_xlabel("Giá trị PAY_0 (trạng thái trả nợ tháng 09/2005)")
    axes[0].set_ylabel("Số lượng khách hàng (Train)", color="#1D3557")
    axes[0].set_title("(a) Tần suất và tỉ lệ vỡ nợ theo PAY_0 (tập Train)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    ax0_r = axes[0].twinx()
    ax0_r.plot(x_codes, pay_tbl["Ti_Le_Vo_No_Pct"], color="#D64045", marker="o", linewidth=2.0, label="Tỉ lệ vỡ nợ (%)")
    ax0_r.set_ylabel("Tỉ lệ vỡ nợ (%)", color="#D64045")
    ax0_r.set_ylim(0, 100)
    for xi, yi in zip(x_codes, pay_tbl["Ti_Le_Vo_No_Pct"]):
        ax0_r.text(xi, yi + 2.5, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#9E1C20")

    focus_tbl = pay_tbl[pay_tbl["PAY_0"].isin([-2, -1, 0, 1, 2])].copy()
    xf = np.arange(len(focus_tbl))
    w_f = 0.36
    axes[1].bar(xf - w_f / 2, focus_tbl["BILL1_Trung_Vi"] / 1000.0, w_f, color="#457B9D", label="Trung vị BILL_AMT1 (nghìn NT$)")
    axes[1].bar(xf + w_f / 2, focus_tbl["PAY1_Trung_Vi"] / 1000.0, w_f, color="#2A9D8F", label="Trung vị PAY_AMT1 (nghìn NT$)")
    for xi, (_, r) in zip(xf, focus_tbl.iterrows()):
        top_y = max(r["BILL1_Trung_Vi"], r["PAY1_Trung_Vi"]) / 1000.0
        axes[1].text(
            xi,
            top_y + 1.8,
            f"BILL1≤0: {r['Ty_Le_BILL1_Le0_Pct']:.1f}%\nPAY1/BILL2: {r['Trung_Vi_PAY1_Tren_BILL2']:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    axes[1].set_xticks(xf)
    axes[1].set_xticklabels([f"PAY_0={int(c)}" for c in focus_tbl["PAY_0"]])
    axes[1].set_ylim(0, max(focus_tbl["BILL1_Trung_Vi"].max() / 1000.0 * 1.32, 65))
    axes[1].set_ylabel("Giá trị trung vị (nghìn NT$)")
    axes[1].set_title("(b) Kiểm chứng mã ẩn {-2, -1, 0} qua BILL_AMT & PAY_AMT", fontsize=10.5, fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.3)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p2 = os.path.join(fig_dir, "b1_pay0_hidden_codes.png")
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # --- Hình 3: Phân bố LIMIT_BAL và AGE theo 2 lớp (Train) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    lim0 = df_tr.loc[df_tr[TARGET_COL] == 0, "LIMIT_BAL"] / 1000.0
    lim1 = df_tr.loc[df_tr[TARGET_COL] == 1, "LIMIT_BAL"] / 1000.0
    bins_lim = np.linspace(0, 800, 28)
    axes[0].hist(lim0, bins=bins_lim, density=True, alpha=0.55, color="#2E86AB", label=f"Không vỡ nợ (TV={lim0.median():.0f}k)")
    axes[0].hist(lim1, bins=bins_lim, density=True, alpha=0.55, color="#D64045", label=f"Vỡ nợ (TV={lim1.median():.0f}k)")
    axes[0].axvline(lim0.median(), color="#1B4F72", linestyle="--", linewidth=1.4)
    axes[0].axvline(lim1.median(), color="#922B21", linestyle="--", linewidth=1.4)
    axes[0].set_xlabel("Hạn mức tín dụng LIMIT_BAL (nghìn NT$)")
    axes[0].set_ylabel("Mật độ xác suất")
    axes[0].set_title("(a) Phân bố LIMIT_BAL theo trạng thái vỡ nợ (Train)", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.6)
    axes[0].grid(alpha=0.3)

    age0 = df_tr.loc[df_tr[TARGET_COL] == 0, "AGE"]
    age1 = df_tr.loc[df_tr[TARGET_COL] == 1, "AGE"]
    bins_age = np.arange(20, 78, 3)
    axes[1].hist(age0, bins=bins_age, density=True, alpha=0.55, color="#2E86AB", label=f"Không vỡ nợ (TB={age0.mean():.1f}, TV={age0.median():.0f})")
    axes[1].hist(age1, bins=bins_age, density=True, alpha=0.55, color="#D64045", label=f"Vỡ nợ (TB={age1.mean():.1f}, TV={age1.median():.0f})")
    axes[1].set_xlabel("Tuổi khách hàng AGE (năm)")
    axes[1].set_ylabel("Mật độ xác suất")
    axes[1].set_title("(b) Phân bố AGE theo trạng thái vỡ nợ (Train)", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.6)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p3 = os.path.join(fig_dir, "b1_limit_age_distribution.png")
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # --- Hình 4: Tỉ lệ vỡ nợ theo SEX, EDUCATION, MARRIAGE (Train) ---
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    demo_specs = [
        ("SEX", {1: "Nam (1)", 2: "Nữ (2)"}, "(a) Theo Giới tính (SEX)"),
        ("EDUCATION", {1: "Sau ĐH (1)", 2: "Đại học (2)", 3: "THPT (3)", 4: "Khác (4)"}, "(b) Theo Học vấn (sau gộp)"),
        ("MARRIAGE", {1: "Kết hôn (1)", 2: "Độc thân (2)", 3: "Khác (3)"}, "(c) Theo Hôn nhân (sau gộp)"),
    ]
    base_rate = 100.0 * float(df_tr[TARGET_COL].mean())
    for ax, (col, label_map, title) in zip(axes, demo_specs):
        keys = sorted(label_map.keys())
        rates, cis, counts = [], [], []
        for k in keys:
            sub_y = df_tr.loc[df_tr[col] == k, TARGET_COL]
            p = float(sub_y.mean())
            rates.append(p * 100.0)
            cis.append(_proportion_ci95(p, len(sub_y)) * 100.0)
            counts.append(len(sub_y))
        xp = np.arange(len(keys))
        bars = ax.bar(xp, rates, yerr=cis, capsize=4, color="#457B9D", edgecolor="black", linewidth=0.6, alpha=0.88)
        for bar, rt, cnt, ci in zip(bars, rates, counts, cis):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                rt + ci + 0.8,
                f"{rt:.1f}%\n(n={cnt:,})",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
        ax.axhline(base_rate, color="#D64045", linestyle="--", linewidth=1.2, label=f"TB Train ({base_rate:.2f}%)")
        ax.set_xticks(xp)
        ax.set_xticklabels([label_map[k] for k in keys], fontsize=8.3, rotation=10)
        ax.set_ylim(0, max(rates) + max(cis) + 7.5)
        ax.set_ylabel("Tỉ lệ vỡ nợ (%)")
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.legend(fontsize=7.8, loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p4 = os.path.join(fig_dir, "b1_demographics_default_rate.png")
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p4)

    # --- Hình 5: Ma trận tương quan 20 biến số/thứ tự + nhãn (Train) ---
    num_cols = ["LIMIT_BAL", "AGE"] + PAY_STATUS_COLS + BILL_AMT_COLS + PAY_AMT_COLS + [TARGET_COL]
    corr_mat = df_tr[num_cols].corr()
    short_names = [
        "LIMIT", "AGE", "PAY0", "PAY2", "PAY3", "PAY4", "PAY5", "PAY6",
        "BILL1", "BILL2", "BILL3", "BILL4", "BILL5", "BILL6",
        "P_AMT1", "P_AMT2", "P_AMT3", "P_AMT4", "P_AMT5", "P_AMT6", "DEFAULT",
    ]
    fig, ax = plt.subplots(figsize=(10.6, 8.8))
    im = ax.imshow(corr_mat.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(short_names)))
    ax.set_yticks(np.arange(len(short_names)))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8.2)
    ax.set_yticklabels(short_names, fontsize=8.2)
    for i in range(len(short_names)):
        for j in range(len(short_names)):
            val = corr_mat.values[i, j]
            if abs(val) >= 0.25 or i == len(short_names) - 1 or j == len(short_names) - 1:
                txt_color = "white" if abs(val) > 0.55 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.4, color=txt_color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Hệ số tương quan Pearson r")
    ax.set_title("Ma trận tương quan Pearson các biến định lượng/thứ tự & nhãn (tập Train, n=18.000)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p5 = os.path.join(fig_dir, "b1_correlation_heatmap.png")
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def run_b1_eda(
    data_path: str = "default of credit card clients.xls",
    outdir: str = ".",
    group_g: int = DEFAULT_GROUP_G,
    seed: int | None = None,
) -> dict:
    """Chạy trọn bộ Khối B1: tiền xử lý chống rò rỉ, xuất bảng và 5 hình EDA."""
    tab_dir = os.path.join(outdir, "tables")
    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(tab_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    bundle = prepare_data_bundle(data_path, group_g=group_g, seed=seed)
    bundle["data_dictionary"].to_csv(os.path.join(tab_dir, "b1_data_dictionary.csv"), index=False, encoding="utf-8-sig")
    bundle["split_summary"].to_csv(os.path.join(tab_dir, "b1_split_summary.csv"), index=False, encoding="utf-8-sig")
    bundle["hidden_pay_table"].to_csv(os.path.join(tab_dir, "b1_hidden_pay_codes.csv"), index=False, encoding="utf-8-sig")
    figs = generate_eda_plots(bundle, fig_dir=fig_dir)
    bundle["eda_figures"] = figs
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Khối B1 — Tiền xử lý chống rò rỉ và EDA (Đề 2)")
    parser.add_argument("--data", default="default of credit card clients.xls")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--group", type=int, default=DEFAULT_GROUP_G, help="Mã nhóm G (mặc định 10 -> SEED=2036)")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    bundle = run_b1_eda(data_path=args.data, outdir=args.outdir, group_g=args.group, seed=args.seed)
    print(f"Chuẩn bị dữ liệu hoàn tất. G = {bundle['group_g']}, SEED = {bundle['seed']}")
    print(bundle["split_summary"].to_string(index=False))
    print("\nKiểm chứng PAY_0 trên tập Train:")
    print(
        bundle["hidden_pay_table"][
            ["PAY_0", "So_Mau", "Ti_Le_Vo_No_Pct", "BILL1_Trung_Vi", "PAY1_Trung_Vi", "Ty_Le_BILL1_Le0_Pct"]
        ].to_string(index=False)
    )
    print(f"Đã xuất {len(bundle['eda_figures'])} biểu đồ EDA vào {os.path.join(args.outdir, 'figures')}")


if __name__ == "__main__":
    main()
