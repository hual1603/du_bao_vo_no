import numpy as np
import pandas as pd
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression

def calc_fisher_score(x, y):
    """Tính tiêu chí Fisher F cho một đặc trưng hai lớp (Chương 4)"""
    x1, x0 = x[y == 1], x[y == 0]
    var_sum = x1.var() + x0.var()
    if var_sum == 0:
        return 0.0
    return float((x1.mean() - x0.mean()) ** 2 / var_sum)

def engineer_features(df_raw):
    """B6.2: Xây dựng ít nhất 5 đặc trưng nghiệp vụ mới từ bộ dữ liệu Đề 2"""
    df = df_raw.copy()
    
    # 1. Tỉ lệ sử dụng hạn mức tháng gần nhất
    df["UTIL_1"] = df["BILL_AMT1"] / (df["LIMIT_BAL"] + 1e-5)
    
    # 2. Trung bình tỉ lệ sử dụng hạn mức 6 tháng
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    df["UTIL_AVG_6M"] = df[bill_cols].mean(axis=1) / (df["LIMIT_BAL"] + 1e-5)
    
    # 3. Tỉ lệ thanh toán thực tế so với sao kê tháng trước
    # Giả định: PAY_AMT1 thanh toán cho BILL_AMT2, ...
    for k in range(1, 6):
        df[f"PAY_RATIO_{k}"] = df[f"PAY_AMT{k}"] / (np.maximum(df[f"BILL_AMT{k+1}"], 0) + 1.0)
    df["PAY_RATIO_1"] = df["PAY_RATIO_1"].clip(0, 5) # Cắt ngoại lai
    
    # 4. Lịch sử chậm trả: tổng số tháng chậm, mức chậm tối đa, số tháng chậm gần nhất
    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    df["TOTAL_DELAY_MONTHS"] = (df[pay_cols] > 0).sum(axis=1)
    df["MAX_DELAY_MONTHS"] = df[pay_cols].max(axis=1)
    
    # 5. Xu hướng dư nợ (hệ số góc hồi quy tuyến tính từ tháng 6 đến tháng 1)
    # x = [6, 5, 4, 3, 2, 1]
    t = np.array([6, 5, 4, 3, 2, 1], dtype=float)
    t_center = t - t.mean()
    denom = np.sum(t_center ** 2)
    
    def calc_trend(row):
        bills = row[bill_cols].values.astype(float)
        return float(np.sum(t_center * (bills - bills.mean())) / (denom + 1e-5))
        
    df["DEBT_TREND_6M"] = df.apply(calc_trend, axis=1)
    return df

def run_pca_numpy(X_mat, n_components=2):
    """B6.3: Tự cài đặt PCA qua trị riêng ma trận hiệp phương sai bằng NumPy"""
    mu = X_mat.mean(axis=0)
    X_centered = X_mat - mu
    n = X_mat.shape[0]
    
    # Ma trận hiệp phương sai chia n - 1
    cov_matrix = (X_centered.T @ X_centered) / (n - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # Sắp xếp trị riêng giảm dần
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Chọn hướng sao cho phần tử có trị tuyệt đối lớn nhất là dương
    for col in range(eigenvectors.shape[1]):
        max_idx = np.argmax(np.abs(eigenvectors[:, col]))
        if eigenvectors[max_idx, col] < 0:
            eigenvectors[:, col] *= -1
            
    explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
    loadings = eigenvectors[:, :n_components]
    X_projected = X_centered @ loadings
    return X_projected, eigenvalues, explained_variance_ratio, loadings

def run_lda_two_class_numpy(X_mat, y_labels):
    """B6.4: Tự cài đặt Fisher LDA hai lớp (Sw, Sb) bằng NumPy"""
    y_bin = np.where(y_labels == 1, 1, 0)
    X0 = X_mat[y_bin == 0]
    X1 = X_mat[y_bin == 1]
    
    m0 = X0.mean(axis=0)
    m1 = X1.mean(axis=0)
    
    # Ma trận tán xạ trong lớp Sw
    Sw = (X0 - m0).T @ (X0 - m0) + (X1 - m1).T @ (X1 - m1)
    
    # Giải hệ Sw * w = m1 - m0
    # Nếu suy biến thì cộng 1e-3 * I
    try:
        w_lda = np.linalg.solve(Sw, (m1 - m0))
    except np.linalg.LinAlgError:
        Sw_reg = Sw + 1e-3 * np.eye(Sw.shape[0])
        w_lda = np.linalg.solve(Sw_reg, (m1 - m0))
        
    # Chuẩn hóa ||w|| = 1
    w_lda = w_lda / (np.linalg.norm(w_lda) + 1e-12)
    return w_lda, m0, m1, Sw

def select_features_three_families(X_train, y_train, feature_names, top_k=10):
    """B6.4: Chọn đặc trưng theo 3 họ: Lọc (Fisher), Bọc (SFS), Nhúng (L1)"""
    # 1. Lọc: Top K Fisher
    fisher_ranks = {fn: calc_fisher_score(X_train[:, i], y_train) for i, fn in enumerate(feature_names)}
    filter_feats = sorted(fisher_ranks.items(), key=lambda x: x[1], reverse=True)[:top_k]
    
    # 2. Nhúng: L1 Logistic Regression (Lasso)
    l1_model = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, random_state=2026)
    l1_model.fit(X_train, y_train)
    l1_importance = np.abs(l1_model.coef_[0])
    embedded_feats = [feature_names[i] for i in np.argsort(l1_importance)[::-1][:top_k]]
    
    # 3. Bọc: Sequential Feature Selector (trên mẫu con để chạy nhanh)
    sub_idx = np.random.choice(len(y_train), min(2000, len(y_train)), replace=False)
    sfs = SequentialFeatureSelector(
        LogisticRegression(max_iter=200), n_features_to_select=min(top_k, 5), direction="forward", cv=2
    )
    sfs.fit(X_train[sub_idx], y_train[sub_idx])
    wrapper_feats = [feature_names[i] for i, sel in enumerate(sfs.get_support()) if sel]
    
    return filter_feats, embedded_feats, wrapper_feats