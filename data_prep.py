import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_clean_data(filepath, group_g=1):
    SEED = 2026 + group_g
    
    xls = pd.ExcelFile(filepath)
    df = pd.read_excel(filepath, sheet_name=xls.sheet_names[0], header=1)
    if "ID" in df.columns:
        df = df.drop("ID", axis=1)
        
    # Làm sạch mã ngoại lai theo Đề 2 (Mục b6)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    
    # Mã hóa One-Hot cho biến định danh (SEX, EDUCATION, MARRIAGE)
    df = pd.get_dummies(df, columns=["SEX", "EDUCATION", "MARRIAGE"], drop_first=True, dtype=float)
    
    # Tách X và y
    target = "default payment next month"
    X = df.drop(target, axis=1).values
    y = df[target].values
    
    # Chia dữ liệu: 60% Train, 20% Val, 20% Test (Phân tầng, cố định SEED)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_te, y_te, test_size=0.5, stratify=y_te, random_state=SEED)
    
    # Chuẩn hóa z-score (Fit trên Train, Transform trên Val/Test để tránh rò rỉ dữ liệu)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    return X_tr, X_val, X_test, y_tr, y_val, y_test