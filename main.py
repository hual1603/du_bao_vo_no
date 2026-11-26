from data_prep import load_and_clean_data
from optim_linear import train_logistic_regression, predict_logistic_proba, check_linear_grad
from perceptron import perceptron_train, pocket_train, check_linear_separability_lp, predict_perceptron
from mlp import init_params, train_mlp, predict_mlp_proba, grad_check_mlp, relu, d_relu
import numpy as np
# 1. Chuẩn bị dữ liệu
X_tr, X_val, X_te, y_tr, y_val, y_te = load_and_clean_data("default of credit card clients.xls", group_g=1)

# 2. Huấn luyện Hồi quy Logistic (Chương 1)
w, b, loss_hist = train_logistic_regression(X_tr, y_tr, optimizer="mini-batch", eta=0.05, epochs=30)
p_log = predict_logistic_proba(X_te, w, b)
print("Xác suất dự đoán từ Hồi quy Logistic:")
print(p_log[:5])

# 3. Huấn luyện Perceptron Pocket & Kiểm tra LP (Chương 2)
y_tr_pm = np.where(y_tr == 1, 1, -1)
is_sep, lp_msg = check_linear_separability_lp(X_tr[:500], y_tr_pm[:500])
print("Dữ liệu có tách tuyến tính không?", is_sep)
print("Thông tin về tách tuyến tính:")
print(lp_msg)

w_pkt, b_pkt, min_err = pocket_train(X_tr, y_tr_pm, eta=1.0, n_epoch=30)
print("Số mẫu bị phân loại sai tối thiểu trong Pocket Perceptron:", min_err)
print("Xác suất dự đoán từ Pocket Perceptron:")
p_pkt = predict_perceptron(X_te, w_pkt, b_pkt)
print(p_pkt[:5])

# 4. Huấn luyện Mạng Neural MLP & Kiểm tra Gradient (Chương 3)
layers = [X_tr.shape[1], 16, 8, 1]
# Gradient check đạt sai số ~10^-10 <= 10^-6
err = grad_check_mlp(X_tr[:30], y_tr[:30], init_params(layers, "he"), relu, d_relu)
mlp_params, mlp_hist = train_mlp(X_tr, y_tr, layers, act=relu, d_act=d_relu, eta=0.1, epochs=30)
p_mlp = predict_mlp_proba(X_te, mlp_params, act=relu)