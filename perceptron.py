import numpy as np
from scipy.optimize import linprog

def perceptron_train(X, y_pm, eta=1.0, max_epoch=100, shuffle=False, seed=0):
  
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0
    n_upd = 0

    for epoch in range(1, max_epoch + 1):
        idx = rng.permutation(n_samples) if shuffle else range(n_samples)
        n_err = 0
        for i in idx:
            if y_pm[i] * (np.dot(X[i], w) + b) <= 0:
                w += eta * y_pm[i] * X[i]
                b += eta * y_pm[i]
                n_err += 1

        n_upd += n_err
        if n_err == 0:
            return w, b, n_upd, epoch  

    return w, b, n_upd, max_epoch

def pocket_train(X, y_pm, eta=1.0, n_epoch=50, seed=0):
   
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0
    best_w, best_b = w.copy(), b
    best_err = np.sum(y_pm * (X @ w + b) <= 0)

    for _ in range(n_epoch):
        for i in rng.permutation(n_samples):
            if y_pm[i] * (np.dot(X[i], w) + b) <= 0:
                w = w + eta * y_pm[i] * X[i]
                b = b + eta * y_pm[i]
                err = np.sum(y_pm * (X @ w + b) <= 0)
                if err < best_err:
                    best_w, best_b, best_err = w.copy(), b, err

    return best_w, best_b, best_err

def check_linear_separability_lp(X, y_pm):

    N, d = X.shape
    # Ma trận bất đẳng thức A_ub @ [w, b] <= -1
    X_aug = np.hstack([X, np.ones((N, 1))])
    A_ub = - (y_pm[:, None] * X_aug)
    b_ub = - np.ones(N)
    c = np.zeros(d + 1)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    is_separable = bool(res.success)
    return is_separable, res.message

def predict_perceptron(X, w, b):
    scores = X @ w + b
    return np.where(scores >= 0, 1, -1)