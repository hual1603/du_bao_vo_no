"""Test cho R4 - explain_fair.py (reason codes, gradient×input, fairness).

Chạy từ thư mục gốc dự án::

    pytest -q tests/test_explain_fair.py

Mỗi test ghi rõ mục đích, giá trị kỳ vọng và dung sai trong docstring.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import explain_fair as ef  # noqa: E402


# ---------------------------------------------------------------------------
# (a) Reason codes
# ---------------------------------------------------------------------------


def test_top_five_customers_match_argsort() -> None:
    """Mục đích: kiểm tra chọn top-5 PD đúng thứ tự giảm dần.

    Kỳ vọng: trùng ``np.argsort(-PD)`` lấy 5 phần tử đầu (kể cả khi có ties).
    Dung sai: atol=0.
    """
    rng = np.random.default_rng(2026)
    pd_values = np.round(rng.uniform(size=50), 2)  # tạo nhiều giá trị trùng
    summary = pd.DataFrame(
        {
            "customer_id": np.arange(50),
            "pd": pd_values,
            "total_score": rng.uniform(400, 700, 50),
        }
    )

    top = ef.select_top_pd_customers(summary, k=5)
    expected = summary.iloc[np.argsort(-pd_values, kind="stable")[:5]].reset_index(
        drop=True
    )
    assert top["customer_id"].tolist() == expected["customer_id"].tolist()
    assert np.all(np.diff(top["pd"].to_numpy()) <= 0.0)


def test_each_customer_has_three_unique_sorted_reasons() -> None:
    """Mục đích: mỗi khách đúng 3 reason code, không trùng, giảm dần mức mất điểm.

    Kỳ vọng: len=3; số biến unique=3; ``points_lost`` không tăng.
    Dung sai: atol=1e-12.
    """
    detail = pd.DataFrame(
        {
            "customer_id": [7] * 6,
            "variable": [
                "_BASE_",
                "LIMIT_BAL",
                "PAY_0",
                "TOTAL_DELAY_MONTHS",
                "MAX_DELAY_MONTHS",
                "PAY_AMT1",
            ],
            "bin": ["-", "a1", "b1", "c1", "d1", "e1"],
            "points": [500.0, 5.0, 12.0, -3.0, 18.0, 0.0],
        }
    )
    max_points = {
        "LIMIT_BAL": 20.0,
        "PAY_0": 20.0,
        "TOTAL_DELAY_MONTHS": 20.0,
        "MAX_DELAY_MONTHS": 20.0,
        "PAY_AMT1": 20.0,
    }

    codes = ef.reason_codes_for_customer(detail, max_points, k=3)
    assert len(codes) == 3
    assert codes["variable"].is_unique
    assert codes["variable"].tolist() == [
        "TOTAL_DELAY_MONTHS",
        "PAY_AMT1",
        "LIMIT_BAL",
    ]
    assert np.all(np.diff(codes["points_lost"].to_numpy()) <= 1e-12)
    assert np.all(codes["variable"] != "_BASE_")
    assert set(codes["variable_vi"]).issubset(set(ef.VARIABLE_LABELS.values()))


# ---------------------------------------------------------------------------
# (b) Gradient × input
# ---------------------------------------------------------------------------


def test_gradient_input_linear_network_matches_manual() -> None:
    """Mục đích: mạng tuyến tính 1 lớp, đóng góp = w_i·x_i.

    Kỳ vọng: contribution khớp X*w; tổng contribution + bias = logit.
    Dung sai: atol=1e-8.
    """
    rng = np.random.default_rng(2027)
    X = rng.normal(size=(6, 4))
    w = rng.normal(size=4)
    b = 0.7
    params = [[w.reshape(1, -1), np.array([b])]]

    contributions = ef.mlp_logit_input_gradient(X, params)
    manual = X * w.reshape(1, -1)
    logit = X @ w + b

    assert np.allclose(contributions, manual, atol=1e-8)
    assert np.allclose(contributions.sum(axis=1) + b, logit, atol=1e-8)

    # Mạng 2 tầng (có tầng ẩn tanh để trơn): khớp sai phân hữu hạn.
    W1 = rng.normal(scale=0.5, size=(5, 4))
    b1 = rng.normal(scale=0.2, size=5)
    W2 = rng.normal(scale=0.5, size=(1, 5))
    b2 = np.array([0.1])
    params2 = [[W1, b1], [W2, b2]]
    act = np.tanh
    d_act = lambda z: 1.0 - np.tanh(z) ** 2  # noqa: E731
    contrib2 = ef.mlp_logit_input_gradient(X, params2, act=act, d_act=d_act)
    eps = 1e-6
    num_grad = np.zeros_like(X)
    for j in range(X.shape[1]):
        Xp = X.copy()
        Xm = X.copy()
        Xp[:, j] += eps
        Xm[:, j] -= eps
        lp = (act(Xp @ W1.T + b1) @ W2.T + b2).ravel()
        lm = (act(Xm @ W1.T + b1) @ W2.T + b2).ravel()
        num_grad[:, j] = (lp - lm) / (2.0 * eps)
    assert np.allclose(contrib2, X * num_grad, atol=1e-6)


def test_permutation_importance_signal_and_noise() -> None:
    """Mục đích: permutation importance phân biệt biến quyết định và nhiễu.

    Kỳ vọng: biến quyết định > 0.1; hai biến nhiễu < 0.01.
    Dung sai: các ngưỡng như trên; importance tính từ AUC (atol=1e-12).
    """
    rng = np.random.default_rng(2028)
    n = 2_000
    signal = rng.normal(size=n)
    y = (signal > 0.0).astype(int)
    X = np.column_stack([signal, rng.normal(size=n), rng.normal(size=n)])
    predict_fn = lambda Xm: Xm[:, 0]  # noqa: E731

    imp = ef.permutation_importance_auc(
        predict_fn,
        X,
        y,
        feature_names=["signal", "noise1", "noise2"],
        n_repeats=10,
        seed=2026,
    ).set_index("feature")

    assert imp.loc["signal", "importance"] > 0.1
    assert imp.loc["noise1", "importance"] < 0.01
    assert imp.loc["noise2", "importance"] < 0.01


# ---------------------------------------------------------------------------
# (c) Fairness
# ---------------------------------------------------------------------------


def test_identical_groups_have_zero_parity_difference() -> None:
    """Mục đích: hai nhóm có phân phối giống hệt → chênh lệch parity = 0.

    Kỳ vọng: demographic parity diff, equal opportunity diff, FPR diff = 0.
    Dung sai: atol=1e-12.
    """
    pattern_y = np.array([1, 0, 1, 0] * 50)
    pattern_pd = np.array([0.8, 0.2, 0.6, 0.4] * 50)
    y = np.concatenate([pattern_y, pattern_y])
    pd_values = np.concatenate([pattern_pd, pattern_pd])
    mask_a = np.zeros(400, dtype=bool)
    mask_a[:200] = True
    mask_b = ~mask_a

    a = ef.group_fairness_metrics(y, pd_values, 0.5, mask_a)
    b = ef.group_fairness_metrics(y, pd_values, 0.5, mask_b)
    diffs = ef.parity_differences(a, b)

    assert diffs["demographic_parity_diff"] == pytest.approx(0.0, abs=1e-12)
    assert diffs["equal_opportunity_diff"] == pytest.approx(0.0, abs=1e-12)
    assert diffs["fpr_diff"] == pytest.approx(0.0, abs=1e-12)


def test_group_metrics_hand_computed() -> None:
    """Mục đích: đối chiếu flag rate/miss rate/FPR với tính tay.

    Nhóm 1: y=[1,0,1,0], pd=[.9,.2,.4,.8], tau=.5 → flag=.5, miss=.5, FPR=.5.
    Nhóm 2: y=[1,0,0,0], pd=[.1,.9,.2,.3], tau=.5 → flag=.25, miss=1, FPR=1/3.
    Dung sai: atol=1e-12.
    """
    y1 = np.array([1, 0, 1, 0])
    p1 = np.array([0.9, 0.2, 0.4, 0.8])
    m1 = ef.group_fairness_metrics(y1, p1, 0.5, np.ones(4, dtype=bool))
    assert m1["flag_rate"] == pytest.approx(0.5, abs=1e-12)
    assert m1["miss_rate"] == pytest.approx(0.5, abs=1e-12)
    assert m1["fpr"] == pytest.approx(0.5, abs=1e-12)

    y2 = np.array([1, 0, 0, 0])
    p2 = np.array([0.1, 0.9, 0.2, 0.3])
    m2 = ef.group_fairness_metrics(y2, p2, 0.5, np.ones(4, dtype=bool))
    assert m2["flag_rate"] == pytest.approx(0.25, abs=1e-12)
    assert m2["miss_rate"] == pytest.approx(1.0, abs=1e-12)
    assert m2["fpr"] == pytest.approx(1.0 / 3.0, abs=1e-12)


def test_drop_sensitive_columns_removes_all_one_hot() -> None:
    """Mục đích: bỏ SEX/MARRIAGE/AGE kể cả cột one-hot.

    Kỳ vọng: không còn cột AGE, SEX_*, MARRIAGE_*; số cột giảm đúng 4.
    Dung sai: atol=0.
    """
    columns = [
        "LIMIT_BAL",
        "SEX_2",
        "EDUCATION_2",
        "EDUCATION_3",
        "MARRIAGE_2",
        "MARRIAGE_3",
        "AGE",
        "PAY_0",
    ]
    kept = ef.drop_sensitive_columns(columns)
    assert kept == ["LIMIT_BAL", "EDUCATION_2", "EDUCATION_3", "PAY_0"]
    assert len(columns) - len(kept) == 4
    assert not any(
        c.upper() in {"SEX", "MARRIAGE", "AGE"}
        or c.upper().startswith(("SEX_", "MARRIAGE_", "AGE_"))
        for c in kept
    )
    # Cột thô chưa one-hot cũng phải bị loại.
    kept_raw = ef.drop_sensitive_columns(["LIMIT_BAL", "SEX", "MARRIAGE", "AGE", "PAY_0"])
    assert kept_raw == ["LIMIT_BAL", "PAY_0"]


def test_proxy_correlations_uses_eta_for_marriage_invariant_to_relabeling() -> None:
    """Mục đích: proxy với MARRIAGE dùng correlation ratio eta, bất biến đổi mã số."""
    X_after = pd.DataFrame({"x": [1.0, 1.0, 10.0, 10.0, 2.0, 2.0]})
    sens_a = pd.DataFrame(
        {
            "SEX": [1, 2, 1, 2, 1, 2],
            "MARRIAGE": [1, 1, 2, 2, 3, 3],
            "AGE": [25, 30, 35, 40, 45, 50],
        }
    )
    sens_b = sens_a.copy()
    sens_b["MARRIAGE"] = sens_b["MARRIAGE"].replace({1: 3, 2: 1, 3: 2})
    pa = ef.proxy_correlations(X_after, sens_a)
    pb = ef.proxy_correlations(X_after, sens_b)
    ma = pa[pa["sensitive"] == "MARRIAGE"].iloc[0]
    mb = pb[pb["sensitive"] == "MARRIAGE"].iloc[0]
    assert ma["metric"] == "eta"
    assert ma["abs_correlation"] == pytest.approx(1.0, abs=1e-12)
    assert ma["abs_correlation"] == pytest.approx(mb["abs_correlation"], abs=1e-12)


def test_group_without_positive_returns_nan_and_warns() -> None:
    """Mục đích: nhóm không có mẫu dương → miss rate NaN, có cảnh báo.

    Kỳ vọng: ``np.isnan(miss_rate)`` và phát ``RuntimeWarning``; không chia 0.
    Dung sai: atol=0.
    """
    y = np.array([0, 0, 0, 0])
    pd_values = np.array([0.1, 0.2, 0.3, 0.4])
    with pytest.warns(RuntimeWarning, match="mẫu số bằng 0"):
        m = ef.group_fairness_metrics(y, pd_values, 0.5, np.ones(4, dtype=bool))
    assert np.isnan(m["miss_rate"])
    assert m["n_bad"] == 0
    assert m["flag_rate"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# (d) Smoke test trên 2.000 mẫu thật
# ---------------------------------------------------------------------------


def test_smoke_real_2000_reasons_and_fairness() -> None:
    """Mục đích: smoke 2.000 mẫu thật cho reason codes + fairness.

    Kỳ vọng: thẻ điểm giữ >=8 biến; 5 khách top có đúng 3 reason; gradient×input
    hữu hạn; Logistic trước/sau chạy được, chỉ số trong [0,1]/NaN hợp lệ;
    thời gian <30 giây. Dung sai: atol=1e-12 cho hữu hạn.
    """
    data_path = ROOT / "default of credit card clients.xls"
    if not data_path.exists():
        pytest.skip("Không có file dữ liệu thật để chạy smoke test")

    t0 = time.perf_counter()
    from cost_policy import select_threshold_on_val
    from mlp import d_relu, predict_mlp_proba, relu, train_mlp
    from optim_linear import predict_proba_linear, train_logistic_regression
    import scorecard as sc

    rng = np.random.default_rng(2026)

    # --- Thẻ điểm + reason codes trên 2.000 mẫu ---
    df = sc.load_raw_dataframe(data_path)
    X_tr, X_val, X_te, y_tr, y_val, y_te = sc.split_train_val_test(
        df, group_g=1, seed=2027
    )
    idx_tr = rng.choice(len(X_tr), size=2_000, replace=False)
    idx_te = rng.choice(len(X_te), size=2_000, replace=False)
    X_tr_s = X_tr.iloc[idx_tr].reset_index(drop=True)
    X_te_s = X_te.iloc[idx_te].reset_index(drop=True)
    y_tr_s = y_tr[idx_tr]

    spec, _ = sc.build_woe_table(
        X_tr_s, y_tr_s, features=sc.DEFAULT_FEATURES, verbose=False
    )
    Xw_tr = sc.transform_woe(X_tr_s, spec)
    model, kept, _ = sc.fit_scorecard_model(
        Xw_tr, y_tr_s, spec.features, epochs=1000, seed=2027
    )
    spec.features = kept
    score_table, _ = sc.build_score_table(spec, model)
    scored = sc.score_customers(X_te_s, spec, model)
    top = ef.select_top_pd_customers(scored.summary, k=5)
    max_points = ef.compute_max_points(score_table)
    for _, cust in top.iterrows():
        cid = int(cust["customer_id"])
        codes = ef.reason_codes_for_customer(
            scored.detail[scored.detail["customer_id"] == cid], max_points
        )
        assert len(codes) == 3
        assert codes["variable"].is_unique
        assert np.all(np.diff(codes["points_lost"].to_numpy()) <= 1e-12)

    # MLP gradient×input trên chính bộ biến thẻ điểm (Train nhỏ).
    Xr = X_tr_s[kept].to_numpy(dtype=float)
    mean, std = Xr.mean(axis=0), Xr.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    Xz = (Xr - mean) / std
    params, _ = train_mlp(
        Xz,
        (y_tr_s == 1).astype(int),
        [Xz.shape[1], 8, 1],
        act=relu,
        d_act=d_relu,
        eta=0.1,
        epochs=20,
        batch_size=64,
        seed=2027,
    )
    Xte_z = (X_te_s[kept].to_numpy(dtype=float) - mean) / std
    contrib = ef.mlp_logit_input_gradient(Xte_z, params)
    assert contrib.shape == (2_000, len(kept))
    assert np.all(np.isfinite(contrib))

    # --- Fairness trên 2.000 mẫu ---
    named = ef.load_named_fairness_data(data_path, group_g=1, seed=2027)
    idx_tr2 = rng.choice(len(named.X_train), size=2_000, replace=False)
    idx_val2 = rng.choice(len(named.X_val), size=2_000, replace=False)
    idx_te2 = rng.choice(len(named.X_test), size=2_000, replace=False)

    for variant, cols in [
        ("before", list(named.X_train.columns)),
        ("after", ef.drop_sensitive_columns(named.X_train.columns)),
    ]:
        Ztr, (Zval, Zte) = ef.standardize_train(
            named.X_train[cols].iloc[idx_tr2],
            [named.X_val[cols].iloc[idx_val2], named.X_test[cols].iloc[idx_te2]],
        )
        res = train_logistic_regression(
            Ztr,
            named.y_train[idx_tr2],
            method="momentum",
            lr=0.1,
            alpha=1e-4,
            epochs=300,
            seed=2027,
        )
        pd_val = predict_proba_linear(Zval, res["w"], res["b"])
        pd_test = predict_proba_linear(Zte, res["w"], res["b"])
        tau = select_threshold_on_val(
            named.y_val[idx_val2], pd_val, c_fp=1.0, c_fn=5.0
        ).tau
        sex_te = named.sensitive_test["SEX"].to_numpy()[idx_te2]
        y_te2 = named.y_test[idx_te2]
        m1 = ef.group_fairness_metrics(y_te2, pd_test, tau, sex_te == 1)
        m2 = ef.group_fairness_metrics(y_te2, pd_test, tau, sex_te == 2)
        diffs = ef.parity_differences(m1, m2)
        for metric in ["flag_rate", "miss_rate", "fpr"]:
            for m in (m1, m2):
                assert np.isnan(m[metric]) or 0.0 <= m[metric] <= 1.0
        assert np.isfinite(diffs["demographic_parity_diff"])
        assert np.isfinite(diffs["equal_opportunity_diff"])

    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0
