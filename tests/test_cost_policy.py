"""Test cho R3 - Cost-sensitive policy (cost_policy.py).

Chạy từ thư mục gốc dự án::

    pytest -q tests/test_cost_policy.py

Mỗi test ghi rõ mục đích, giá trị kỳ vọng và dung sai trong docstring.
"""

from __future__ import annotations

import inspect
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cost_policy as cp  # noqa: E402


# ---------------------------------------------------------------------------
# (a) Đúng toán học
# ---------------------------------------------------------------------------


def test_theoretical_threshold_exact_one_sixth() -> None:
    """Mục đích: kiểm tra tau* = C_FP/(C_FP+C_FN) chính xác.

    Kỳ vọng: 1/6 với C_FP=1, C_FN=5; so sánh cả Fraction và atol=1e-12.
    """
    tau = cp.theoretical_threshold(c_fp=1.0, c_fn=5.0)
    assert tau == pytest.approx(float(Fraction(1, 6)), abs=1e-12)
    # Đổi trọng số: C_FP=2, C_FN=3 -> 2/5.
    assert cp.theoretical_threshold(c_fp=2.0, c_fn=3.0) == pytest.approx(
        float(Fraction(2, 5)), abs=1e-12
    )
    # build_comments không hardcode 1/6 và không cắt cụt khi có 3 mô hình.
    res = [
        {"model": f"M{i}", "tau_emp": 0.4, "cost_emp": 100.0, "cost_star": 105.0}
        for i in range(3)
    ]
    comments = cp.build_comments(res, tau_star=0.4)
    assert len(comments) == 4
    assert all("1/6" not in c for c in comments)


def test_cost_matches_bruteforce_on_20_samples() -> None:
    """Mục đích: đối chiếu chi phí/FN/FP với vòng lặp thuần trên 20 mẫu.

    Kỳ vọng: cost = 5*FN + 1*FP, FN/FP khớp tuyệt đối (atol=0).
    """
    pd_values = np.array(
        [
            0.05, 0.07, 0.11, 0.14, 0.17, 0.19, 0.22, 0.26, 0.31, 0.35,
            0.40, 0.44, 0.49, 0.53, 0.58, 0.63, 0.69, 0.74, 0.82, 0.95,
        ]
    )
    y_values = np.array(
        [0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1]
    )
    tau = 0.44

    def brute(y: np.ndarray, p: np.ndarray, t: float) -> tuple[int, int, int]:
        fn = sum(1 for yi, pi in zip(y, p) if yi == 1 and pi < t)
        fp = sum(1 for yi, pi in zip(y, p) if yi == 0 and pi >= t)
        return 5 * fn + fp, fn, fp

    expected_cost, expected_fn, expected_fp = brute(y_values, pd_values, tau)
    m = cp.evaluate_policy(y_values, pd_values, tau, c_fp=1.0, c_fn=5.0)

    assert m.cost == expected_cost
    assert m.fn == expected_fn
    assert m.fp == expected_fp
    assert m.cost == 5 * m.fn + 1 * m.fp
    assert m.tp + m.tn + m.fp + m.fn == 20
    assert m.cost_per_customer == pytest.approx(m.cost / 20.0, abs=1e-12)


def test_calibrated_synthetic_empirical_near_theoretical() -> None:
    """Mục đích: dữ liệu hiệu chỉnh hoàn hảo cho tau_emp gần tau*.

    Sinh N=100.000, PD~U(0.01,0.99), Y~Bernoulli(PD). Kỳ vọng:
    |tau_emp - 1/6| <= 0.05. Dung sai: atol=1e-12 cho phép so sánh.
    """
    rng = np.random.default_rng(2026)
    n_samples = 100_000
    pd_values = rng.uniform(0.01, 0.99, n_samples)
    y_values = rng.binomial(1, pd_values)

    selection = cp.select_threshold_on_val(y_values, pd_values)
    tau_star = cp.theoretical_threshold()
    assert abs(selection.tau - tau_star) <= 0.05
    assert selection.min_cost >= 0.0


def test_empirical_threshold_minimizes_cost_on_val() -> None:
    """Mục đích: tau_emp phải đạt chi phí nhỏ nhất trên toàn lưới Val.

    Kỳ vọng: cost(tau_emp) == min_grid cost và <= mọi tau khác.
    Dung sai: atol=1e-12.
    """
    rng = np.random.default_rng(2027)
    n_samples = 3_000
    pd_values = rng.beta(2.0, 5.0, n_samples)
    y_values = rng.binomial(1, pd_values)

    selection = cp.select_threshold_on_val(y_values, pd_values)
    costs = np.array(
        [
            cp.evaluate_policy(y_values, pd_values, tau).cost
            for tau in selection.grid
        ]
    )

    assert selection.min_cost == pytest.approx(float(np.min(costs)), abs=1e-12)
    assert selection.tau in set(np.round(selection.grid, 10))
    assert selection.costs.shape == selection.grid.shape
    assert np.all(selection.costs >= -1e-12)


def test_strategy_curve_metric_invariants() -> None:
    """Mục đích: kiểm tra bất biến của đường cong chiến lược.

    Kỳ vọng: intervention_rate ∈ [0,1] giảm dần; miss_rate ∈ [0,1] tăng dần;
    tau tăng đơn điệu. Dung sai: atol=1e-12.
    """
    rng = np.random.default_rng(2028)
    pd_values = rng.uniform(size=2_000)
    y_values = rng.binomial(1, pd_values)

    curve = cp.strategy_curve(y_values, pd_values)
    assert np.all(curve["intervention_rate"] >= 0.0)
    assert np.all(curve["intervention_rate"] <= 1.0)
    assert np.all(curve["miss_rate"] >= 0.0)
    assert np.all(curve["miss_rate"] <= 1.0)
    assert np.all(np.diff(curve["tau"]) >= 0.0)
    assert np.all(np.diff(curve["intervention_rate"]) <= 1e-12)
    assert np.all(np.diff(curve["miss_rate"]) >= -1e-12)


# ---------------------------------------------------------------------------
# (b) Biên ngưỡng
# ---------------------------------------------------------------------------


def test_threshold_zero_and_one_extremes() -> None:
    """Mục đích: kiểm tra biên tau=0 và tau=1.

    Kỳ vọng: tau=0 -> can thiệp 100%, bỏ sót 0%; tau=1 -> can thiệp 0%,
    bỏ sót 100% (PD nằm trong (0,1)). Dung sai: atol=1e-12.
    """
    rng = np.random.default_rng(2029)
    pd_values = rng.uniform(0.001, 0.999, 1_000)
    y_values = rng.binomial(1, pd_values)

    m0 = cp.evaluate_policy(y_values, pd_values, 0.0)
    assert m0.intervention_rate == pytest.approx(1.0, abs=1e-12)
    assert m0.miss_rate == pytest.approx(0.0, abs=1e-12)

    m1 = cp.evaluate_policy(y_values, pd_values, 1.0)
    assert m1.intervention_rate == pytest.approx(0.0, abs=1e-12)
    assert m1.miss_rate == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# (c) Chống rò rỉ Test
# ---------------------------------------------------------------------------


def test_selection_signature_has_no_test_argument() -> None:
    """Mục đích: bảo đảm hàm chọn ngưỡng không nhận dữ liệu Test.

    Kỳ vọng: không tham số nào tên chứa 'test'; tau_emp chỉ phụ thuộc Val
    (gọi lại với Test khác nhau không thể đổi kết quả vì Test không được truyền).
    Dung sai: atol=0.
    """
    params = inspect.signature(cp.select_threshold_on_val).parameters
    assert not any("test" in name.lower() for name in params)

    rng = np.random.default_rng(2030)
    pd_val = rng.uniform(0.01, 0.99, 2_000)
    y_val = rng.binomial(1, pd_val)
    selection_a = cp.select_threshold_on_val(y_val, pd_val)

    # Test thay đổi hoàn toàn, nhưng không thể ảnh hưởng vì không được truyền.
    pd_test = rng.uniform(0.01, 0.99, 2_000)
    y_test = rng.binomial(1, pd_test)
    assert pd_test.shape == y_test.shape
    selection_b = cp.select_threshold_on_val(y_val, pd_val)
    assert selection_a.tau == selection_b.tau
    assert np.array_equal(selection_a.costs, selection_b.costs)


def test_validation_selection_fails_without_positive_samples() -> None:
    """Mục đích: kiểm tra biên Val không có mẫu dương.

    Kỳ vọng: ValueError rõ ràng. Dung sai: atol=0 (chỉ kiểm tra ngoại lệ).
    """
    rng = np.random.default_rng(2031)
    pd_val = rng.uniform(size=500)
    y_val = np.zeros(500, dtype=int)
    with pytest.raises(ValueError, match="mẫu dương"):
        cp.select_threshold_on_val(y_val, pd_val)

    with pytest.raises(ValueError, match="PD phải"):
        cp.evaluate_policy([0, 1], [-0.1, 0.5], 0.2)
    with pytest.raises(ValueError, match="Y chỉ"):
        cp.evaluate_policy([0, 2], [0.1, 0.5], 0.2)
    with pytest.raises(ValueError, match="tau phải"):
        cp.evaluate_policy([0, 1], [0.1, 0.5], 1.5)


# ---------------------------------------------------------------------------
# (d) Baseline và smoke test thật
# ---------------------------------------------------------------------------


def test_baseline_none_and_all_match_definition() -> None:
    """Mục đích: kiểm tra baseline không can thiệp / can thiệp tất cả.

    Kỳ vọng: none -> FN=n_bad, FP=0, chi phí=5*n_bad; all -> FN=0, FP=n_good,
    chi phí=n_good; cả hai có intervention/miss đúng biên. Dung sai: atol=1e-12.
    """
    rng = np.random.default_rng(2032)
    pd_values = rng.uniform(size=500)
    y_values = rng.binomial(1, pd_values)

    none = cp.baseline_metrics(y_values, policy="none")
    all_m = cp.baseline_metrics(y_values, policy="all")

    assert none.fn == int((y_values == 1).sum())
    assert none.fp == 0
    assert none.cost == pytest.approx(5.0 * none.fn, abs=1e-12)
    assert none.intervention_rate == pytest.approx(0.0, abs=1e-12)
    assert none.miss_rate == pytest.approx(1.0, abs=1e-12)

    assert all_m.fn == 0
    assert all_m.fp == int((y_values == 0).sum())
    assert all_m.cost == pytest.approx(1.0 * all_m.fp, abs=1e-12)
    assert all_m.intervention_rate == pytest.approx(1.0, abs=1e-12)
    assert all_m.miss_rate == pytest.approx(0.0, abs=1e-12)


def test_smoke_real_2000_logistic_and_mlp() -> None:
    """Mục đích: smoke 2.000 mẫu thật cho Logistic + MLP và chọn ngưỡng.

    Kỳ vọng: tau_emp ∈ [0.01,0.99], chi phí hữu hạn, chỉ số trong [0,1],
    thời gian <30 giây. Dung sai: atol=1e-12 cho hữu hạn.
    """
    data_path = ROOT / "default of credit card clients.xls"
    if not data_path.exists():
        pytest.skip("Không có file dữ liệu thật để chạy smoke test")

    t0 = time.perf_counter()
    from data_prep import load_and_clean_data
    from mlp import predict_mlp_proba, train_mlp
    from optim_linear import predict_proba_linear, train_logistic_regression

    X_tr, X_val, X_te, y_tr, y_val, y_te = load_and_clean_data(
        str(data_path), group_g=1
    )
    rng = np.random.default_rng(2026)
    idx_tr = rng.choice(len(X_tr), size=2_000, replace=False)
    idx_val = rng.choice(len(X_val), size=2_000, replace=False)
    idx_te = rng.choice(len(X_te), size=2_000, replace=False)

    logistic_res = train_logistic_regression(
        X_tr[idx_tr],
        y_tr[idx_tr],
        method="momentum",
        lr=0.1,
        alpha=1e-4,
        epochs=300,
        seed=2027,
    )
    pd_val_log = predict_proba_linear(
        X_val[idx_val], logistic_res["w"], logistic_res["b"]
    )
    pd_te_log = predict_proba_linear(
        X_te[idx_te], logistic_res["w"], logistic_res["b"]
    )

    layers = [X_tr.shape[1], 8, 1]
    mlp_params, _ = train_mlp(
        X_tr[idx_tr],
        y_tr[idx_tr],
        layers,
        eta=0.1,
        epochs=20,
        batch_size=64,
        seed=2027,
    )
    pd_val_mlp = predict_mlp_proba(X_val[idx_val], mlp_params)
    pd_te_mlp = predict_mlp_proba(X_te[idx_te], mlp_params)

    for model, pd_val, pd_test in (
        ("Logistic", pd_val_log, pd_te_log),
        ("MLP", pd_val_mlp, pd_te_mlp),
    ):
        selection = cp.select_threshold_on_val(y_val[idx_val], pd_val)
        assert 0.01 <= selection.tau <= 0.99
        m = cp.evaluate_policy(y_te[idx_te], pd_test, selection.tau)
        assert np.isfinite(m.cost)
        assert np.isfinite(m.cost_per_customer)
        assert 0.0 <= m.precision <= 1.0
        assert 0.0 <= m.recall <= 1.0
        assert 0.0 <= m.intervention_rate <= 1.0
        assert 0.0 <= m.miss_rate <= 1.0

    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0
