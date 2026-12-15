"""Test cho R2 - Sorting Smoothing Method (ssm.py).

Chạy từ thư mục gốc dự án::

    pytest -q tests/test_ssm.py

Mỗi test ghi rõ mục đích, giá trị kỳ vọng và dung sai trong docstring.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ssm  # noqa: E402


# ---------------------------------------------------------------------------
# (a) Đúng toán học
# ---------------------------------------------------------------------------


def test_perfect_calibration_synthetic_50000() -> None:
    """Mục đích: kiểm tra SSM trên dữ liệu hiệu chỉnh hoàn hảo.

    Sinh N=50.000, PD~U(0.02,0.98), Y~Bernoulli(PD). Kỳ vọng: R²>0.95,
    |A|<0.02, |B-1|<0.05. Dung sai: atol=1e-12 cho P_i, các ngưỡng như trên.
    """
    rng = np.random.default_rng(2026)
    n_samples = 50_000
    pd_values = rng.uniform(0.02, 0.98, n_samples)
    y_values = rng.binomial(1, pd_values)

    result = ssm.sorting_smoothing(pd_values, y_values, n=50)
    fit = ssm.linear_regression_manual(result.pd_centers, result.p_smoothed)

    assert np.all(result.p_smoothed >= 0.0)
    assert np.all(result.p_smoothed <= 1.0)
    assert fit.r2 > 0.95
    assert abs(fit.A) < 0.02
    assert abs(fit.B - 1.0) < 0.05


def test_reversed_pd_gives_negative_slope() -> None:
    """Mục đích: kiểm tra PD ngược chiều nhãn cho hệ số B âm.

    Sinh Y~Bernoulli(1-PD). Kỳ vọng: B<0 và R² vẫn dương.
    Dung sai: atol=1e-12 cho phép so sánh B<0.
    """
    rng = np.random.default_rng(2027)
    n_samples = 30_000
    pd_values = rng.uniform(0.02, 0.98, n_samples)
    y_values = rng.binomial(1, 1.0 - pd_values)

    result = ssm.sorting_smoothing(pd_values, y_values, n=50)
    fit = ssm.linear_regression_manual(result.pd_centers, result.p_smoothed)

    assert fit.B < 0.0
    assert fit.r2 > 0.9


def test_smoothed_count_and_manual_window() -> None:
    """Mục đích: kiểm tra số điểm sau làm trơn và công thức cửa sổ.

    Với N=10, n=2: đúng N-2n=6 điểm; so với vòng lặp thuần tính tay.
    Dung sai: atol=1e-12.
    """
    pd_values = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    y_values = np.array([0, 1, 0, 0, 1, 1, 0, 1, 0, 1], dtype=int)
    n = 2

    result = ssm.sorting_smoothing(pd_values, y_values, n=n)
    expected = np.array(
        [np.mean(y_values[i - n : i + n + 1]) for i in range(n, len(y_values) - n)]
    )

    assert result.p_smoothed.size == len(y_values) - 2 * n == 6
    assert np.allclose(result.p_smoothed, expected, atol=1e-12)
    assert np.allclose(result.pd_centers, pd_values[n:-n], atol=1e-12)
    assert np.isnan(result.p_full[:n]).all()
    assert np.isnan(result.p_full[-n:]).all()
    assert np.array_equal(result.p_full[n:-n], result.p_smoothed)


def test_manual_regression_matches_polyfit_and_linregress() -> None:
    """Mục đích: kiểm tra hồi quy tự viết khớp NumPy/SciPy.

    Kỳ vọng: A, B, R² khớp np.polyfit và scipy.stats.linregress.
    Dung sai: atol=1e-8.
    """
    from scipy.stats import linregress

    rng = np.random.default_rng(2028)
    x = rng.uniform(-2.0, 3.0, 500)
    y = 2.5 * x - 1.2 + 0.1 * rng.normal(size=500)
    fit = ssm.linear_regression_manual(x, y)

    poly_b, poly_a = np.polyfit(x, y, 1)
    lr = linregress(x, y)

    assert fit.B == pytest.approx(poly_b, abs=1e-8)
    assert fit.A == pytest.approx(poly_a, abs=1e-8)
    assert fit.B == pytest.approx(lr.slope, abs=1e-8)
    assert fit.A == pytest.approx(lr.intercept, abs=1e-8)
    assert fit.r2 == pytest.approx(lr.rvalue ** 2, abs=1e-8)


# ---------------------------------------------------------------------------
# (b) Tính chất bất biến
# ---------------------------------------------------------------------------


def test_probabilities_in_unit_interval_and_brier_matches_sklearn() -> None:
    """Mục đích: kiểm tra P_i ∈ [0,1] và Brier khớp sklearn.

    Kỳ vọng: mọi P_i trong [0,1]; Brier = sklearn.metrics.brier_score_loss.
    Dung sai: atol=1e-12.
    """
    from sklearn.metrics import brier_score_loss

    rng = np.random.default_rng(2029)
    pd_values = rng.uniform(size=2_000)
    y_values = rng.binomial(1, pd_values)

    result = ssm.sorting_smoothing(pd_values, y_values, n=10)
    assert np.all(result.p_smoothed >= 0.0)
    assert np.all(result.p_smoothed <= 1.0)

    ours = ssm.brier_score(pd_values, y_values)
    sklearn_value = float(brier_score_loss(y_values, pd_values))
    assert ours == pytest.approx(sklearn_value, abs=1e-12)


def test_shuffle_invariance_and_ties() -> None:
    """Mục đích: kiểm tra bất biến khi xáo trộn và xử lý PD trùng nhau.

    Kỳ vọng: dãy PD/Y đã sắp và P_i không đổi khi hoán vị đầu vào, kể cả
    khi PD có ties (tie-break theo Y). Dung sai: atol=0 cho dữ liệu rời rạc.
    """
    rng = np.random.default_rng(2030)

    # Trường hợp PD phân biệt.
    n_samples = 600
    pd_values = rng.uniform(size=n_samples)
    y_values = rng.binomial(1, pd_values)
    result_a = ssm.sorting_smoothing(pd_values, y_values, n=7)
    perm = rng.permutation(n_samples)
    result_b = ssm.sorting_smoothing(pd_values[perm], y_values[perm], n=7)

    assert np.array_equal(result_a.pd_centers, result_b.pd_centers)
    assert np.array_equal(result_a.y_sorted, result_b.y_sorted)
    assert np.allclose(result_a.p_smoothed, result_b.p_smoothed, atol=0.0)

    # Trường hợp PD trùng nhau (ties).
    pd_ties = np.repeat(np.linspace(0.05, 0.95, 30), 20)
    y_ties = rng.binomial(1, pd_ties)
    result_ties_a = ssm.sorting_smoothing(pd_ties, y_ties, n=5)
    perm_ties = rng.permutation(len(pd_ties))
    result_ties_b = ssm.sorting_smoothing(
        pd_ties[perm_ties], y_ties[perm_ties], n=5
    )

    assert np.array_equal(result_ties_a.y_sorted, result_ties_b.y_sorted)
    assert np.array_equal(result_ties_a.pd_centers, result_ties_b.pd_centers)
    assert np.allclose(
        result_ties_a.p_smoothed, result_ties_b.p_smoothed, atol=0.0
    )


def test_reliability_table_invariants() -> None:
    """Mục đích: kiểm tra bảng reliability 10 bin phân vị.

    Kỳ vọng: 1..10 bin, tổng count = N, mean_pd/mean_y ∈ [0,1], bin tăng dần.
    Dung sai: atol=1e-12.
    """
    rng = np.random.default_rng(2031)
    n_samples = 3_000
    pd_values = rng.uniform(size=n_samples)
    y_values = rng.binomial(1, pd_values)

    rel = ssm.quantile_reliability(pd_values, y_values, n_bins=10)
    assert 1 <= len(rel) <= 10
    assert int(rel["count"].sum()) == n_samples
    assert np.all(rel["mean_pd"].to_numpy() >= 0.0)
    assert np.all(rel["mean_pd"].to_numpy() <= 1.0)
    assert np.all(rel["mean_y"].to_numpy() >= 0.0)
    assert np.all(rel["mean_y"].to_numpy() <= 1.0)
    assert np.all(np.diff(rel["mean_pd"].to_numpy()) >= -1e-12)


# ---------------------------------------------------------------------------
# (c) Biên và lỗi
# ---------------------------------------------------------------------------


def test_edge_invalid_inputs_raise_clear_errors() -> None:
    """Mục đích: kiểm tra lỗi đầu vào biên.

    Kỳ vọng: ValueError rõ ràng cho N<2n+1, PD ngoài [0,1], NaN, Y không 0/1,
    mảng rỗng. Dung sai: atol=0 (chỉ kiểm tra ngoại lệ).
    """
    with pytest.raises(ValueError, match=r"2n\+1"):
        ssm.sorting_smoothing([0.1, 0.2], [0, 1], n=2)
    with pytest.raises(ValueError, match="PD phải"):
        ssm.sorting_smoothing([-0.1, 0.5], [0, 1], n=0)
    with pytest.raises(ValueError, match="NaN"):
        ssm.sorting_smoothing([np.nan, 0.5], [0, 1], n=0)
    with pytest.raises(ValueError, match="Y chỉ"):
        ssm.sorting_smoothing([0.1, 0.5], [0, 2], n=0)
    with pytest.raises(ValueError, match="rỗng"):
        ssm.sorting_smoothing([], [], n=0)
    with pytest.raises(ValueError, match="n phải"):
        ssm.sorting_smoothing([0.1, 0.2, 0.3], [0, 1, 0], n=-1)
    with pytest.raises(ValueError, match="n phải"):
        ssm.sorting_smoothing([0.1, 0.2, 0.3], [0, 1, 0], n=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n phải"):
        ssm.sorting_smoothing([0.1, 0.2, 0.3], [0, 1, 0], n=True)  # type: ignore[arg-type]


def test_edge_all_zero_or_all_one_labels() -> None:
    """Mục đích: kiểm tra Y toàn 0/toàn 1 không crash.

    Kỳ vọng: có cảnh báo, B=0, A=mean(Y), Brier hữu hạn, đúng N-2n điểm.
    Dung sai: atol=1e-12.
    """
    rng = np.random.default_rng(2032)
    n_samples = 1_000
    pd_values = rng.uniform(size=n_samples)

    for label in (0, 1):
        y_values = np.full(n_samples, label, dtype=int)
        metrics = ssm.evaluate_pd(pd_values, y_values, n=20)
        assert metrics.n_points == n_samples - 40
        assert metrics.A == pytest.approx(float(label), abs=1e-12)
        assert metrics.B == pytest.approx(0.0, abs=1e-12)
        assert np.isfinite(metrics.brier_pd)
        assert np.isfinite(metrics.brier_smoothed)
        assert "Y toàn" in metrics.warning


def test_edge_constant_pd_and_constant_y() -> None:
    """Mục đích: kiểm tra PD hằng số và y hằng số.

    Kỳ vọng: B=0, có cảnh báo, reliability chỉ 1 bin, không crash.
    Dung sai: atol=1e-12.
    """
    pd_values = np.full(500, 0.3)
    rng = np.random.default_rng(2033)
    y_values = rng.binomial(1, pd_values)

    metrics = ssm.evaluate_pd(pd_values, y_values, n=10, n_bins=10)
    assert metrics.B == pytest.approx(0.0, abs=1e-12)
    assert "x hằng số" in metrics.warning
    assert len(metrics.reliability) == 1
    assert int(metrics.reliability["count"].iloc[0]) == 500
    # Không rò rỉ nhãn Y khi PD trùng nhau: mọi P_i phải đúng bằng mean(Y).
    assert np.allclose(metrics.ssm.p_smoothed, float(np.mean(y_values)), atol=1e-12)

    # Reliability với ít giá trị PD phân biệt (2 hoặc 3 giá trị) không bị gộp mất bin.
    rel_2 = ssm.quantile_reliability([0.2, 0.2, 0.8, 0.8], [0, 0, 1, 1], n_bins=10)
    assert len(rel_2) == 2
    rel_3 = ssm.quantile_reliability(
        [0.1, 0.1, 0.5, 0.5, 0.9, 0.9], [0, 0, 0, 1, 1, 1], n_bins=10
    )
    assert len(rel_3) == 3

    # build_comments không cắt mất câu lưu ý cuối khi có >= 2 mô hình.
    comments = ssm.build_comments([metrics, metrics])
    assert len(comments) == 4
    assert any("Lưu ý" in c for c in comments)


# ---------------------------------------------------------------------------
# Smoke test trên dữ liệu thật
# ---------------------------------------------------------------------------


def test_smoke_real_2000_logistic_and_mlp() -> None:
    """Mục đích: smoke test 2.000 mẫu thật cho cả Logistic và MLP.

    Kỳ vọng: SSM đúng N-2n điểm, A/B/R²/Brier hữu hạn, Logistic R²>0.5,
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
    idx_te = rng.choice(len(X_te), size=2_000, replace=False)

    # Logistic trên 2.000 mẫu.
    logistic_res = train_logistic_regression(
        X_tr[idx_tr],
        y_tr[idx_tr],
        method="momentum",
        lr=0.1,
        alpha=1e-4,
        epochs=300,
        seed=2027,
    )
    pd_logistic = predict_proba_linear(
        X_te[idx_te], logistic_res["w"], logistic_res["b"]
    )
    metrics_logistic = ssm.evaluate_pd(
        pd_logistic, y_te[idx_te], n=50, n_bins=10, model_name="Logistic"
    )
    assert metrics_logistic.n_points == 2_000 - 100
    assert np.all(
        np.isfinite(
            [
                metrics_logistic.A,
                metrics_logistic.B,
                metrics_logistic.r2,
                metrics_logistic.brier_pd,
            ]
        )
    )
    assert metrics_logistic.r2 > 0.5

    # MLP nhỏ trên cùng 2.000 mẫu.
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
    pd_mlp = predict_mlp_proba(X_te[idx_te], mlp_params)
    metrics_mlp = ssm.evaluate_pd(
        pd_mlp, y_te[idx_te], n=50, n_bins=10, model_name="MLP"
    )
    assert metrics_mlp.n_points == 2_000 - 100
    assert np.all(
        np.isfinite(
            [
                metrics_mlp.A,
                metrics_mlp.B,
                metrics_mlp.r2,
                metrics_mlp.brier_pd,
            ]
        )
    )

    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0
