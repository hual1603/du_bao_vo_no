"""Test cho R1–R4 - evaluate.py (metric, bootstrap, PSI, lỗi, chống rò rỉ).

Chạy từ thư mục gốc dự án::

    pytest -q tests/test_evaluate.py

Mỗi test ghi rõ mục đích, giá trị kỳ vọng và dung sai trong docstring.
"""

from __future__ import annotations

import importlib
import inspect
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

import evaluate as ev

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "default of credit card clients.xls"


# ---------------------------------------------------------------------------
# Helper sinh dữ liệu tổng hợp
# ---------------------------------------------------------------------------


def _synthetic_scores(n: int, seed: int, p_bad: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """Sinh nhãn 0/1 và score có tín hiệu, bảo đảm đủ hai lớp."""
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, p_bad, size=n).astype(int)
    y[:2] = [0, 1]
    scores = y.astype(float) + rng.normal(0.0, 0.8, size=n)
    return y, scores


# ---------------------------------------------------------------------------
# (a) Đúng toán học
# ---------------------------------------------------------------------------


def test_auc_matches_sklearn_with_ties() -> None:
    """Mục đích: AUC tự viết khớp sklearn kể cả ties.

    Kỳ vọng: |AUC_manual - roc_auc_score| <= 1e-10 với cả nhãn 0/1 và -1/+1.
    """
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 0])
    s = np.array([0.10, 0.40, 0.35, 0.80, 0.80, 0.40, 0.90, 0.20, 0.60, 0.30])
    expected = roc_auc_score(y, s)
    assert ev.auc_score(y, s) == pytest.approx(expected, abs=1e-10)
    y_pm1 = np.where(y == 1, 1, -1)
    assert ev.auc_score(y_pm1, s) == pytest.approx(expected, abs=1e-10)


def test_gini_and_ks_match_reference() -> None:
    """Mục đích: Gini = 2*AUC-1; KS khớp scipy.stats.ks_2samp.

    Kỳ vọng: Gini sai số <= 1e-12; KS sai số <= 1e-12.
    """
    y, s = _synthetic_scores(500, seed=11)
    auc = ev.auc_score(y, s)
    assert ev.gini_from_auc(auc) == pytest.approx(2.0 * auc - 1.0, abs=1e-12)
    expected_ks = float(ks_2samp(s[y == 1], s[y == 0]).statistic)
    assert ev.ks_statistic(y, s) == pytest.approx(expected_ks, abs=1e-12)


def test_perfect_random_and_reversed_scores() -> None:
    """Mục đích: kiểm tra các trường hợp biên của AUC.

    Kỳ vọng: điểm hoàn hảo -> AUC=1; đảo dấu -> 1-AUC; score ngẫu nhiên
    N=20.000 -> AUC trong [0.48, 0.52].
    """
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert ev.auc_score(y, s) == pytest.approx(1.0, abs=1e-12)
    assert ev.auc_score(y, -s) == pytest.approx(0.0, abs=1e-12)

    rng = np.random.default_rng(42)
    y_rand = rng.integers(0, 2, size=20000)
    s_rand = rng.normal(size=20000)
    auc_rand = ev.auc_score(y_rand, s_rand)
    assert 0.48 <= auc_rand <= 0.52


def test_log_loss_and_brier_manual_values() -> None:
    """Mục đích: so khớp log-loss/Brier với tính tay.

    Kỳ vọng: y=[0,1], p=[0.25,0.75] -> log-loss ≈ 0.287682, Brier=0.0625,
    dung sai 1e-12.
    """
    y = np.array([0, 1])
    p = np.array([0.25, 0.75])
    assert ev.log_loss_score(y, p) == pytest.approx(0.2876820724517809, abs=1e-12)
    assert ev.brier_score(y, p) == pytest.approx(0.0625, abs=1e-12)


# ---------------------------------------------------------------------------
# (b) Tính chất bất biến
# ---------------------------------------------------------------------------


def test_majority_baseline_auc_and_recall() -> None:
    """Mục đích: majority baseline phải có AUC=0.5 và recall dương=0.

    Kỳ vọng: score hằng -> AUC đúng 0.5 (atol 1e-12); ngưỡng 0.5 -> recall=0.
    """
    y = np.array([0] * 80 + [1] * 20)
    score = ev.majority_baseline_scores(y, n_samples=y.size)
    assert ev.auc_score(y, score) == pytest.approx(0.5, abs=1e-12)
    metrics = ev.classification_metrics_at_threshold(y, score, tau=0.5)
    assert metrics["recall"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["precision"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["f1"] == pytest.approx(0.0, abs=1e-12)


def test_bootstrap_ci_contains_point_and_reproducible() -> None:
    """Mục đích: CI bootstrap chứa AUC điểm và tái lập với cùng seed.

    Kỳ vọng: ci_low <= AUC <= ci_high; 1.000 mẫu; hai lần cùng seed giống
    nhau tuyệt đối (atol 1e-12).
    """
    y, s = _synthetic_scores(400, seed=7)
    point = ev.auc_score(y, s)
    ci1 = ev.bootstrap_auc_ci(y, s, n_boot=1000, seed=123)
    ci2 = ev.bootstrap_auc_ci(y, s, n_boot=1000, seed=123)
    assert ci1.samples.size == 1000
    assert ci1.ci_low <= point <= ci1.ci_high
    assert np.allclose(ci1.samples, ci2.samples, atol=1e-12)


def test_bootstrap_ci_width_decreases_with_n() -> None:
    """Mục đích: CI phải hẹp hơn khi N tăng.

    Kỳ vọng: width(N=2.000) < width(N=200) với cùng seed và cùng cơ chế sinh.
    """
    y_small, s_small = _synthetic_scores(200, seed=5)
    y_large, s_large = _synthetic_scores(2000, seed=5)
    ci_small = ev.bootstrap_auc_ci(y_small, s_small, n_boot=1000, seed=99)
    ci_large = ev.bootstrap_auc_ci(y_large, s_large, n_boot=1000, seed=99)
    width_small = ci_small.ci_high - ci_small.ci_low
    width_large = ci_large.ci_high - ci_large.ci_low
    assert width_large < width_small


def test_paired_bootstrap_identical_and_clearly_better() -> None:
    """Mục đích: bootstrap ghép cặp cho hai mô hình giống hệt / khác rõ.

    Kỳ vọng: giống hệt -> mean_diff≈0 (atol 1e-12), CI chứa 0, p=1;
    A tốt hơn rõ -> ci_low > 0 và p < 0.05.
    """
    y, s = _synthetic_scores(400, seed=21)
    same = ev.paired_bootstrap_auc_diff(y, s, s, n_boot=1000, seed=7)
    assert same.mean_diff == pytest.approx(0.0, abs=1e-12)
    assert same.ci_low <= 0.0 <= same.ci_high
    assert same.p_value == pytest.approx(1.0, abs=1e-12)

    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 0.5, size=y.size)
    score_good = 2.0 * y + noise
    score_bad = 0.1 * y + noise
    better = ev.paired_bootstrap_auc_diff(
        y, score_good, score_bad, n_boot=1000, seed=8
    )
    assert better.ci_low > 0.0
    assert better.p_value < 0.05


# ---------------------------------------------------------------------------
# PSI
# ---------------------------------------------------------------------------


def test_psi_identical_shift_and_empty_bins() -> None:
    """Mục đích: PSI đúng các tính chất cơ bản và an toàn bin rỗng.

    Kỳ vọng: cùng phân phối -> 0 (atol 1e-12); dịch +1σ -> >0.25;
    PSI luôn >=0; bin rỗng không sinh inf/NaN.
    """
    rng = np.random.default_rng(2026)
    train = rng.normal(size=5000)
    assert ev.psi(train, train) == pytest.approx(0.0, abs=1e-12)
    shifted = train + float(np.std(train))
    assert ev.psi(train, shifted) > 0.25
    assert ev.psi(train, shifted[::-1]) >= 0.0

    train_sparse = np.r_[np.zeros(50), np.ones(50)]
    test_outside = np.full(30, 10.0)
    value = ev.psi(train_sparse, test_outside)
    assert np.isfinite(value)
    assert value >= 0.0


# ---------------------------------------------------------------------------
# Phân tích lỗi
# ---------------------------------------------------------------------------


def test_error_analysis_exactly_five_fp_and_fn() -> None:
    """Mục đích: lấy đúng 5 FP, 5 FN tự tin nhất và gán nhóm nguyên nhân.

    Kỳ vọng: 10 dòng; FP có y_true=0 & score>=tau; FN có y_true=1 &
    score<tau; confidence giảm dần; group_count cộng đúng 10.
    """
    n = 200
    y = np.r_[np.zeros(100, dtype=int), np.ones(100, dtype=int)]
    rng = np.random.default_rng(1)
    scores = np.r_[
        np.r_[np.linspace(0.6, 0.99, 10), rng.uniform(0.0, 0.45, 90)],
        np.r_[np.linspace(0.01, 0.4, 10), rng.uniform(0.55, 1.0, 90)],
    ]
    df = pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "PAY_0": np.r_[np.full(10, 2), np.zeros(190)],
            "UTIL_1": np.linspace(0.0, 1.0, n),
            "LIMIT_BAL": np.full(n, 100000.0),
            "TOTAL_DELAY_MONTHS": np.r_[np.full(10, 2), np.zeros(190)],
            "MAX_DELAY_MONTHS": np.r_[np.full(10, 2), np.zeros(190)],
            "PAY_RATIO_1": np.full(n, 0.5),
            "DEBT_TREND_6M": np.zeros(n),
        }
    )
    errors, groups = ev.analyze_errors(
        y,
        scores,
        tau=0.5,
        feature_frame=df,
        main_features=["PAY_0", "UTIL_1"],
        k=5,
        id_col="customer_id",
        limit_median=100000.0,
    )
    assert len(errors) == 10
    fp = errors[errors["error_type"] == "FP"].reset_index(drop=True)
    fn = errors[errors["error_type"] == "FN"].reset_index(drop=True)
    assert len(fp) == 5 and len(fn) == 5
    assert np.all(fp["y_true"].to_numpy() == 0)
    assert np.all(fp["score"].to_numpy() >= 0.5)
    assert np.all(fn["y_true"].to_numpy() == 1)
    assert np.all(fn["score"].to_numpy() < 0.5)
    assert np.all(np.diff(fp["confidence"].to_numpy()) < 0.0)
    assert np.all(np.diff(fn["confidence"].to_numpy()) < 0.0)
    assert int(groups["count"].sum()) == 10
    assert not groups.empty


def test_select_threshold_on_val_minimizes_cost() -> None:
    """Mục đích: kiểm tra select_threshold_on_val chọn ngưỡng tối thiểu hoá chi phí."""
    y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p_val = np.array([0.05, 0.10, 0.15, 0.20, 0.60, 0.70, 0.80, 0.90])
    sel = ev.select_threshold_on_val(y_val, p_val, c_fp=1.0, c_fn=5.0, kind="probability")
    assert 0.20 < sel.tau <= 0.60
    assert sel.min_cost == pytest.approx(0.0, abs=1e-12)

    m_val = np.array([-5.0, -3.0, -1.0, -0.5, 2.0, 3.0, 4.0, 5.0])
    sel_m = ev.select_threshold_on_val(y_val, m_val, c_fp=1.0, c_fn=5.0, kind="margin")
    assert -0.5 < sel_m.tau <= 2.0
    assert sel_m.min_cost == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# (c) Biên và lỗi
# ---------------------------------------------------------------------------


def test_edges_and_invalid_inputs_raise() -> None:
    """Mục đích: kiểm tra lỗi đầu vào rỗng/một lớp/NaN/n_boot sai.

    Kỳ vọng: các trường hợp dưới đây đều raise ValueError.
    """
    with pytest.raises(ValueError):
        ev.auc_score([], [])
    with pytest.raises(ValueError):
        ev.auc_score([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        ev.auc_score([0, 1], [0.1, np.nan])
    with pytest.raises(ValueError):
        ev.bootstrap_auc_ci([0, 1], [0.1, 0.9], n_boot=0)
    with pytest.raises(ValueError):
        ev.psi([], [1.0, 2.0])
    with pytest.raises(ValueError):
        ev.log_loss_score([0, 1], [-0.1, 0.9])
    with pytest.raises(ValueError):
        ev.brier_score([0, 1], [0.1, 1.2])


# ---------------------------------------------------------------------------
# (d) Chống rò rỉ Test
# ---------------------------------------------------------------------------


def test_threshold_selection_has_no_test_parameter() -> None:
    """Mục đích: bảo đảm hàm chọn ngưỡng không nhận Test.

    Kỳ vọng: signature chỉ có y_val/score_val/c_fp/c_fn/kind, không có
    tham số tên chứa 'test'.
    """
    params = list(inspect.signature(ev.select_threshold_on_val).parameters)
    assert "y_val" in params
    assert "score_val" in params
    assert not any("test" in p.lower() for p in params)
    # Kiểm tra entry-point chạy trọn bộ R1–R4 + Final Eval tồn tại.
    all_params = list(inspect.signature(ev.run_all_tv4).parameters)
    assert {"data_path", "outdir", "group_g", "seed"}.issubset(all_params)


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Không có dữ liệu thật")
def test_run_final_eval_smoke_and_blocks_second_call(tmp_path: Path) -> None:
    """Mục đích: smoke 2.000 mẫu thật, sinh đủ bảng/hình, chặn gọi lần 2.

    Kỳ vọng: 7 mô hình; majority AUC=0.5 & recall=0; bootstrap 1.000 lần;
    đủ 5 file; gọi lần 2 raise RuntimeError và loader Test chỉ chạy 1 lần;
    thời gian < 30 giây.
    """
    mod = importlib.reload(ev)
    calls = {"n": 0}
    original_loader = mod._load_data_bundle

    def spy_loader(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return original_loader(*args, **kwargs)

    mod._load_data_bundle = spy_loader  # type: ignore[assignment]
    try:
        start = time.time()
        result = mod.run_final_eval(
            data_path=DATA_PATH,
            outdir=tmp_path,
            group_g=1,
            n_boot=1000,
            max_rows=2000,
            logistic_epochs=300,
            woe_epochs=500,
            mlp_epochs=8,
            perceptron_epochs=5,
            verbose=False,
        )
        elapsed = time.time() - start

        summary = result["summary"]
        assert len(summary) == 7
        assert set(summary["model"]) == {
            "Majority baseline",
            "Logistic (biến gốc)",
            "Logistic (biến mới)",
            "Logistic WoE",
            "PLA",
            "Pocket",
            "MLP",
        }
        majority = summary[summary["model"] == "Majority baseline"].iloc[0]
        assert majority["auc"] == pytest.approx(0.5, abs=1e-12)
        assert majority["recall"] == pytest.approx(0.0, abs=1e-12)
        assert (summary["bootstrap_n"] == 1000).all()
        assert np.all(np.isfinite(summary["auc"].to_numpy()))
        margin_rows = summary[summary["kind"] == "margin"]
        assert margin_rows["log_loss"].isna().all()
        assert margin_rows["brier"].isna().all()

        for rel in (
            "tables/test_summary.csv",
            "tables/bootstrap_paired.csv",
            "tables/errors_10.csv",
            "tables/error_groups.csv",
            "tables/psi.csv",
            "figures/roc_all.png",
            "figures/bootstrap_diff.png",
        ):
            assert (tmp_path / rel).exists(), rel

        assert calls["n"] == 1
        with pytest.raises(RuntimeError):
            mod.run_final_eval(
                data_path=DATA_PATH,
                outdir=tmp_path,
                group_g=1,
                n_boot=1000,
                max_rows=2000,
                verbose=False,
            )
        assert calls["n"] == 1
        assert elapsed < 30.0
    finally:
        mod._load_data_bundle = original_loader  # type: ignore[assignment]
        mod._reset_eval_state()
