"""Test cho R1 - scorecard.py.

Chạy từ thư mục gốc dự án::

    pytest -q tests/test_scorecard.py

Mỗi test ghi rõ mục đích, giá trị kỳ vọng và dung sai trong docstring.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scorecard as sc  # noqa: E402


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _manual_bin(name: str, edges, woe) -> sc.BinSpec:
    """Tạo BinSpec thủ công để test công thức điểm, không cần fit."""
    edges_arr = np.asarray(edges, dtype=float)
    woe_arr = np.asarray(woe, dtype=float)
    k = len(woe_arr)
    return sc.BinSpec(
        name=name,
        edges=edges_arr,
        woe=woe_arr,
        iv=0.0,
        iv_bins=np.zeros(k),
        counts=np.ones(k),
        pct_good=np.full(k, 100.0 / k),
        pct_bad=np.full(k, 100.0 / k),
        monotonic=True,
    )


# ---------------------------------------------------------------------------
# (a) Đúng toán học
# ---------------------------------------------------------------------------


def test_factor_offset_base_odds() -> None:
    """Mục đích: kiểm tra hằng số quy đổi điểm.

    Kỳ vọng: Factor = 20/ln2 ≈ 28.8539; Offset = 600 - Factor*ln(50) ≈ 487.12.
    Dung sai: atol = 0.01 cho hai hằng số, atol = 1e-12 cho công thức.
    """
    assert sc.FACTOR == pytest.approx(28.8539, abs=0.01)
    assert sc.OFFSET == pytest.approx(487.12, abs=0.01)
    assert sc.FACTOR == pytest.approx(20.0 / math.log(2.0), abs=1e-12)
    assert sc.OFFSET == pytest.approx(600.0 - sc.FACTOR * math.log(50.0), abs=1e-12)


def test_score_at_base_odds_and_pdo() -> None:
    """Mục đích: kiểm tra quy đổi odds -> điểm và PDO.

    Kỳ vọng: odds 50:1 = 600 điểm; odds 100:1 = 620; odds 25:1 = 580;
    PD = 1/51 cho odds 50:1. Dung sai: atol = 1e-9.
    """
    assert sc.score_from_odds(50.0) == pytest.approx(600.0, abs=1e-9)
    assert sc.score_from_odds(100.0) == pytest.approx(620.0, abs=1e-9)
    assert sc.score_from_odds(25.0) == pytest.approx(580.0, abs=1e-9)
    assert sc.score_from_pd(1.0 / 51.0) == pytest.approx(600.0, abs=1e-9)

    # Mỗi lần odds good:bad tăng gấp đôi thì điểm tăng đúng PDO = 20.
    for odds in (1.0, 2.0, 4.0, 8.0, 50.0, 100.0, 200.0):
        delta = sc.score_from_odds(2.0 * odds) - sc.score_from_odds(odds)
        assert delta == pytest.approx(20.0, abs=1e-9)

    # score -> PD -> score là ánh xạ nghịch đảo.
    for score in (300.0, 487.122876, 600.0, 800.0):
        assert sc.score_from_pd(sc.pd_from_score(score)) == pytest.approx(score, abs=1e-6)


def test_component_sum_equals_score_from_pd() -> None:
    """Mục đích: kiểm tra tổng điểm thành phần = Offset + Factor*ln(odds).

    Kỳ vọng: tổng ``points`` trong detail (gồm dòng _BASE_) bằng
    ``score_from_pd(PD)``. Dung sai: atol = 1e-6.
    """
    spec = sc.WoESpec(
        bins={
            "x1": _manual_bin("x1", [0.0], [-1.0, 1.0]),
            "x2": _manual_bin("x2", [1.0], [0.5, -0.5]),
        },
        features=["x1", "x2"],
    )
    model = {"w": np.array([-0.8, -1.3]), "b": 0.4}
    df = pd.DataFrame({"x1": [0.5], "x2": [2.0]})

    res = sc.score_customers(df, spec, model)
    total_from_detail = float(res.detail["points"].sum())
    total_from_summary = float(res.summary.loc[0, "total_score"])
    total_from_pd = float(sc.score_from_pd(res.summary.loc[0, "pd"]))

    assert len(res.detail) == 3  # 1 dòng base + 2 biến
    assert total_from_detail == pytest.approx(total_from_summary, abs=1e-9)
    assert total_from_detail == pytest.approx(total_from_pd, abs=1e-6)


def test_score_table_formula_and_sign() -> None:
    """Mục đích: kiểm tra bảng điểm từng bin và dấu hệ số.

    Kỳ vọng: points = -Factor*coef*WoE; base = Offset - Factor*b.
    Với coef âm, bin có WoE cao hơn phải nhận nhiều điểm hơn.
    Dung sai: atol = 1e-12.
    """
    spec = sc.WoESpec(
        bins={"x": _manual_bin("x", [0.0], [-1.0, 1.0])},
        features=["x"],
    )
    model = {"w": np.array([-0.7]), "b": 0.2}
    table, base = sc.build_score_table(spec, model)

    expected_points = -sc.FACTOR * table["coef"].to_numpy() * table["woe"].to_numpy()
    assert np.allclose(table["points"].to_numpy(), expected_points, atol=1e-12)
    assert base == pytest.approx(sc.OFFSET - sc.FACTOR * 0.2, abs=1e-12)
    # coef = -0.7 < 0 nên WoE = +1 phải được điểm cao hơn WoE = -1.
    assert table.loc[1, "points"] > table.loc[0, "points"]


def test_fit_scorecard_model_drops_positive_coef() -> None:
    """Mục đích: kiểm tra cơ chế loại biến có hệ số dương.

    Kỳ vọng: với hai biến cộng tuyến ngược dấu, tắt drop sẽ có một hệ số
    dương; bật drop thì biến đó bị loại và mọi hệ số còn lại <= 0.
    Dung sai: atol = 1e-12.
    """
    rng = np.random.default_rng(7)
    n = 3000
    x1 = rng.normal(size=n)
    x2 = -x1
    y = np.where(rng.random(n) < sc.sigmoid(1.5 * x1), 1, -1)
    X = pd.DataFrame({"x1": x1, "x2": x2})

    model_all, kept_all, dropped_all = sc.fit_scorecard_model(
        X,
        y,
        ["x1", "x2"],
        alpha=1e-4,
        epochs=2000,
        lr=0.3,
        backend="tv2",
        seed=2026,
        drop_positive_coef=False,
    )
    assert kept_all == ["x1", "x2"]
    assert dropped_all == []
    assert float(np.max(np.asarray(model_all["w"]))) > 0.0

    model_drop, kept_drop, dropped_drop = sc.fit_scorecard_model(
        X,
        y,
        ["x1", "x2"],
        alpha=1e-4,
        epochs=2000,
        lr=0.3,
        backend="tv2",
        seed=2026,
        drop_positive_coef=True,
    )
    assert len(kept_drop) == 1
    assert len(dropped_drop) == 1
    assert np.all(np.asarray(model_drop["w"], dtype=float) <= 1e-12)


def test_auc_known_values() -> None:
    """Mục đích: kiểm tra AUC theo công thức Mann-Whitney.

    Kỳ vọng: thứ tự hoàn hảo cho AUC = 1; mọi điểm bằng nhau cho AUC = 0.5.
    Dung sai: atol = 1e-12.
    """
    y = np.array([1, 1, -1, -1])
    assert sc.auc_score(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(1.0, abs=1e-12)
    assert sc.auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# (b) Tính chất bất biến
# ---------------------------------------------------------------------------


def test_iv_additivity_nonnegative_and_woe_sign_flip() -> None:
    """Mục đích: kiểm tra IV và tính đối xứng của WoE.

    Kỳ vọng: IV = tổng IV các bin; IV >= 0; đảo nhãn good/bad thì WoE đổi dấu.
    Dung sai: atol = 1e-10.
    """
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=n)
    p_bad = sc.sigmoid(-1.0 + 1.5 * x)
    y = np.where(rng.random(n) < p_bad, 1, -1)
    df = pd.DataFrame({"x": x})

    spec, table = sc.build_woe_table(df, y, ["x"], max_bins=5, verbose=False)
    assert np.all(table["iv_bin"].to_numpy() >= -1e-12)
    assert float(table["iv_bin"].sum()) == pytest.approx(float(table["iv_variable"].iloc[0]), abs=1e-10)
    assert spec.bins["x"].iv >= 0.0

    _, table_flip = sc.build_woe_table(df, -y, ["x"], max_bins=5, verbose=False)
    merged = table.merge(table_flip, on=["variable", "bin"], suffixes=("", "_flip"))
    assert len(merged) == len(table)
    assert np.allclose(
        merged["woe"].to_numpy(),
        -merged["woe_flip"].to_numpy(),
        atol=1e-10,
    )


def test_selected_features_have_monotonic_woe() -> None:
    """Mục đích: kiểm tra mọi biến được chọn có WoE đơn điệu.

    Kỳ vọng: np.diff cùng dấu (tất cả >= -1e-12 hoặc tất cả <= 1e-12)
    cho từng biến. Dung sai: atol = 1e-12.
    """
    rng = np.random.default_rng(1)
    n = 3000
    x = rng.normal(size=n)
    p_bad = sc.sigmoid(-0.5 + 1.2 * x)
    y = np.where(rng.random(n) < p_bad, 1, -1)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=n)})
    spec, table = sc.build_woe_table(df, y, ["x", "z"], max_bins=6, verbose=False)

    for name in spec.features:
        woe = np.asarray(spec.bins[name].woe, dtype=float)
        diff = np.diff(woe)
        assert np.all(diff >= -1e-12) or np.all(diff <= 1e-12), name
        assert spec.bins[name].monotonic is True


def test_nonmonotonic_pattern_is_merged() -> None:
    """Mục đích: kiểm tra cơ chế gộp bin khi WoE tự nhiên không đơn điệu.

    Kỳ vọng: sau khi fit, WoE đơn điệu và có ghi chú ngoại lệ.
    Dung sai: atol = 1e-12.
    """
    x = np.repeat(np.arange(4.0), 250)
    # Tốt-xấu-tốt-xấu để WoE ban đầu không đơn điệu.
    y = np.concatenate(
        [
            np.r_[np.full(200, -1), np.full(50, 1)],
            np.r_[np.full(50, -1), np.full(200, 1)],
            np.r_[np.full(200, -1), np.full(50, 1)],
            np.r_[np.full(50, -1), np.full(200, 1)],
        ]
    )
    spec = sc.fit_bin_spec("x", x, y, max_bins=4, min_bin_frac=0.05)
    diff = np.diff(spec.woe)
    assert spec.monotonic is True
    assert np.all(diff >= -1e-12) or np.all(diff <= 1e-12)
    assert "không đơn điệu" in spec.note


# ---------------------------------------------------------------------------
# (c) Biên và lỗi
# ---------------------------------------------------------------------------


def test_pure_bin_and_single_class_no_inf_nan() -> None:
    """Mục đích: kiểm tra bin chỉ chứa một lớp hoặc nhãn một lớp.

    Kỳ vọng: WoE/IV hữu hạn (smoothing 0.5) và không có NaN/inf.
    Dung sai: kiểm tra hữu hạn tuyệt đối, atol = 0.
    """
    x = np.r_[np.zeros(100), np.ones(100)]
    y_pure = np.r_[np.ones(100), -np.ones(100)]
    spec = sc.fit_bin_spec("x", x, y_pure, max_bins=2)
    assert np.all(np.isfinite(spec.woe))
    assert np.all(np.isfinite(spec.iv_bins))
    assert spec.iv >= 0.0

    spec_one_class = sc.fit_bin_spec("x", x, np.ones(200), max_bins=2)
    assert np.all(np.isfinite(spec_one_class.woe))
    assert np.all(np.isfinite(spec_one_class.iv_bins))


def test_constant_empty_and_nan_variables() -> None:
    """Mục đích: kiểm tra biến hằng số, mảng rỗng, NaN/inf.

    Kỳ vọng: biến hằng số/rỗng được đánh dấu dropped hoặc 1 bin, không crash;
    NaN/inf được điền bằng median Train; WoE luôn hữu hạn.
    Dung sai: atol = 0 cho hữu hạn.
    """
    constant = sc.fit_bin_spec(
        "c",
        np.full(200, 3.0),
        np.tile([1, -1], 100),
    )
    assert constant.dropped is True
    assert len(constant.woe) == 1
    assert np.all(np.isfinite(constant.woe))

    empty = sc.fit_bin_spec("e", np.array([]), np.array([]))
    assert empty.dropped is True
    assert np.all(np.isfinite(empty.woe))

    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(size=200), np.nan, np.inf, -np.inf]
    y = np.r_[np.where(np.arange(200) % 3 == 0, 1, -1), 1, -1, 1]
    spec = sc.fit_bin_spec("n", x, y)
    assert np.all(np.isfinite(spec.woe))
    assert np.isfinite(spec.nan_fill)

    woe_spec = sc.WoESpec(bins={"n": spec}, features=["n"])
    out = sc.transform_woe(pd.DataFrame({"n": x}), woe_spec)
    assert out["n"].notna().all()
    assert np.all(np.isfinite(out["n"].to_numpy()))

    all_nan = sc.fit_bin_spec("nn", np.full(50, np.nan), np.tile([1, -1], 25))
    assert all_nan.dropped is True
    assert np.all(np.isfinite(all_nan.woe))


def test_rare_bins_are_merged() -> None:
    """Mục đích: kiểm tra bin hiếm (<5%) được gộp.

    Kỳ vọng: trước khi gộp có bin 2% (20/1000); sau khi gộp mọi bin >=5%.
    Dung sai: atol = 1e-12.
    """
    x = np.r_[np.zeros(900), np.ones(80), np.full(20, 2.0)]
    edges = np.array([0.5, 1.5])

    before = np.bincount(np.digitize(x, edges), minlength=3) / len(x)
    assert before.min() < 0.05

    merged = sc.merge_rare_bins(edges, x, min_bin_frac=0.05)
    after = np.bincount(np.digitize(x, merged), minlength=len(merged) + 1) / len(x)
    assert after.min() >= 0.05 - 1e-12


def test_build_woe_table_drops_constant_feature() -> None:
    """Mục đích: kiểm tra biến hằng số bị loại khỏi ma trận WoE.

    Kỳ vọng: 'const' vẫn có trong spec.bins nhưng dropped và không nằm trong
    spec.features; transform chỉ trả về cột 'x'. Dung sai: atol = 0.
    """
    rng = np.random.default_rng(4)
    df = pd.DataFrame(
        {
            "const": np.ones(300),
            "x": rng.normal(size=300),
        }
    )
    y = np.where(rng.random(300) < sc.sigmoid(0.6 * df["x"]), 1, -1)
    spec, _ = sc.build_woe_table(df, y, ["const", "x"], verbose=False)

    assert spec.bins["const"].dropped is True
    assert "const" not in spec.features
    assert "x" in spec.features
    out = sc.transform_woe(df, spec)
    assert list(out.columns) == ["x"]


def test_select_three_customers_high_medium_low_order() -> None:
    """Mục đích: kiểm tra 3 khách hàng được chọn đúng thứ tự rủi ro.

    Kỳ vọng: PD(high) > PD(medium) > PD(low) và nhãn tương ứng.
    Dung sai: atol = 0 (so sánh chặt).
    """
    summary = pd.DataFrame(
        {
            "customer_id": np.arange(100),
            "pd": np.linspace(0.01, 0.99, 100),
            "total_score": np.linspace(800.0, 300.0, 100),
        }
    )
    chosen = sc.select_three_customers(summary)
    assert chosen["risk_band"].tolist() == ["high", "medium", "low"]
    assert chosen.loc[0, "pd"] > chosen.loc[1, "pd"] > chosen.loc[2, "pd"]


def test_score_from_pd_extremes_are_finite() -> None:
    """Mục đích: kiểm tra quy đổi điểm ở PD = 0 và PD = 1.

    Kỳ vọng: điểm hữu hạn nhờ kẹp PD vào [1e-12, 1-1e-12].
    Dung sai: kiểm tra hữu hạn tuyệt đối, atol = 0.
    """
    assert np.isfinite(sc.score_from_pd(0.0))
    assert np.isfinite(sc.score_from_pd(1.0))
    assert np.isfinite(sc.score_from_odds(1e-12))


# ---------------------------------------------------------------------------
# (d) Chống rò rỉ Test
# ---------------------------------------------------------------------------


def test_seed_reproducibility_and_split_ratio() -> None:
    """Mục đích: kiểm tra SEED cố định tái lập đúng phép chia 60/20/20.

    Kỳ vọng: cùng seed cho cùng tập Train; seed khác cho tập Train khác;
    tỉ lệ xấp xỉ 60/20/20. Dung sai: atol = 1 mẫu cho tỉ lệ.
    """
    rng = np.random.default_rng(5)
    n = 1000
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            sc.TARGET: (rng.random(n) < 0.3).astype(int),
        }
    )
    a = sc.split_train_val_test(df, seed=2027)
    b = sc.split_train_val_test(df, seed=2027)
    c = sc.split_train_val_test(df, seed=2028)

    assert np.array_equal(a[0]["x"].to_numpy(), b[0]["x"].to_numpy())
    assert not np.array_equal(a[0]["x"].to_numpy(), c[0]["x"].to_numpy())
    assert abs(len(a[0]) - 0.6 * n) <= 1
    assert abs(len(a[1]) - 0.2 * n) <= 1
    assert abs(len(a[2]) - 0.2 * n) <= 1


def test_binning_does_not_use_test() -> None:
    """Mục đích: kiểm tra ranh giới/WoE không phụ thuộc dữ liệu Test.

    Kỳ vọng: thay đổi/xáo trộn/nhân đôi Test không làm đổi edges và WoE;
    transform là hàm thuần theo từng dòng. Dung sai: atol = 0.
    """
    rng = np.random.default_rng(3)
    X_train = pd.DataFrame({"x": rng.normal(size=800)})
    y_train = np.where(rng.random(800) < sc.sigmoid(0.5 * X_train["x"]), 1, -1)
    X_test = pd.DataFrame({"x": rng.normal(size=200)})

    spec, _ = sc.build_woe_table(X_train, y_train, ["x"], verbose=False)
    edges_before = spec.bins["x"].edges.copy()
    woe_before = spec.bins["x"].woe.copy()

    # (1) Test bị biến đổi mạnh: edges/WoE vẫn phải giữ nguyên.
    X_test_modified = X_test.copy()
    X_test_modified["x"] = X_test_modified["x"] * 1e6 + 123.0
    _ = sc.transform_woe(X_test_modified, spec)
    assert np.array_equal(spec.bins["x"].edges, edges_before)
    assert np.array_equal(spec.bins["x"].woe, woe_before)

    # (2) Nhân đôi Test: nửa đầu phải cho WoE y hệt bản gốc.
    out_original = sc.transform_woe(X_test, spec).to_numpy()
    doubled = pd.concat([X_test, X_test], ignore_index=True)
    out_doubled = sc.transform_woe(doubled, spec).to_numpy()
    assert np.array_equal(out_doubled[: len(X_test)], out_original)


# ---------------------------------------------------------------------------
# Smoke test trên dữ liệu thật
# ---------------------------------------------------------------------------


def test_smoke_real_2000_auc_above_065() -> None:
    """Mục đích: smoke test 2.000 mẫu thật, thẻ điểm phải có AUC > 0.65.

    Kỳ vọng: AUC > 0.65 trên Test; AUC khớp sklearn (đối chiếu) atol = 1e-12;
    thời gian chạy < 30 giây; >= 8 biến được giữ và WoE đơn điệu.
    """
    path = ROOT / "default of credit card clients.xls"
    if not path.exists():
        pytest.skip("Không có file dữ liệu thật để chạy smoke test")

    t0 = time.perf_counter()
    df = sc.load_raw_dataframe(path)
    from sklearn.model_selection import train_test_split

    sub, _ = train_test_split(
        df,
        train_size=2000,
        stratify=df[sc.TARGET],
        random_state=2026,
    )
    X_tr, X_val, X_te, y_tr, y_val, y_te = sc.split_train_val_test(
        sub.reset_index(drop=True), group_g=1
    )

    spec, _ = sc.build_woe_table(X_tr, y_tr, verbose=False)
    assert len(spec.features) >= 8
    for name in spec.features:
        diff = np.diff(spec.bins[name].woe)
        assert np.all(diff >= -1e-12) or np.all(diff <= 1e-12), name

    Xw_tr = sc.transform_woe(X_tr, spec)
    Xw_te = sc.transform_woe(X_te, spec)
    model, kept, dropped = sc.fit_scorecard_model(
        Xw_tr,
        y_tr,
        spec.features,
        alpha=1e-4,
        epochs=1000,
        lr=0.5,
        backend="tv2",
        seed=2027,
        drop_positive_coef=True,
    )
    # Mọi hệ số phải <= 0 sau khi loại biến dương; không mất biến oan.
    assert np.all(np.asarray(model["w"], dtype=float) <= 1e-12)
    assert set(kept) | set(dropped) == set(spec.features)
    assert len(kept) >= 8

    pd_te = sc.predict_pd(Xw_te[kept], model)
    auc = sc.auc_score(y_te, pd_te)
    assert auc > 0.65

    from sklearn.metrics import roc_auc_score

    auc_sklearn = roc_auc_score((y_te == 1).astype(int), pd_te)
    assert auc == pytest.approx(auc_sklearn, abs=1e-12)

    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0
