import numpy as np
import pytest

from src.eval import metrics as m


def test_rrmse_field_hand_example():
    # sample 0: ref max|.| = 2, errors (1, 0) -> mse 0.5, / 4 = 0.125
    # sample 1: ref max|.| = 4 (negative entry counts), errors (0, 2) -> mse 2, / 16 = 0.125
    ref = np.array([[2.0, 1.0], [-4.0, 1.0]])
    pred = np.array([[1.0, 1.0], [-4.0, 3.0]])
    assert m.rrmse_field(ref, pred) == pytest.approx(np.sqrt(0.125))


def test_rrmse_field_is_per_sample_normalised():
    # mean over samples of ratios, not ratio of means
    ref = np.array([[1.0, 1.0], [10.0, 10.0]])
    pred = np.array([[2.0, 2.0], [10.0, 10.0]])  # sample 0: mse 1 / 1 = 1; sample 1: 0
    assert m.rrmse_field(ref, pred) == pytest.approx(np.sqrt(0.5))


def test_rrmse_scalar_hand_example():
    ref = np.array([2.0, 4.0])
    pred = np.array([1.0, 5.0])  # (1/2)^2 = 0.25, (1/4)^2 = 0.0625
    assert m.rrmse_scalar(ref, pred) == pytest.approx(np.sqrt((0.25 + 0.0625) / 2))


def test_perfect_prediction_is_zero():
    ref = np.random.default_rng(0).normal(size=(3, 5)) + 3
    assert m.rrmse_field(ref, ref) == 0.0
    assert m.rrmse_scalar(ref[:, 0], ref[:, 0]) == 0.0


def test_total_error_mmgp_leaderboard_row():
    # MMGP leaderboard: Density, Pressure, Temperature, Massflow, CR, Efficiency
    row = dict(zip(m.TOTAL_ERROR_KEYS, (0.0031, 0.003, 0.0008, 0.0005, 0.0005, 0.0005)))
    assert m.total_error(row) == pytest.approx(0.0014, abs=5e-5)
    assert round(m.total_error(row), 4) == 0.0014


def test_r2_and_pct_rmse_range():
    ref = np.array([0.0, 1.0, 2.0, 3.0])
    pred = np.array([0.0, 1.0, 2.0, 5.0])  # SS_res = 4, SS_tot = 5, RMSE = 1, range 3
    assert m.r2_score(ref, pred) == pytest.approx(1 - 4 / 5)
    assert m.pct_rmse_range(ref, pred) == pytest.approx(100 / 3)
    assert m.r2_score(ref, np.full(4, ref.mean())) == pytest.approx(0.0)


def test_density_from_ideal_gas():
    assert m.density_from(np.array([287.0 * 300.0]), np.array([300.0]))[0] == pytest.approx(1.0)


def test_evaluate_derives_density_and_total():
    rng = np.random.default_rng(1)
    T = 300 + rng.random((4, 6))
    P = 1e5 + 1e3 * rng.random((4, 6))
    ref_fields = {"Pressure": P, "Temperature": T, "Density": P / (287 * T)}
    s = 1 + rng.random((4, 3))
    out = m.evaluate(s, s, ref_fields, {"Pressure": P, "Temperature": T})
    assert out["total_error"] == pytest.approx(0.0, abs=1e-12)
    assert out["r2_Efficiency"] == pytest.approx(1.0)
    out = m.evaluate(s, s * 1.01, ref_fields, {"Pressure": P, "Temperature": T})
    # 3 of 6 terms are exactly 0.01 relative error, fields are exact
    assert out["total_error"] == pytest.approx(0.01 * 3 / 6)


def test_interval_coverage():
    ref = np.array([0.0, 1.0, 3.0, 10.0])
    assert m.interval_coverage(ref, np.zeros(4), np.ones(4)) == 0.5  # |x| <= 1.96 -> 0 and 1


def test_evaluate_scalars():
    ref = np.array([[1.0, 2.0, 4.0], [2.0, 4.0, 8.0]])
    out = m.evaluate_scalars(ref, ref * 1.1)
    for n in m.SCALAR_NAMES:
        assert out[f"rrmse_{n}"] == pytest.approx(0.1)
    assert out["scalar_mean_rrmse"] == pytest.approx(0.1)
    assert "total_error" not in out
