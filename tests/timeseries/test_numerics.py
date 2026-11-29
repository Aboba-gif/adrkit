"""Статусы оптимизации, состояния Калмана и параметры численных ядер."""

from types import SimpleNamespace
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest

from timeseries import numerics
from timeseries.numerics import HGBFiller, KalmanDLM, SoftImpute, fill_linear, fill_pchip


@pytest.mark.parametrize("sign", [-1, 1])
def test_linear_interpolation_spans_extreme_opposite_values(sign):
    limit = 1e308
    with np.errstate(over="raise", invalid="raise"):
        filled, _ = fill_linear(
            sign * np.array([np.nan, -limit, np.nan, np.nan, np.nan, limit, np.nan])
        )
    np.testing.assert_allclose(
        filled / limit, sign * np.array([-1, -1, -0.5, 0, 0.5, 1, 1]), rtol=2e-16
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_pchip_opposite_extremes_have_zero_midpoint(sign):
    observed = sign * np.array([-1e308, np.nan, 1e308])
    filled, _ = fill_pchip(observed)
    np.testing.assert_array_equal(filled, [observed[0], 0.0, observed[-1]])


@pytest.mark.parametrize("exponent", [1019, -1064])
@pytest.mark.parametrize("sign", [-1, 1])
def test_pchip_hermite_segment_and_both_end_slopes_at_extreme_scales(exponent, sign):
    # At knots x=1,3,5 with ordinates 0,1,3 the PCHIP slopes are
    # 1/4, 2/3 and 5/4. Evaluate their Hermite cubics at integer x=0..6.
    ordinates = np.array([np.nan, 0, np.nan, 1, np.nan, 3, np.nan])
    exact = np.array([-1 / 16, 0, 19 / 48, 1, 89 / 48, 3, 69 / 16])
    filled, _ = fill_pchip(np.ldexp(sign * ordinates, exponent))
    np.testing.assert_array_max_ulp(filled, np.ldexp(sign * exact, exponent), maxulp=8)


@pytest.mark.parametrize("level", [0.0, np.finfo(float).max, -np.nextafter(0.0, 1.0)])
def test_pchip_constant_preserves_level_including_extrapolation(level):
    filled, _ = fill_pchip([np.nan, level, np.nan, level, np.nan])
    np.testing.assert_array_equal(filled, np.full(5, level))


def test_pchip_rejects_ranges_where_scaling_would_remove_a_knot():
    with pytest.raises(FloatingPointError, match="scaling"):
        fill_pchip([1e308, np.nan, 5e-324, -1e308])


@pytest.mark.parametrize("interpolate", [fill_linear, fill_pchip])
def test_interpolation_rejects_two_dimensional_data_even_without_gaps(interpolate):
    with pytest.raises(ValueError, match="one-dimensional"):
        interpolate(np.ones((2, 3)))


@pytest.mark.parametrize("mode", ["tail", "head", "smooth"])
def test_kalman_large_variances_have_finite_scale_equivariant_sd(mode):
    y = np.array([0.0, np.nan, np.nan])
    if mode == "head":
        y = y[::-1]

    def solve(scale):
        params = np.array(
            [np.log(scale), np.log(scale), np.log(scale), np.arctanh(0.8), np.log(scale)]
        )
        m = KalmanDLM(period=24, harmonics=0, theta=params, initial_variance=1.6 * scale)
        with np.errstate(over="raise", invalid="raise"):
            return (m.smooth(y) if mode == "smooth" else m.filter_only(y, mode=mode))[1]

    expected = solve(1.0)
    actual = solve(1e308) / 1e154
    np.testing.assert_allclose(actual, expected, rtol=4e-14)
    if mode != "smooth":
        # Before seeing any observation, variance is P0(1+phi²)+q_level+q_ar+r.
        assert actual[-1 if mode == "head" else 0] == pytest.approx(
            np.sqrt(1.6 * (1 + 0.8**2) + 3), rel=4e-14
        )


@pytest.mark.parametrize("previous", [None, np.array([-2.0, -3.0, -4.0, 0.2, -1.0])])
def test_unsuccessful_fit_keeps_previous_parameters_and_does_not_retry(monkeypatch, previous):
    calls = []

    def minimize(objective, x0, *, method, options):
        calls.append((x0.copy(), method, options.copy()))
        return SimpleNamespace(
            success=False, status=1, message="iteration limit", x=np.ones(5), fun=1.0
        )

    monkeypatch.setattr(numerics.optimize, "minimize", minimize)
    model = KalmanDLM(period=8, harmonics=1, theta=previous)
    x0 = np.array([-1.0, -2.0, -3.0, 0.4, -0.5])
    before = None if previous is None else previous.copy()
    with pytest.raises(RuntimeError, match=r"status 1.*iteration limit"):
        model.fit(np.array([1.0, 2.0, np.nan, 4.0]), x0=x0, maxiter=7)
    assert model.theta is previous
    if previous is not None:
        np.testing.assert_array_equal(previous, before)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], x0)
    assert calls[0][1:] == ("L-BFGS-B", {"maxiter": 7})


def test_successful_fit_owns_optimizer_coefficients_and_returns_model(monkeypatch):
    coefficients = np.array([-1.0, -2.0, -3.0, 0.4, -0.5])
    expected = coefficients.copy()
    calls = []

    def minimize(objective, x0, *, method, options):
        calls.append((method, options.copy()))
        return SimpleNamespace(
            success=True, status=0, message="converged", x=coefficients, fun=2.0
        )

    monkeypatch.setattr(numerics.optimize, "minimize", minimize)
    model = KalmanDLM(period=8, harmonics=1)
    returned = model.fit(np.array([1.0, 2.0, np.nan, 4.0]), x0=expected.copy(), maxiter=9)
    assert returned is model
    assert calls == [("L-BFGS-B", {"maxiter": 9})]
    coefficients[:] = 123.0
    np.testing.assert_array_equal(model.theta, expected)


@pytest.mark.parametrize(
    "coefficients, objective",
    [
        (np.zeros(4), 1.0),
        (np.zeros((5, 1)), 1.0),
        (np.array([0.0, 0.0, np.nan, 0.0, 0.0]), 1.0),
        (np.array([0.0, 0.0, np.inf, 0.0, 0.0]), 1.0),
        (np.zeros(5, dtype=complex), 1.0),
        (np.zeros(5), np.nan),
        (np.zeros(5), np.inf),
        (np.zeros(5), np.array([1.0])),
        (np.ma.array(np.zeros(5), mask=[False] * 4 + [True]), 1.0),
        (np.zeros(5), np.ma.array(1.0, mask=True)),
    ],
)
def test_unusable_successful_result_cannot_replace_previous_theta(
    monkeypatch, coefficients, objective
):
    calls = []

    def minimize(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            success=True, status=0, message="converged", x=coefficients, fun=objective
        )

    monkeypatch.setattr(numerics.optimize, "minimize", minimize)
    previous = np.array([-1.0, -2.0, -3.0, 0.4, -0.5])
    before = previous.copy()
    model = KalmanDLM(period=8, harmonics=1, theta=previous)
    with pytest.raises(RuntimeError, match="usable solution"):
        model.fit(np.array([1.0, 2.0, np.nan, 4.0]), x0=before.copy())
    assert len(calls) == 1
    assert model.theta is previous
    np.testing.assert_array_equal(previous, before)


def test_likelihood_without_storage_matches_and_preserves_existing_histories():
    y = np.array([2.0, np.nan, -1.0, 4.0, np.nan, 3.0])
    theta = np.array([-1.0, -2.0, -3.0, 0.4, -0.5])
    model = KalmanDLM(period=8, harmonics=1)
    names = ("_at", "_predicted_roots", "_af", "_filtered_roots")
    without_storage = model._filter(y, theta, store=False)
    assert all(not hasattr(model, name) for name in names)
    with_storage = model._filter(y, theta, store=True)
    assert without_storage == with_storage
    histories = {name: getattr(model, name) for name in names}
    saved = {name: values.copy() for name, values in histories.items()}
    model._filter(np.array([10.0, 9.0, np.nan]), theta, store=False)
    for name, values in histories.items():
        assert getattr(model, name) is values
        np.testing.assert_array_equal(values, saved[name])


def test_default_initial_variance_matches_explicit_ten_exactly():
    y = np.array([2.0, np.nan, -1.0, 4.0])
    theta = np.array([-1.0, -2.0, -3.0, 0.4, -0.5])
    default = KalmanDLM(period=8, harmonics=1)
    explicit = KalmanDLM(period=8, harmonics=1, initial_variance=10.0)
    assert default._filter(y, theta) == explicit._filter(y, theta)
    for name in ("_at", "_predicted_roots", "_af", "_filtered_roots"):
        np.testing.assert_array_equal(getattr(default, name), getattr(explicit, name))


@pytest.mark.parametrize("variance", [0.5, 2.0])
def test_selected_initial_variance_changes_first_prediction_covariance(variance):
    model = KalmanDLM(period=4, harmonics=1, initial_variance=variance)
    model._filter(np.array([2.0, np.nan, -1.0]), np.zeros(5))
    # Уровень и сезонные вращения сохраняют начальную дисперсию.
    # Нулевой коэффициент AR-компоненты устраняет её начальный вклад;
    # дисперсия каждого возмущения процесса здесь равна единице.
    expected = np.diag([variance + 1.0, variance + 1.0, variance + 1.0, 1.0])
    root = model._predicted_roots[0]
    np.testing.assert_allclose(root @ root.T, expected, rtol=5e-16, atol=1e-16)


@pytest.mark.parametrize("variance", [0.0, -0.5, np.nan, np.inf, True, 1j, "10"])
def test_invalid_initial_variance_is_rejected_at_construction(variance):
    with pytest.raises(ValueError, match="initial_variance"):
        KalmanDLM(period=8, harmonics=1, initial_variance=variance)


def test_two_step_forecast_keeps_posterior_uncertainty_below_prior_roundoff():
    q = 1e-16
    theta = np.array([np.log(q), np.log(q), np.log(q), 0.0, np.log(q)])
    model = KalmanDLM(period=24, harmonics=0, theta=theta)
    _, sd = model.filter_only(np.array([1.0, np.nan]))
    posterior_level_variance = 2 * q * (10.0 + q) / (10.0 + 3 * q)
    np.testing.assert_allclose(
        sd[1], np.sqrt(posterior_level_variance + 3 * q), rtol=2e-14, atol=0
    )


def test_filter_and_smoother_match_conditioned_joint_covariance_with_tiny_noise():
    # Независимая проверка через совместную ковариацию девяти значений сигнала.
    y = np.array([1.0, 2.0, -1.0, 0.5, 0.0, np.nan, -2.0, 0.5, np.nan])
    theta = np.array([np.log(1e-16)] * 3 + [0.0, np.log(1e-16)])
    model = KalmanDLM(period=24, harmonics=1, theta=theta)
    T, Z, Q, R = model._build(theta)
    _, predicted = model.filter_only(y)
    _, smoothed = model.smooth(y)
    with localcontext() as context:
        context.prec = 80
        decimal = np.vectorize(Decimal.from_float, otypes=[object])
        T, Z, Q, R = decimal(T), decimal(Z), decimal(Q), Decimal.from_float(R)
        state_cov = decimal(np.eye(len(Z)) * model.initial_variance)
        signal_cov = np.empty((len(y), len(y)), dtype=object)
        for i in range(len(y)):
            state_cov = T @ state_cov @ T.T + Q
            cross = state_cov @ Z
            for j in range(i, len(y)):
                signal_cov[i, j] = signal_cov[j, i] = Z @ cross
                cross = T @ cross
        expected = []
        for i, observed in enumerate(np.isfinite(y)):
            variance = signal_cov[i, i] + R
            expected.append(float(variance.sqrt()))
            if observed:
                column = signal_cov[:, i]
                signal_cov -= np.outer(column, column) / variance
        posterior = [float((v + R).sqrt()) for v in signal_cov.diagonal()]
    np.testing.assert_allclose(predicted, expected, rtol=1e-7, atol=0)
    np.testing.assert_allclose(smoothed, posterior, rtol=1e-7, atol=0)


@pytest.mark.parametrize("covs,calendar", [(["lag1"], []), ([], ["lead2"]), (["x"], ["x"])])
def test_hgb_kernel_rejects_overlapping_external_features(covs, calendar):
    model = HGBFiller(lags=[1], leads=[2], covs=covs, calendar=calendar)
    x = pd.DataFrame({name: [1, 2, 3] for name in covs + calendar})
    with pytest.raises(ValueError, match="feature columns overlap"):
        model.fit(np.array([1.0, 0.0, 3.0]), x)


def test_masked_kalman_parameters_are_rejected_by_direct_kernel():
    missing = np.ma.array(np.zeros(5), mask=[False] * 4 + [True])
    with pytest.raises(ValueError, match="theta"):
        KalmanDLM(period=8, theta=missing)
    with pytest.raises(ValueError, match="x0"):
        KalmanDLM(period=8).fit(np.arange(8.0), x0=missing)


@pytest.mark.parametrize(
    "function, arguments",
    [
        (fill_linear, (np.array([1.0, np.nan, 3.0]),)),
        (fill_pchip, (np.array([1.0, np.nan, 3.0]),)),
        (KalmanDLM(period=8, harmonics=1).smooth, (np.array([1.0, np.nan, 3.0]),)),
        (KalmanDLM(period=8, harmonics=1).filter_only, (np.array([1.0, np.nan, 3.0]),)),
        (SoftImpute(cycle_length=3).fill, (np.array([1.0, np.nan, 3.0]),)),
        (HGBFiller([], [], [], []).fill, (np.array([1.0, np.nan, 3.0]), None)),
    ],
    ids=["linear", "pchip", "smooth", "filter_only", "soft_impute", "hgb"],
)
def test_numerical_functions_reject_unknown_keywords(function, arguments):
    with pytest.raises(TypeError, match="unknown_option"):
        function(*arguments, unknown_option=True)


@pytest.mark.parametrize("mode", ["unknown", "interior", None])
def test_unknown_filter_mode_is_rejected_before_filter(monkeypatch, mode):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid mode must not execute the filter")

    monkeypatch.setattr(KalmanDLM, "_filter", forbidden)
    model = KalmanDLM(period=8, harmonics=1, theta=np.zeros(5))
    with pytest.raises(ValueError, match="head.*tail"):
        model.filter_only(np.array([1.0, np.nan, 3.0]), mode=mode)


def test_arbitrary_cycle_length_preserves_order_and_pads_incomplete_cycle():
    y = np.arange(12, dtype=float)
    y[2] = np.nan
    original = y.copy()
    model = SoftImpute(cycle_length=5, lam=100.0, rank_max=2, max_iter=2, tol=0.0)
    matrix = model._to_matrix(y)
    np.testing.assert_array_equal(
        matrix,
        np.array(
            [
                [0.0, 1.0, np.nan, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0, 9.0],
                [10.0, 11.0, np.nan, np.nan, np.nan],
            ]
        ),
    )
    matrix[0, 0] = 999.0
    np.testing.assert_array_equal(y, original)
    filled, uncertainty = model.fill(y)
    expected = original.copy()
    expected[2] = 0.0  # Порог lam превышает все сингулярные числа этой матрицы.
    np.testing.assert_array_equal(filled, expected)
    np.testing.assert_array_equal(y, original)
    assert uncertainty is None
