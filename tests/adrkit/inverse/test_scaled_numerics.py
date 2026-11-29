"""Регрессии масштабирования, допустимости и метрик обратной задачи."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import LinearConstraint

from adrkit.inverse.functionals import scalar_from_functions
from adrkit.inverse.misfit import (
    working_precision,
    QuadraticMisfit,
    SupportWhitening,
    covariance_metric,
    working_quadratic,
)
from adrkit.inverse.optimizers import solve_trust_constr
from adrkit.inverse.regularization import CoefficientMetric, QuadraticPenalty
from adrkit.inverse.sensitivity import matrix_spectrum
from adrkit.inverse.tikhonov import solve_positive_tikhonov
from adrkit.spaces import ArraySpace, MatrixMap


def space(n, dtype="float64"):
    return ArraySpace((n,), axes=("x",), coordinates=(tuple(range(n)),), units="1", dtype=dtype)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("linear_scale", [None, 1.0, 1e12, 1e-12])
def test_boundary_start_cannot_hide_feasible_descent(side, linear_scale):
    # g(0) = -side, so d=side is feasible and has directional derivative -1.
    domain = space(1)
    objective = scalar_from_functions(
        domain=domain, value=lambda x: 0.5 * (x[0] - side) ** 2, cotangent=lambda x: x - side
    )
    lb, ub = (0, np.inf) if side == 1 else (-np.inf, 0)
    constraints = (
        ()
        if linear_scale is None
        else LinearConstraint([[linear_scale]], lb, ub, keep_feasible=True)
    )
    bounds = [(lb, ub)] if linear_scale is None else None
    result = solve_trust_constr(objective, [0.0], bounds=bounds, constraints=constraints)
    if result.success:
        np.testing.assert_allclose(result.x, [side], atol=1e-4, rtol=0)
    else:
        assert "KKT" in result.message


@pytest.mark.filterwarnings("ignore:Singular Jacobian matrix:UserWarning")
def test_fixed_coordinate_and_redundant_bound_accept_a_valid_dual_certificate():
    objective = scalar_from_functions(
        domain=space(1), value=lambda x: 0.5 * (x[0] - 1.0) ** 2, cotangent=lambda x: x - 1.0
    )
    eq = LinearConstraint([[1.0]], 0.0, 0.0)
    result = solve_trust_constr(objective, [0.0], constraints=eq, bounds=[(0.0, None)])
    assert result.success
    assert result.x[0] == 0.0 and result.v[1][0] <= 0.0
    np.testing.assert_allclose(-1.0 + result.v[0] + result.v[1], [0.0], atol=1e-8, rtol=0)


@pytest.mark.parametrize("upper", [np.inf, 2.0])
@pytest.mark.parametrize("scale", [1.0, 1e12])
def test_near_boundary_has_an_inward_descent_direction(upper, scale):
    objective = scalar_from_functions(
        domain=space(1), value=lambda x: 0.5 * (x[0] - 1.0) ** 2, cotangent=lambda x: x - 1.0
    )
    constraint = LinearConstraint([[scale]], 0.0, scale * upper, keep_feasible=True)
    result = solve_trust_constr(objective, [1e-12], constraints=constraint)
    if result.success:
        np.testing.assert_allclose(result.x, [1.0], atol=1e-4)
    else:
        assert "KKT" in result.message


@pytest.mark.parametrize("scale", [1e-300, 1e-15, 1, 1e150])
def test_psd_penalty_is_invariant_under_reciprocal_scaling(scale):
    with pytest.raises(ValueError, match="semidefinite"):
        QuadraticPenalty([0.0], [[-scale]], 1 / scale)
    valid = QuadraticPenalty([0.0], [[scale]], 1 / scale)
    assert valid.value([2.0]) == pytest.approx(2.0)
    assert QuadraticPenalty([0.0], [[0.0]], 1 / scale).value([2.0]) == 0.0


def test_nearly_singular_metric_retains_the_input_determinant():
    original = np.array([[3.0, 11.0], [11.0, 40.33333333333335]])
    metric = CoefficientMetric(original, domain=space(2))
    covariance = covariance_metric(original, layout=space(2))
    for matrix in [metric.gram, covariance.covariance]:
        a, b, c, d = map(Fraction, matrix.flat)
        assert a * d - b * c > 0
        np.testing.assert_array_equal(matrix, original)
    original[0, 0] = 0
    assert metric.gram[0, 0] == covariance.covariance[0, 0] == 3.0


@pytest.mark.parametrize(
    ("prior", "alpha", "expected"), [(-1e155, 1e-20, 5e289), (-1e-170, 1e50, 5e-291)]
)
def test_tikhonov_external_norms_follow_the_physical_scale(prior, alpha, expected):
    result = solve_positive_tikhonov([[0.0]], [0.0], [1.0], [1.0], alpha, [prior])
    assert result.success and result.theta[0] == 0.0 and result.residual == 0.0
    assert result.penalty == pytest.approx(-prior, abs=0)
    assert result.objective == pytest.approx(expected, rel=2e-15, abs=0)


def test_large_finite_linear_problem_uses_the_representable_column_norm():
    result = solve_positive_tikhonov([[1e155]], [1e155], [1.0], [1.0], 1.0, [0.0])
    assert result.success
    assert result.theta[0] == 1.0
    assert result.residual == 0.0 and result.penalty == 1.0
    assert result.objective == 0.5


@pytest.mark.parametrize(
    ("dtype", "x", "normalization", "value", "grad"),
    [
        ("float16", 300.0, 1.0, 45000.0, 300.0),
        ("float64", 1e155, 1e300, 5e9, 1e-145),
        ("float64", 1e-170, 1e-300, 5e-41, 1e130),
    ],
)
def test_quadratic_value_and_derivative_share_the_same_normalization(
    dtype, x, normalization, value, grad
):
    cost = working_quadratic([0.0], [1.0], layout=space(1, dtype), normalization=normalization)
    assert cost.value([x]) == pytest.approx(value, rel=1e-14, abs=0)
    assert cost.cotangent([x])[0] == pytest.approx(grad, rel=1e-14, abs=0)


@pytest.mark.parametrize("hidden", [0.0, 100.0])
def test_custom_precision_cannot_silently_use_a_masked_entry(hidden):
    metric = SimpleNamespace(
        layout=space(2), apply_precision=lambda x: np.ma.array([x[0], hidden], mask=[False, True])
    )
    cost = QuadraticMisfit([0.0, 0.0], metric)
    for evaluate in (cost.value, cost.cotangent):
        with pytest.raises(ValueError, match="mask"):
            evaluate([1.0, 1.0])


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_whitening_support_holds_for_each_individual_column(order):
    whitening = SupportWhitening([[1.0], [0.0]], [1.0])
    matrix = np.diag([1e12, 1.0])[:, order]
    with pytest.raises(ValueError, match="outside"):
        whitening.whiten_matrix(matrix)
    with pytest.raises(ValueError, match="outside"):
        whitening.whiten(matrix)
    with pytest.raises(ValueError, match="outside"):
        whitening.whiten([0.0, 1.0])
    valid = np.array([[1e12, -2.0], [0.0, 0.0]])
    np.testing.assert_array_equal(
        whitening.whiten_matrix(valid), np.column_stack([whitening.whiten(col) for col in valid.T])
    )


def test_unrepresentable_weighted_spectrum_has_no_rank_certificate():
    with pytest.raises(ValueError, match="representable"):
        matrix_spectrum([[1e200]], [1.0], [1e-300])
    for sigma, gram in [([1e300], [1.0]), ([1.0], [1e300])]:
        with pytest.raises(ValueError, match="representable"):
            matrix_spectrum([[1e-200]], sigma, gram)
    result = matrix_spectrum([[1e150]], [1.0], [1e-300])
    assert result.rank == 1 and result.nullity == 0
    assert result.singular_values[0] == pytest.approx(1e300)


def test_dense_spectrum_uses_given_matrix_without_basis_matvecs(monkeypatch):
    def unexpected(*args):
        pytest.fail("The dense input already is the Jacobian")

    monkeypatch.setattr(MatrixMap, "jvp", unexpected)
    matrix = np.arange(64.0).reshape(2, 32)
    sigma = np.array([4.0, 9.0])
    gram = np.arange(1.0, 33.0)
    expected = np.linalg.svd(matrix / np.sqrt(sigma[:, None] * gram), compute_uv=False)
    result = matrix_spectrum(matrix, sigma, gram)
    np.testing.assert_allclose(result.singular_values, expected, rtol=1e-14)
    assert result.rank == 2 and result.nullity == 30


@pytest.mark.filterwarnings("ignore:delta_grad == 0.0:UserWarning")
@pytest.mark.parametrize("scale", [None, 1e-6, 1e6])
@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_linear_cost_stops_at_original_complementarity(scale, side):
    start = 1.0
    slope = side * 0.1 / start
    objective = scalar_from_functions(
        domain=space(1), value=lambda x: slope * x[0], cotangent=lambda x: np.array([slope])
    )
    lower, upper = (0, np.inf) if side > 0 else (-np.inf, 0)
    bounds = [(lower, upper)] if scale is None else None
    constraints = (
        () if scale is None else LinearConstraint([[scale]], lower, upper, keep_feasible=True)
    )
    # Explicitly start at the stationary point of the barrier with mu=.1.
    result = solve_trust_constr(
        objective,
        [side * start],
        bounds=bounds,
        constraints=constraints,
        options={"initial_barrier_parameter": 0.1},
    )
    assert result.success, result.message
    coordinate = result.x[0]
    action = 1.0 if scale is None else scale
    dual = result.v[0][0]
    assert result.nit > 1 and 0 <= slope * coordinate <= 1e-8
    assert result.kkt_tolerance == 1e-8
    assert result.complementarity == pytest.approx(abs(dual * action * coordinate), abs=0)
    assert abs(dual * action * coordinate) <= 1e-8
    assert abs(slope + dual * action) <= 1e-8


@pytest.mark.parametrize("start", [1.0, 10.0])
def test_no_success_at_barrier_minimum_when_iteration_budget_is_one(start):
    slope = 0.1 / start
    cost = scalar_from_functions(
        domain=space(1), value=lambda x: slope * x[0], cotangent=lambda x: np.array([slope])
    )
    result = solve_trust_constr(
        cost,
        [start],
        bounds=[(0.0, None)],
        options={"initial_barrier_parameter": 0.1, "maxiter": 1},
    )
    assert not result.success and result.nit == 1
    assert result.complementarity == pytest.approx(0.1)


def test_zero_penalty_at_opposite_extreme_endpoints():
    limit = np.finfo(float).max
    penalty = QuadraticPenalty([-limit], [[1.0]], 0.0)
    with np.errstate(over="raise", invalid="raise"):
        assert penalty.value([limit]) == 0.0
        np.testing.assert_array_equal(penalty.cotangent([limit]), [0.0])


@pytest.mark.parametrize("alpha", [0.0, 1e-300])
def test_scaled_quadratic_penalty_at_extreme_argument(alpha):
    cost = QuadraticPenalty([0.0], [[1.0]], alpha)
    assert cost.value([1e155]) == pytest.approx(5e9 if alpha else 0.0, abs=0, rel=3e-15)
    np.testing.assert_allclose(cost.cotangent([1e155]), [1e-145 if alpha else 0.0], atol=0)


def test_negative_diagonal_cannot_be_hidden_by_an_unrelated_large_coordinate():
    with pytest.raises(ValueError, match="negative diagonal"):
        QuadraticPenalty([0.0, 0.0], np.diag([1e14, -1.0]), 1.0)


@pytest.mark.parametrize(
    "x,gram,alpha,cost,derivative",
    [
        (1e200, 1e200, 1e-300, 5e299, 1e100),
        (1e-100, 1e-300, 1e300, 5e-201, 1e-100),
    ],
)
def test_penalty_scaling_preserves_the_action_before_applying_alpha(
    x, gram, alpha, cost, derivative
):
    penalty = QuadraticPenalty([0.0], [[gram]], alpha)
    assert penalty.value([x]) == pytest.approx(cost, rel=2e-15, abs=0)
    assert penalty.cotangent([x])[0] == pytest.approx(derivative, rel=2e-15, abs=0)


@pytest.mark.parametrize(
    "dtype,x,w,n,expected_value,gradient",
    [
        ("float64", 2.0**1000, 2.0**-1050, 2.0**-50, 2.0**999, 1.0),
        ("float16", 2.0**-16, 2.0**-10, 2.0**-10, 2.0**-33, 2.0**-16),
        ("float16", 128.0, 1024.0, 1024.0, 8192.0, 128.0),
    ],
)
def test_both_quadratic_outputs_use_final_scale(dtype, x, w, n, expected_value, gradient):
    layout = space(1, dtype)
    diagonal = working_quadratic([0.0], [w], layout=layout, normalization=n)
    external = QuadraticMisfit(
        [0.0], working_precision(lambda r: r * w, layout=layout), normalization=n
    )
    for cost in (diagonal, external):
        assert cost.value([x]) == expected_value
        assert cost.cotangent([x])[0] == gradient


@pytest.mark.parametrize("dense", [True, False])
def test_reciprocal_whitening_scales_preserve_all_singular_values(dense):
    amplitude = 2.0**-576
    matrix = amplitude * np.array([[4.0, 4.0], [1.0, -1.0]])
    unit = np.eye(2) if dense else np.ones(2)
    result = matrix_spectrum(matrix, (2.0**1000) * unit, (2.0**-1000) * unit)
    np.testing.assert_allclose(
        result.singular_values / amplitude, np.sqrt([32.0, 2.0]), rtol=2e-15
    )
    assert result.rank == 2 and result.condition == pytest.approx(4.0)
