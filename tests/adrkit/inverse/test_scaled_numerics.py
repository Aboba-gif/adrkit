"""Регрессии масштабирования, допустимости и метрик обратной задачи."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import LinearConstraint

from adrkit.inverse.functionals import scalar_from_functions
from adrkit.inverse.misfit import (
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
