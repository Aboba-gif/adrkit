"""Независимые интегралы полной H¹-нормы, ненулевые центры и различие ковектора с представителем Рисса."""

import numpy as np
import pytest

from adrkit.contracts import ScalarCapabilities
from adrkit.inverse.misfit import working_quadratic
from adrkit.inverse.objectives import make_objective
from adrkit.inverse.regularization import CoefficientMetric, build_penalty
from adrkit.sources import P1Basis, matrix_source_map
from adrkit.spaces import ArraySpace


def space():
    return ArraySpace((3,), axes=("coefficient",), coordinates=((0.0, 0.5, 2.0),), units="kg/s")


def test_diagonal_coefficient_metric_actions_avoid_dense_storage(monkeypatch):
    domain = ArraySpace(
        (16, 32), axes=("x", "y"), coordinates=(tuple(range(16)), tuple(range(32))), units="1"
    )
    weights = np.linspace(0.2, 3.0, domain.size)
    point = np.arange(domain.size, dtype=float).reshape(domain.shape)
    expected = weights.reshape(domain.shape) * point
    dense = np.diag(weights)

    def forbid_dense_diagonal(*args, **kwargs):
        pytest.fail("Metric construction and actions must keep diagonal weights compact")

    with monkeypatch.context() as patch:
        patch.setattr(np, "diag", forbid_dense_diagonal)
        metric = CoefficientMetric(weights, domain=domain)
        weights[:] = 1.0
        np.testing.assert_allclose(metric.apply(point), expected)
        np.testing.assert_allclose(metric.solve(expected), point)

    gram, root = metric.gram, metric.root
    np.testing.assert_array_equal(gram, dense)
    np.testing.assert_array_equal(root, np.sqrt(dense))
    gram[:] = root[:] = 0.0
    np.testing.assert_allclose(metric.apply(point), expected)


@pytest.mark.parametrize("kind,tau", [("l2", 0.0), ("h1", 0.7)])
def test_nonzero_prior_exact_affine_integrals(kind, tau):
    r"""Проверить штраф относительно ненулевого центра по независимым интегралам.

    Notes
    -----
    Для разности с центром :math:`d(t)=1+2t` на интервале от 0 до 2
    интегралы значений и производной равны

    .. math::

        \int_0^2 d(t)^2\,dt=\frac{62}{3},\qquad
        \int_0^2 d'(t)^2\,dt=8.
    """
    domain = space()
    prior = np.array([0.3, -0.2, 0.8])
    p = build_penalty(
        kind, P1Basis([0, 0.5, 2], time_unit="s"), prior, 0.4, tau=tau, domain=domain
    )
    x = prior + np.array([1.0, 2.0, 5.0])
    np.testing.assert_allclose(p.value.value(x), 0.2 * (62 / 3 + tau * tau * 8), rtol=1e-14)
    np.testing.assert_array_equal(p.cotangent.cotangent(prior), np.zeros(3))
    # Постоянная разность отличает полную норму от одного штрафа на производную.
    np.testing.assert_allclose(p.value.value(prior + 1), 0.4, rtol=1e-14)


class QuarticPenalty:
    r"""Четвертичный штраф относительно заданного центра.

    Parameters
    ----------
    prior : ndarray of shape (n,)
        Центр штрафа в форме вектора коэффициентов; значения копируются.

    Notes
    -----
    Для центра :math:`c` вычисляются

    .. math::

        R(x)=0.075\sum_i(x_i-c_i)^4,\qquad
        (dR(x))_i=0.3(x_i-c_i)^3.
    """

    def __init__(self, prior):
        self.prior = prior.copy()

    def value(self, x):
        return 0.075 * float(np.sum((x - self.prior) ** 4))

    def cotangent(self, x):
        return 0.3 * (x - self.prior) ** 3


def test_external_penalty_weighted_objective_taylor_and_riesz():
    domain = space()
    A = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0], [2.0, 0.0, 1.0]])
    mapping = matrix_source_map(A, scale=1.7, domain=domain, codomain=domain)
    target, weights = np.array([0.2, -0.5, 0.7]), np.array([0.4, 2.0, 3.0])
    misfit = working_quadratic(target, weights, layout=domain, normalization=5.0)
    prior = np.array([0.1, 0.2, -0.3])
    external = QuarticPenalty(prior)
    objective = make_objective(
        mapping, None, misfit, ScalarCapabilities(external, domain, external)
    )
    x, h = np.array([0.6, -0.4, 0.9]), np.array([0.2, 0.3, -0.1])
    residual = 1.7 * A @ x - target
    expected = 1.7 * A.T @ (weights * residual) / 5 + 0.3 * (x - prior) ** 3
    g = objective.cotangent.cotangent(x)
    np.testing.assert_allclose(g, expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        objective.value.value(x),
        0.5 * (weights * residual) @ residual / 5 + 0.075 * np.sum((x - prior) ** 4),
        rtol=1e-14,
    )
    errors = [
        abs(objective.value.value(x + e * h) - objective.value.value(x) - e * (g @ h))
        for e in (0.02, 0.01, 0.005)
    ]
    assert all(3.9 < a / b < 4.1 for a, b in zip(errors, errors[1:]))
    G = np.array([[2.0, 0.3, 0.0], [0.3, 3.0, 0.2], [0.0, 0.2, 4.0]])
    metric = CoefficientMetric(G, domain=domain)
    riesz = metric.solve(g)
    np.testing.assert_allclose(h @ G @ riesz, h @ g, rtol=1e-14)
    assert not np.allclose(riesz, g)
