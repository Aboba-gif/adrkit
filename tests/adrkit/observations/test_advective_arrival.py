"""Контроль переноса узкого облака от источника к удалённому посту."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from adrkit.backends.whole_space import Transport, observation_matrix
from adrkit.observations.analytic import Quadrature, SensorSpec, SpatialSource, p1_response
from adrkit.sources import P1Basis
from adrkit.spaces import ArraySpace


def reference(lower, upper, intensity):
    # Приёмник в 500 м по ветру. Через 100 с центр облака совмещён с ним,
    # стандартное отклонение времени пролёта около 1 с.
    def integrand(lag):
        variance = 4.0 + 0.2 * lag
        distance = 500.0 - 5.0 * lag
        return intensity(lag) * np.exp(-(distance**2) / (2 * variance)) / (2 * np.pi * variance)

    points = [p for p in (80, 90, 95, 99, 100, 101, 105, 110, 120) if lower < p < upper]
    return quad(integrand, lower, upper, points=points, epsabs=1e-18, epsrel=1e-13)[0]


@pytest.mark.parametrize("order", [24, 48])
def test_hourly_constant_matches_reference_and_ten_second_partition(order):
    model = Transport(0.1, (3.0, 4.0), 0.0, 2.0)
    receiver = [[300.0, 400.0]]
    expected = reference(0.0, 3600.0, lambda lag: 1.0)
    assert_allclose(expected, 0.01628661467893325, rtol=2e-14, atol=0)
    for edges in ([0.0, 3600.0], np.arange(0.0, 3601.0, 10.0)):
        row = observation_matrix([3600.0], receiver, [0, 0], edges, model, order)
        assert_allclose(row.sum(), expected, rtol=2e-13, atol=0)


def test_partial_arrival_and_decay_after_the_source_stops():
    model = Transport(0.1, (5.0, 0.0), 0.0, 2.0)
    # Для первой строки ядро возрастает до конца доступной предыстории.
    # Для последней весь отклик приходится на убывающий хвост ядра.
    times = [94.0, 100.0, 3600.0]
    edges = [0.0, 3496.0]
    row = observation_matrix(times, [[500, 0]] * len(times), [0, 0], edges, model)
    expected = [reference(max(0.0, t - edges[-1]), t, lambda lag: 1.0) for t in times]
    assert_allclose(row[:, 0], expected, rtol=3e-11, atol=0)


def test_arrival_is_invariant_under_conversion_from_metres_seconds_to_km_hours():
    model = Transport(0.1, (5.0, 0.0), 0.03, 2.0)
    length_factor, time_scale = 0.001, 3600.0
    times = np.array([98.0, 3600.0])
    receivers = np.array([[500.0, 3.0], [500.0, 3.0]])
    edges = np.array([0.0, 3498.0, 3600.0])
    original = observation_matrix(times, receivers, [0, 0], edges, model)
    converted = observation_matrix(
        times / time_scale,
        length_factor * receivers,
        [0, 0],
        edges / time_scale,
        model.normalized(length_factor, time_scale),
    )
    assert_allclose(converted * length_factor**2 * time_scale, original, rtol=1e-12, atol=0)


def test_linear_source_assigns_the_arrival_to_the_correct_hat():
    basis = P1Basis([0.0, 3600.0], time_unit="s")
    response = p1_response(
        basis,
        SensorSpec([3600.0], [[500.0, 0.0]]),
        Transport(0.1, (5.0, 0.0), 0.0, 2.0),
        SpatialSource((0.0, 0.0)),
        quadrature=Quadrature(),
        coefficient_scale=1.0,
        domain=ArraySpace((2,), axes=("knot",), coordinates=(basis.knots,), units="q"),
        codomain=ArraySpace((1,), axes=("row",), coordinates=((0,),), units="c"),
    )
    expected = [
        reference(0, 3600.0, lambda lag: lag / 3600.0),
        reference(0, 3600.0, lambda lag: 1.0 - lag / 3600.0),
    ]
    assert_allclose(response.predict.matrix[0], expected, rtol=3e-13, atol=0)
    assert_allclose(response([1.0, 1.0]), sum(expected), rtol=2e-13, atol=0)
