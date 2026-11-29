"""Независимые адаптивные интегралы для гауссова отклика P1-источника."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.integrate import quad

from adrkit.backends.whole_space import (
    Transport,
    WholeSpacePredictor,
    gaussian_kernel,
    observation_matrix,
)
from adrkit.observations.analytic import SensorSpec, SpatialSource, Quadrature, p1_response
from adrkit.sources import P1Basis
from adrkit.spaces import ArraySpace


def spaces(basis, count):
    return dict(
        domain=ArraySpace(
            (basis.size,), axes=("coefficient",), coordinates=(basis.knots,), units="q"
        ),
        codomain=ArraySpace(
            (count,), axes=("observation",), coordinates=(tuple(range(count)),), units="c"
        ),
    )


def test_piecewise_constant_and_linear_bases_agree_for_constant_emission():
    knots = [-0.2, 0.5, 0.7, 2.0]
    basis = P1Basis(knots, time_unit="s")
    times = [0.3, 1.0, 80.0]
    receivers = [[0.1, -0.1], [0, 0], [-0.1, 0.2]]
    model = Transport(0.2, (0.3, -0.1), 0.1, 0.7)
    constant = observation_matrix(times, receivers, [0, 0], knots, model) @ np.ones(3)
    linear = p1_response(
        basis,
        SensorSpec(times, receivers),
        model,
        SpatialSource([0, 0]),
        quadrature=Quadrature(24),
        coefficient_scale=1,
        **spaces(basis, 3),
    )
    assert_allclose(linear.predict.predict(np.ones(4)), constant, rtol=3e-14, atol=0)


@pytest.mark.parametrize("order", [12, 24, 48])
def test_left_p1_hat_resolves_decay_at_the_far_end_of_a_long_cell(order):
    duration, rate, amplitude = 1e8, 1e9, 1e27
    basis = P1Basis([0, duration], time_unit="s")
    mapping = p1_response(
        basis,
        SensorSpec([duration], [[0, 0]]),
        Transport(0.5, (0, 0), rate, 1.0),
        SpatialSource([0, 0]),
        quadrature=Quadrature(order),
        coefficient_scale=1,
        **spaces(basis, 1),
    )
    # Use s = rate * lag so the decay scale is resolved independently of ADRKit.
    integral = quad(lambda s: s * np.exp(-s) / (1 + s / rate), 0, np.inf, epsabs=2e-14)[0]
    expected = amplitude / (2 * np.pi * duration * rate**2) * integral
    assert_allclose(mapping.predict.predict([amplitude, 0]), [expected], rtol=2e-13)


@pytest.mark.parametrize("order", [12, 24, 48])
@pytest.mark.parametrize(
    ("left", "right", "observed", "diffusion"),
    [(7e-12, 8e-12, 86400.0, 1e-6), (0, 1e-8, 1.7e9, 1e-15)],
)
def test_short_emission_at_late_sensor_preserves_p0_and_p1_unit_mass(
    order, left, right, observed, diffusion
):
    position = [0.0, 0.0]
    duration = right - left
    basis = P1Basis([left, right], time_unit="s")
    model = Transport(diffusion, (0, 0), 0, 1)
    response = observation_matrix([observed], [position], position, basis.knots, model, order)
    exact = np.log1p(2 * diffusion * duration / (1 + 2 * diffusion * (observed - right)))
    exact /= 4 * np.pi * diffusion * duration
    assert_allclose(response[0, 0] / duration, exact, rtol=2e-14)

    # Each endpoint hat is a separate unit-mass triangular source.
    for width in (None, 0.25):
        sensors = SensorSpec([observed], [position], windows=None if width is None else [width])
        matrix = p1_response(
            basis,
            sensors,
            model,
            SpatialSource(position),
            quadrature=Quadrature(order),
            coefficient_scale=1,
            **spaces(basis, 1),
        ).predict.matrix
        for index in (0, 1):

            def emission_response(z):
                lag = observed - (left + z * duration)
                variance = 1 + 2 * diffusion * lag
                if width is None:
                    kernel = 1 / (2 * np.pi * variance)
                else:
                    kernel = -np.log1p(-2 * diffusion * width / variance)
                    kernel /= 4 * np.pi * diffusion * width
                return 2 * (z if index else 1 - z) * kernel

            reference = quad(emission_response, 0, 1, epsabs=1e-14)[0]
            assert_allclose(matrix[0, index] * (2 / duration), reference, rtol=2e-14)


@pytest.mark.parametrize("window", [1e9, 2e9])
def test_long_observation_window_resolves_the_kernel_at_zero_lag(window):
    observed, duration = 1e9, 1e-8
    position = [0, 0]
    basis = P1Basis([0.0, duration], time_unit="s")
    model = Transport(1, (0, 0), 0, 1e-4)
    matrix = p1_response(
        basis,
        SensorSpec([observed], [position], windows=[window]),
        model,
        SpatialSource(position),
        quadrature=Quadrature(24),
        coefficient_scale=1,
        **spaces(basis, 1),
    ).predict.matrix
    # Integrate the collocated heat kernel in observation time first.
    reference = quad(
        lambda z: np.log1p(2 * (observed - z * duration) / model.footprint**2)
        / (4 * np.pi * window),
        0,
        1,
    )[0]
    assert_allclose(matrix.sum() / duration, reference, rtol=2e-14)


@pytest.mark.parametrize("windows", [None, [0.6, 1.5, 0.8, 0.4]])
def test_kernel_hat_quadrature_against_independent_integrals(windows):
    basis = P1Basis([0.0, 0.3, 1.2, 2.0], time_unit="s")
    times = [1.4, 0.4, 2.3, 0.0]
    receivers = [[0.2, -0.1], [0.0, 0.0], [-0.3, 0.2], [0.0, 0.0]]
    transport = Transport(0.15, (0.2, -0.1), 0.12, 0.7)
    sensor = SensorSpec(times, receivers, windows=windows)
    scale = 2.3
    caps = p1_response(
        basis,
        sensor,
        transport,
        SpatialSource([0.0, 0.0]),
        quadrature=Quadrature(24),
        coefficient_scale=scale,
        **spaces(basis, 4),
    )
    theta = np.array([0.4, -0.2, 0.6, 0.3])

    def reference_snapshot(time, receiver, coefficients):
        total = 0.0
        for j, (left, right) in enumerate(zip(basis.knots[:-1], basis.knots[1:])):
            if time <= left:
                continue

            def integrand(source_time):
                lag = time - source_time
                variance = 0.7**2 + 2 * 0.15 * lag
                radius = (receiver[0] - 0.2 * lag) ** 2 + (receiver[1] + 0.1 * lag) ** 2
                kernel = np.exp(-0.12 * lag - radius / (2 * variance)) / (2 * np.pi * variance)
                q = coefficients[j] + (coefficients[j + 1] - coefficients[j]) * (
                    source_time - left
                ) / (right - left)
                return kernel * q

            total += quad(integrand, left, min(time, right), epsabs=1e-13, epsrel=1e-13)[0]
        return total

    reference = []
    for i, (time, receiver) in enumerate(zip(times, receivers)):
        if windows is None:
            value = reference_snapshot(time, receiver, theta)
        else:
            lower = max(0.0, time - windows[i])
            breaks = [k for k in basis.knots if lower < k < time]
            value = (
                quad(
                    lambda t: reference_snapshot(t, receiver, theta),
                    lower,
                    time,
                    points=breaks,
                    epsabs=1e-13,
                    epsrel=1e-13,
                )[0]
                / windows[i]
            )
        reference.append(scale * value)
    prediction = caps.predict.predict(theta)
    assert_allclose(prediction, reference, rtol=5e-13, atol=5e-13)
    assert prediction[-1] == 0
    h, z = np.arange(4.0) - 0.4, np.arange(4.0) + 0.3
    matrix = caps.predict.matrix
    assert_allclose(caps.jvp.jvp(theta, h), matrix @ h, rtol=5e-13, atol=5e-13)
    assert_allclose(caps.vjp.vjp(theta, z), matrix.T @ z, rtol=5e-13, atol=5e-13)
    assert_allclose(caps.jvp.jvp(theta, h) @ z, h @ caps.vjp.vjp(theta, z), rtol=5e-13, atol=5e-13)
    matrix[:] = 0
    receivers[0][:] = [999, 999]
    assert_array_equal(caps.predict.predict(theta), prediction)


def test_whole_space_quadrature_converges_at_a_collocated_receiver():
    transport = Transport(diffusion=1.0, velocity=(0.0, 0.0), reaction=0.0, footprint=1.0)
    duration = 3600.0
    exact = np.log1p(2 * transport.diffusion * duration / transport.footprint**2) / (
        4 * np.pi * transport.diffusion
    )
    errors = []
    for order in (2, 4, 8, 24):
        matrix = observation_matrix([duration], [[0, 0]], [0, 0], [0, duration], transport, order)
        errors.append(abs(matrix.item() / exact - 1))
    assert all(new < old for old, new in zip(errors, errors[1:]))
    assert errors[-1] < 2e-14


@pytest.mark.parametrize("field", ["diffusion", "velocity", "reaction", "footprint"])
def test_transport_requires_all_physical_coefficients(field):
    data = dict(diffusion=1.0, velocity=(0.0, 0.0), reaction=0.0, footprint=1.0)
    data[field] = np.ma.array(data[field], mask=True)
    with pytest.raises(ValueError, match=field):
        Transport(**data)


@pytest.mark.parametrize("field", ["a", "time_scale"])
def test_transport_requires_defined_unit_scales(field):
    scales = dict(a=1.0, time_scale=1.0)
    scales[field] = np.ma.array(1.0, mask=True)
    with pytest.raises(ValueError, match=field):
        Transport(1.0, (0.0, 0.0), 0.0, 1.0).normalized(**scales)


@pytest.mark.parametrize("field", ["lag", "receiver", "source"])
def test_gaussian_kernel_rejects_hidden_coordinates_and_lags(field):
    data = dict(lag=[0.0], receiver=[1.0, 0.0], source=[0.0, 0.0])
    data[field] = np.ma.array(data[field], mask=True)
    with pytest.raises(ValueError, match="masked"):
        gaussian_kernel(**data, model=Transport(1.0, (0.0, 0.0), 0.0, 1.0))


@pytest.mark.parametrize("field", ["times", "receivers", "source", "edges", "order"])
def test_observation_matrix_rejects_missing_inputs(field):
    data = dict(times=[1.0], receivers=[[0.0, 0.0]], source=[0.0, 0.0], edges=[0.0, 1.0], order=24)
    data[field] = np.ma.array(data[field], mask=True)
    with pytest.raises(ValueError, match="masked|order"):
        observation_matrix(**data, model=Transport(1.0, (0.0, 0.0), 0.0, 1.0))


def test_p1_end_hats_constant_matches_p0_response_and_scale():
    basis = P1Basis([0.0, 0.3, 1.2, 2.0], time_unit="s")
    times = [2.0, 0.2, 1.2, 0.0]
    receivers = [[0.0, 0.0]] * 4
    transport = Transport(0.15, (0.2, -0.1), 0.12, 0.7)
    caps = p1_response(
        basis,
        SensorSpec(times, receivers),
        transport,
        SpatialSource((0.0, 0.0)),
        quadrature=Quadrature(),
        coefficient_scale=3.0,
        **spaces(basis, 4),
    )
    expected = observation_matrix(times, receivers, [0.0, 0.0], basis.knots, transport) @ np.ones(
        3
    )
    assert_allclose(caps.predict.predict(np.ones(4)), 3 * expected, rtol=5e-13, atol=5e-13)
    assert caps.predict.matrix[-2, -1] == 0  # Последняя базисная функция равна нулю до узла 1.2.
    assert caps.predict.matrix[0, -1] > 0  # Свободный последний конец сохраняется.
    domain = ArraySpace((3,), axes=("bin",), coordinates=((0, 1, 2),), units="q")
    predictor = WholeSpacePredictor(
        times, receivers, [0.0, 0.0], basis.knots, transport, domain=domain, codomain=caps.codomain
    )
    assert_array_equal(predictor.predict(np.ones(3)), expected)
    assert not hasattr(predictor, "states")
    with pytest.raises(ValueError):
        Transport(0.15, (0.2, -0.1), 0.12, 0.0)
