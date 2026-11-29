"""Проверки физических входов и усреднения в заданном окне наблюдения."""

import numpy as np
import pytest
from scipy.integrate import quad

from adrkit.backends.whole_space import Transport
from adrkit.observations.analytic import Quadrature, SensorSpec, SpatialSource, p1_response
from adrkit.sources import P1Basis
from adrkit.spaces import ArraySpace


def response(knots, sensors, *, scale=1.0, model=None):
    basis = P1Basis(knots, time_unit="s")
    return p1_response(
        basis,
        sensors,
        Transport(1.0, (0.0, 0.0), 0.0, 1.0) if model is None else model,
        SpatialSource((0.0, 0.0)),
        quadrature=Quadrature(),
        coefficient_scale=scale,
        domain=ArraySpace((len(knots),), axes=("node",), coordinates=(tuple(knots),), units="q"),
        codomain=ArraySpace((1,), axes=("site",), coordinates=(("A",),), units="c"),
    )


@pytest.mark.parametrize("field", ["times", "receivers", "windows"])
@pytest.mark.parametrize("hidden", [1.0, 3.0])
def test_sensor_spec_requires_observed_physical_values(field, hidden):
    values = dict(times=[1.0], receivers=[[0.0, 0.0]], windows=[0.2])
    values[field] = np.ma.masked_array(np.full(np.shape(values[field]), hidden), mask=True)
    with pytest.raises(ValueError):
        SensorSpec(**values)


def test_source_position_and_intensity_scale_require_observed_values():
    with pytest.raises(ValueError):
        SpatialSource(np.ma.array([0.0, 0.0], mask=[False, True]))
    with pytest.raises(ValueError):
        response([0.0, 1.0], SensorSpec([1.0], [[0.0, 0.0]]), scale=np.ma.array(1.0, mask=True))


@pytest.mark.parametrize("epoch", [0.0, 1_700_000_000.0, -1_700_000_000.0])
@pytest.mark.parametrize("end,width", [(1.0, 1e-7), (0.25, 0.5), (1.5, 0.75)])
def test_p1_window_agrees_with_independent_average_after_epoch_shift(epoch, end, width):
    # При единичном источнике на [0, 1] интеграл двумерного ядра известен явно.
    def concentration(t):
        if t <= 0:
            return 0.0
        return (np.log1p(2 * t) - np.log1p(2 * max(0.0, t - 1))) / (4 * np.pi)

    breaks = [(end - t) / width for t in [0.0, 1.0] if end - width < t < end]
    expected = quad(lambda x: concentration(end - width * x), 0.0, 1.0, points=breaks)[0]
    sensors = SensorSpec([epoch + end], [[0.0, 0.0]], windows=[width])
    actual = response([epoch, epoch + 1.0], sensors)([1.0, 1.0]).item()
    assert actual == pytest.approx(expected, rel=2e-12)


def test_short_pulse_crossing_a_distant_receiver_inside_a_long_observation_window():
    # Один треугольный импульс длится 2 с. Вклад в часовое среднее
    # вычисляем в исходном порядке: интеграл ядра для каждого времени эмиссии.
    def measured_kernel(lag):
        variance = 4.0 + 0.2 * lag
        return np.exp(-0.5 * (500 - 5 * lag) ** 2 / variance) / (2 * np.pi * variance)

    def integrated_response(source_time):
        kernel_area = quad(
            measured_kernel, 0, 3600 - source_time, points=[80, 100, 120], epsabs=1e-13
        )[0]
        return (1 - abs(source_time - 1)) * kernel_area

    reference = quad(integrated_response, 0, 2, points=[1])[0] / 3600
    sensors = SensorSpec([3600], [[500, 0]], windows=[3600])
    matrix = response([0, 1, 2], sensors, model=Transport(0.1, (5, 0), 0, 2))
    assert matrix([0.0, 1.0, 0.0]).item() == pytest.approx(reference, rel=2e-12, abs=1e-17)
