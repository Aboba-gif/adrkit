"""Source mass and interval endpoints on short and shifted clocks."""

import numpy as np
import pytest

from adrkit.loads import DisclosedHistory, IntervalAverageLoad, disclose_history
from adrkit.sources import P1Basis, h1_gram, hat_matrix


def load_at(origin, horizon, times, *, history=lambda a, b: 0.0):
    return IntervalAverageLoad(
        P1Basis([origin, origin + horizon], time_unit="s"),
        times,
        origin=origin,
        q_reference=1.0,
        history_initial=0.0,
        history_integral=history,
        source_unit="kg/s",
    )


@pytest.mark.parametrize("dtype", [float, np.int32, np.int64, np.float32])
def test_h1_integral_for_linear_profile(dtype):
    length = 50000
    direction = np.array([1.0, -1.0])
    energy = direction @ h1_gram([0, length], dtype(length)) @ direction
    assert energy == pytest.approx(length / 3 + 4 * length)


def test_hat_matrix_without_dense_knot_identity(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a dense knot identity is unnecessary for P1 evaluation")

    monkeypatch.setattr(np, "eye", forbidden)
    knots = np.arange(2048)
    result = hat_matrix([-1, 511.25, 2048], knots)
    np.testing.assert_array_equal(np.nonzero(result)[1], [0, 511, 512, 2047])
    np.testing.assert_array_equal(result[result != 0], [1, 0.75, 0.25, 1])


@pytest.mark.parametrize("origin", [0.0, 1.7e9])
def test_interval_mean_on_shifted_clock(origin):
    ulp = np.spacing(1.7e9)
    times = ulp * np.array([0, 1.4, 3, 4.4, 6])
    load = load_at(origin, 6 * ulp, times)
    np.testing.assert_allclose(load.predict([1, 1])[1:], 1, atol=1e-15, rtol=0)
    np.testing.assert_allclose(load.predict([0, 1])[1:], (times[1:] + times[:-1]) / (12 * ulp))


@pytest.mark.parametrize("origin", [0.0, 2.0**30])
def test_half_horizon_is_rejected_at_either_origin(origin):
    with pytest.raises(ValueError, match="horizon"):
        load_at(origin, 2.0**-17, [0, 2.0**-18])


def test_disclosed_interval_orientation_and_horizon_precede_inexact_matching():
    history = DisclosedHistory(((0, 5e-13),), (1.0,), 0.0, 5e-13)
    assert history.integral(0, 5e-13) == 1
    assert history.integral(2e-13, 2e-13) == 0
    for a, b in [(4e-13, 1e-13), (6e-13, 7e-13)]:
        with pytest.raises(ValueError):
            history.integral(a, b)
    with pytest.raises(ValueError):
        DisclosedHistory(((0, 6e-13),), (1.0,), 0.0, 5e-13)


def test_masked_history_integral_is_rejected_before_scaling():
    with pytest.raises(ValueError, match="masked"):
        IntervalAverageLoad(
            P1Basis([1, 2], time_unit="s"),
            [0, 1, 2],
            origin=0,
            q_reference=1,
            history_initial=0,
            history_integral=lambda a, b: np.ma.masked,
            source_unit="kg/s",
        )


def test_history_smaller_than_one_physical_clock_tick_is_reported():
    from types import SimpleNamespace

    origin = 2.0**30
    source = SimpleNamespace(value=lambda t: 1, integral=lambda a, b: b - a)
    times = [0.0, np.spacing(origin) / 4, 1.0]
    with pytest.raises(ValueError, match="unresolved"):
        disclose_history(source, times, origin, end=origin + 1)
