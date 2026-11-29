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


def test_p1_cell_wider_than_max_float_matches_its_affine_reference():
    radius = 1e308
    knots = [-radius, radius]
    sample = np.array([-1, -0.5, 0, 0.5, 1]) * radius
    expected = np.column_stack(((1 - sample / radius) / 2, (1 + sample / radius) / 2))
    basis = P1Basis(knots, time_unit="s")
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_array_equal(hat_matrix(sample, knots), expected)
        np.testing.assert_array_equal(basis.values(sample), expected)
        np.testing.assert_allclose(basis.derivatives([0]) * radius, [[-0.5, 0.5]])
        np.testing.assert_allclose(basis.integrals(*knots) / radius, [1, 1])
        mass = np.array([[2.0, 1.0], [1.0, 2.0]]) / 3
        np.testing.assert_allclose(basis.gram(*knots) / radius, mass)
        np.testing.assert_allclose(h1_gram(knots, 0) / radius, mass)


@pytest.mark.parametrize("origin", [0.0, 1.7e9])
def test_decimal_horizon_preserves_the_solver_endpoint(origin):
    load = load_at(origin, 1.1, [0, 0.55, 1.1])
    np.testing.assert_allclose(load.predict([1, 1])[1:], [1, 1], rtol=0, atol=1e-15)
    np.testing.assert_allclose(load.predict([0, 1])[1:], [0.25, 0.75])


def test_disjoint_interval_cannot_borrow_history_within_absolute_tolerance():
    history = DisclosedHistory(((0.0, 5e-13),), (1.0,), 0.0, 5e-13)
    with pytest.raises(ValueError, match="Unregistered"):
        history.integral(-3e-13, -2e-13)


def test_gram_keeps_representable_energy_near_a_wide_cell_endpoint():
    basis = P1Basis([0, 1e308], time_unit="s")
    result = basis.gram(0.0, 1e140)
    # Integral of (t / 1e308)^2 from 0 to 1e140.
    assert result[1, 1] == pytest.approx(1e-196 / 3, rel=1e-14, abs=0)


def test_constant_load_on_three_subnormal_time_ticks():
    tick = float(np.nextafter(0.0, 1.0))
    load = load_at(0.0, 3 * tick, [0.0, 3 * tick])
    np.testing.assert_array_equal(load.averages[1], [0.5, 0.5])
    assert load.predict([1.0, 1.0])[1] == 1.0


def test_basis_means_allow_partial_coverage_and_require_positive_duration():
    basis = P1Basis([0, 1, 2], time_unit="s")
    np.testing.assert_allclose(
        basis.averages([-1, 0, 2], [1, 2, 3]), [[0.25, 0.25, 0], [0.25, 0.5, 0.25], [0, 0, 0]]
    )
    with pytest.raises(ValueError, match="positive"):
        basis.averages(1, 1)


@pytest.mark.parametrize("ticks", [2, 4])
def test_local_mass_diagonal_rounds_only_once(ticks):
    tick = float(np.nextafter(0.0, 1.0))
    mass = h1_gram([0.0, ticks * tick], 0.0)
    np.testing.assert_array_equal(np.diag(mass), [tick, tick])


def test_rounded_physical_history_cannot_change_a_constant_source():
    from types import SimpleNamespace

    epoch = 2.0**30
    tick = np.spacing(epoch)
    times = tick * np.array([0.0, 1.4, 3.0, 4.4, 6.0, 8.0])
    source = SimpleNamespace(value=lambda t: 1.0, integral=lambda a, b: b - a)

    def load(origin, nodes):
        return IntervalAverageLoad(
            P1Basis([origin + 6 * tick, origin + 8 * tick], time_unit="s"),
            nodes,
            origin=origin,
            q_reference=1,
            history_initial=1,
            history_integral=source.integral,
            source_unit="kg/s",
        )

    np.testing.assert_allclose(load(0.0, times).predict([1, 1]), 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        load(epoch, tick * np.array([0.0, 1.0, 3.0, 4.0, 6.0, 8.0])).predict([1, 1]),
        1.0,
        rtol=0,
        atol=1e-15,
    )
    with pytest.raises(ValueError, match="unresolved"):
        load(epoch, times)
    with pytest.raises(ValueError, match="unresolved"):
        disclose_history(source, times, epoch, end=epoch + 6 * tick)
