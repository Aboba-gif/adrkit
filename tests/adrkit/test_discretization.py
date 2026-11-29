"""Rectangular spatial transfer and the fully implicit time integrator."""

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import expm_multiply

from adrkit.errors import CapabilityError
from adrkit.integrators import time_integrator
from adrkit.spatial import spatial_discretization


def medium(initial, *, horizon=1.0):
    return dict(
        diffusion=0.1,
        velocity=(0.0, 0.0),
        linear_loss=0.0,
        initial_state=initial,
        horizon=horizon,
        source_position=(0.0, 0.0),
        boundary_condition="neumann",
    )


def test_translated_four_interval_rectangle_keeps_its_node_count():
    for left, right in ((0, 0.4), (0.8, 1.2)):
        grid = spatial_discretization("rectangle-upwind", (left, right, left, right), 0.1)
        assert grid.interior_points == (3, 3)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("alpha,beta", [(0, 0), (0.15, 0.3)])
def test_backward_euler_residual_uses_the_assembled_spatial_load(weighted, alpha, beta):
    class WeightedSource:
        def __init__(self, bounds, spacing):
            self.mesh = spatial_discretization("rectangle-upwind", bounds, spacing)

        def assemble(self, model, *, time_steps):
            grid = self.mesh.assemble(model, time_steps=time_steps)
            center = grid.source_index
            grid.load[center - 1 : center + 2] = [0.25, 0.5, 0.25]
            return grid

    mesh = spatial_discretization(
        WeightedSource if weighted else "rectangle-upwind", (-2, 2, -2, 2), 1
    )
    grid = mesh.assemble(medium(0.0, horizon=2), time_steps=2)
    method = time_integrator(
        {"method": "backward-euler", "residual_tolerance": 1e-12}, device="cpu"
    )
    theta = (0.1, 0, 0, alpha)
    rates = np.array([1.0, 0.2])
    path = method.solve(
        method.prepare(grid, theta), grid.initial_state, rates, beta=beta, load=grid.load
    )
    matrix = sparse.eye(grid.size, format="csc") - grid.dt * (
        grid.transport_generator(theta) + alpha * sparse.eye(grid.size, format="csc")
    )
    assert grid.spatial_quadrature_weights @ grid.load == pytest.approx(1)
    residuals = []
    for previous, state, rate in zip(path.states[:-1], path.states[1:], rates):
        rhs = previous + grid.dt * rate * grid.load
        residual = matrix @ state + grid.dt * beta * state**2 - rhs
        residuals.append(np.linalg.norm(residual, np.inf) / (1 + np.linalg.norm(rhs, np.inf)))
        if beta == 0:
            np.testing.assert_allclose(state, spsolve(matrix, rhs), atol=1e-13, rtol=0)
    np.testing.assert_allclose(path.max_scaled_residual, max(residuals), atol=1e-15, rtol=0)
    assert max(residuals) <= method.tolerance


@pytest.mark.parametrize("hook", ["operator_at", "transport_generator"])
def test_implicit_euler_rejects_changed_flux_on_a_native_instance(hook):
    space = spatial_discretization("rectangle-upwind", (-2, 2, -2, 2), 1).assemble(
        medium(0), time_steps=1
    )
    method = time_integrator(
        {"method": "backward-euler", "residual_tolerance": 1e-12}, device="cpu"
    )
    theta = (0.1, 0, 0, 0)
    action = method.prepare(space, theta)
    original = getattr(space, hook)
    setattr(space, hook, lambda at: 2 * original(at))
    with pytest.raises(CapabilityError, match="rectangle-upwind"):
        method.plan(space, [])
    with pytest.raises(CapabilityError, match="rectangle-upwind"):
        method.prepare(space, theta)
    with pytest.raises(CapabilityError, match="rectangle-upwind"):
        method.solve(action, space.initial_state, [0], beta=0, load=space.load)


def test_cached_matrices_from_different_geometry_with_same_shape_are_rejected():
    grids = [
        spatial_discretization("rectangle-upwind", (-2 * h, 2 * h, -2 * h, 2 * h), h).assemble(
            medium(0), time_steps=1
        )
        for h in (1, 2)
    ]
    theta = (0.1, 0, 0, 0)
    method = time_integrator(
        {"method": "strang-affine", "operator_tolerance": 1e-13}, device="cpu"
    )
    plan = method.plan(grids[0], [(0.1, 0.1), (0, 0), (0, 0)])
    for grid in grids:
        for cached in (
            grid.transport_derivatives(zero_velocity_signs=(1, 1)),
            grid.generator_partials(theta, zero_velocity_signs=(1, 1)),
        ):
            if grid is grids[0]:
                method.prepare(grid, theta, dict(cached), plan=plan)
            else:
                with pytest.raises(ValueError, match="spatial grid"):
                    method.prepare(grids[0], theta, dict(cached), plan=plan)


@pytest.mark.parametrize("fmt", ["csr", "coo", "dia"])
@pytest.mark.parametrize("velocity", [(0.2, -0.1), (0.0, 0.0)])
def test_cached_stencil_uses_the_same_diagonals_in_all_sparse_formats(fmt, velocity):
    mesh = spatial_discretization("rectangle-upwind", (-2, 2, -2, 2), 1)
    grid = mesh.assemble(medium(0), time_steps=1)
    native = mesh.assemble(dict(medium(0), velocity=velocity), time_steps=1)
    theta = (0.1, *velocity, 0)
    for cache in (
        grid.generator_partials(theta, zero_velocity_signs=(1, -1)),
        grid.transport_derivatives(velocity=velocity, zero_velocity_signs=(1, -1)),
    ):
        result = grid.transport_generator(theta, {k: v.asformat(fmt) for k, v in cache.items()})
        np.testing.assert_allclose(result.toarray(), -native.operator_at(0).toarray(), atol=1e-15)


def test_dual_cell_transfer_preserves_substance_positivity_constants_and_covectors():
    coarse, fine = [
        spatial_discretization("rectangle-upwind", (-3, 3, -6, 6), h) for h in (1, 0.75)
    ]
    rng = np.random.default_rng(975)
    for source, target in ((coarse, fine), (fine, coarse)):
        old, new = [grid.assemble(medium(0.0), time_steps=2) for grid in (source, target)]
        matrix = source.neumann_transfer_to(target)
        field, dual = rng.random(old.size), rng.normal(size=new.size)
        assert matrix.data.min() >= 0
        np.testing.assert_allclose(matrix @ np.ones(old.size), 1.0, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            new.spatial_quadrature_weights @ matrix,
            old.spatial_quadrature_weights,
            atol=1e-14,
            rtol=0,
        )
        np.testing.assert_allclose(dual @ (matrix @ field), (matrix.T @ dual) @ field)
        for grid in (old, new):
            np.testing.assert_allclose(grid.spatial_quadrature_weights @ grid.load, 1.0)
    other = spatial_discretization("rectangle-upwind", (-4, 2, -6, 6), 1)
    with pytest.raises(ValueError, match="identical rectangular bounds"):
        coarse.neumann_transfer_to(other)


def test_backward_euler_converges_at_first_order_for_quadratic_decay():
    method = time_integrator(
        {"method": "backward-euler", "residual_tolerance": 1e-13},
        device="cpu",
        required=("forward",),
    )
    mesh = spatial_discretization("rectangle-upwind", (-1, 1, -1, 1), 0.5)
    errors = []
    for steps in (8, 16, 32):
        space = mesh.assemble(medium(0.7), time_steps=steps)
        action = method.prepare(space, (0.1, 0.0, 0.0, 0.0), {}, None)
        result = method.solve(
            action, space.initial_state, np.zeros(steps), beta=0.5, load=space.load
        )
        assert method.valid(method.diagnostics(result))
        errors.append(np.max(np.abs(result.states[-1] - 0.7 / (1 + 0.5 * 0.7))))
    assert np.all((np.asarray(errors[:-1]) / errors[1:]) > 1.85)
    assert np.all((np.asarray(errors[:-1]) / errors[1:]) < 2.1)


@pytest.mark.parametrize("velocity", [(0.1, 0.1), (-0.1, 0.1), (0.1, -0.1), (0.0, 0.0)])
def test_strang_grid_preparation_tracks_the_current_wind(velocity):
    mesh = spatial_discretization("rectangle-upwind", (-1, 1, -1, 1), 0.5)
    data = dict(medium(0.0, horizon=0.1), velocity=(0.1, 0.1))
    space = mesh.assemble(data, time_steps=1)
    method = time_integrator(
        {"method": "strang-affine", "operator_tolerance": 1e-13}, device="cpu"
    )
    plan = method.plan(space, [(0.1, 0.1), (-0.1, 0.1), (-0.1, 0.1)])
    theta = (0.1, *velocity, 0.0)
    x, y = space.xy.T
    initial = 2 + x**2 + 0.3 * y**2

    # Independently assemble L from the physical model with the new wind.
    reference = mesh.assemble(dict(data, velocity=velocity), time_steps=1)
    expected = expm_multiply(-space.dt * reference.operator_at(0), initial)
    spatial_partials = reference.transport_derivatives(zero_velocity_signs=(1, -1))
    generator_partials = method.generator_partials(space, theta, zero_velocity_signs=(1, -1))
    for partials in (None, spatial_partials, generator_partials):
        action = method.prepare(space, theta, partials, plan=plan)
        forward = method.solve(action, initial, [0.0], beta=0.0, load=space.load)
        np.testing.assert_allclose(forward.states[-1], expected, atol=1e-13, rtol=0)

    if min(velocity) < 0:
        for stale in (
            space.transport_derivatives(),
            method.generator_partials(space, (0.1, 0.1, 0.1, 0)),
        ):
            with pytest.raises(ValueError, match="velocity sector"):
                method.prepare(space, theta, stale, plan)


def test_strang_zero_velocity_derivatives_use_the_requested_one_sided_stencil():
    mesh = spatial_discretization("rectangle-upwind", (-1, 1, -1, 1), 0.5)
    space = mesh.assemble(medium(0.0), time_steps=1)
    method = time_integrator(
        {"method": "strang-affine", "operator_tolerance": 1e-13}, device="cpu"
    )
    theta = (0.1, 0.0, 0.0, 0.0)
    with pytest.raises(CapabilityError, match="one-sided"):
        method.generator_partials(space, theta)
    signs = (-1, 1)
    partials = method.generator_partials(space, theta, zero_velocity_signs=signs)
    for axis, name in enumerate(("v_x", "v_y")):
        dv = 0.01 * signs[axis]
        new = mesh.assemble(dict(medium(0.0), velocity=dv * np.eye(2)[axis]), time_steps=1)
        difference = (space.operator_at(0) - new.operator_at(0)) / dv
        np.testing.assert_allclose(partials[name].toarray(), difference.toarray(), atol=1e-13)


@pytest.mark.parametrize("point_source", [False, True])
def test_strang_rejects_a_masked_interval_load(point_source):
    mesh = spatial_discretization("rectangle-upwind", (-1, 1, -1, 1), 0.5)
    space = mesh.assemble(medium(0.0), time_steps=1)
    method = time_integrator(
        {"method": "strang-affine", "operator_tolerance": 1e-13}, device="cpu"
    )
    plan = method.plan(space, [(0.1, 0.1), (0.0, 0.0), (0.0, 0.0)])
    action = method.prepare(space, (0.1, 0.0, 0.0, 0.0), plan=plan)
    shape = (1,) if point_source else (1, space.size)
    hidden = np.ma.array(np.full(shape, 100.0), mask=True)
    with pytest.raises(ValueError, match="forcing contains masked values"):
        method.solve(
            action,
            space.initial_state,
            hidden,
            beta=0.0,
            load=space.load if point_source else None,
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"method": "strang-affine", "operator_tolerance": 1e-13},
        {"method": "backward-euler", "residual_tolerance": 1e-11},
    ],
)
@pytest.mark.parametrize("hidden", [0.0, 1.0])
def test_time_integrators_reject_masked_reaction_coefficients(settings, hidden):
    mesh = spatial_discretization("rectangle-upwind", (-1, 1, -1, 1), 0.5)
    space = mesh.assemble(medium(1.0), time_steps=1)
    method = time_integrator(settings, device="cpu")
    plan = method.plan(space, [(0.1, 0.1), (0.0, 0.0), (0.0, 0.0)])
    action = method.prepare(space, (0.1, 0.0, 0.0, 0.0), plan=plan)
    with pytest.raises(ValueError, match="beta must be a finite real scalar"):
        method.solve(
            action,
            space.initial_state,
            [0.0],
            beta=np.ma.array(hidden, mask=True),
            load=space.load,
        )
    # An array with no masked entries is a valid scalar input.
    normal = method.solve(action, space.initial_state, [0.0], beta=hidden, load=space.load)
    unmasked = method.solve(
        action, space.initial_state, [0.0], beta=np.ma.array(hidden, mask=False), load=space.load
    )
    np.testing.assert_array_equal(unmasked.states, normal.states)


def test_discretization_checks_unknown_or_masked_physical_inputs():
    with pytest.raises(ValueError, match="masked"):
        spatial_discretization(
            "rectangle-upwind", np.ma.array([0.0, 1.0, 0.0, 1.0], mask=[0, 1, 0, 0]), 0.1
        )
    with pytest.raises(ValueError, match="real scalar"):
        time_integrator(
            {"method": "backward-euler", "residual_tolerance": np.ma.masked}, device="cpu"
        )
    with pytest.raises(ValueError, match="does not support"):
        time_integrator(
            {"method": "backward-euler", "residual_tolerance": 1e-11},
            device="cuda",
            required=("forward",),
        )
