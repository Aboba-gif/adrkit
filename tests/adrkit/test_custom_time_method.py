"""Проверка внешнего метода по времени на штатной прямоугольной сетке."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from adrkit.integrators import time_integrator
from adrkit.spatial import spatial_discretization

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "custom_time_method.py"
CrankNicolson = run_path(str(EXAMPLE))["CrankNicolson"]


def diffusion_space(steps, boundary, initial, **changes):
    mesh = spatial_discretization("rectangle-upwind", (0, 1, 0, 1), 0.125)
    model = dict(
        diffusion=0.05,
        velocity=(0, 0),
        linear_loss=0,
        horizon=1,
        source_position=(0.5, 0.5),
        initial_state=initial,
        boundary_condition=boundary,
    )
    model.update(changes)
    return mesh.assemble(model, time_steps=steps)


def test_external_crank_nicolson_has_second_order_in_time_at_fixed_mesh():
    method = time_integrator({"method": CrankNicolson}, device="cpu", required=("forward",))

    def mode(xy, time):
        return np.sin(np.pi * xy[:, 0]) * np.sin(np.pi * xy[:, 1])

    errors = []
    for steps in (16, 32, 64):
        space = diffusion_space(steps, "dirichlet", mode)
        action = method.prepare(space, (0.05, 0, 0, 0))
        trajectory = method.solve(
            action, space.initial_state, np.zeros(steps), beta=0, load=space.load
        )
        # Точный показатель затухания дискретной моды sin(pi*x) sin(pi*y).
        decay = 8 * 0.05 * (np.sin(np.pi * space.hx / 2) / space.hx) ** 2
        errors.append(np.linalg.norm(trajectory.states[-1] - np.exp(-decay) * space.initial_state))
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4.0, rtol=0.002)


def test_neumann_mass_equals_time_integral_of_interval_source_at_each_step():
    space = diffusion_space(16, "neumann", 1.0)
    method = time_integrator(CrankNicolson("cpu"), device="cpu")
    action = method.prepare(space, (0.05, 0, 0, 0))
    forcing = np.resize([0.0, 2.0, 0.5, 0.0], 16)
    states = method.solve(action, space.initial_state, forcing, beta=0, load=space.load).states
    np.testing.assert_allclose(
        states @ space.spatial_quadrature_weights,
        1.0 + space.dt * np.r_[0.0, np.cumsum(forcing)],
        atol=1e-14,
        rtol=1e-14,
    )
    assert np.min(states) >= 0


def test_external_method_rejects_unimplemented_physics_and_hidden_loads():
    space = diffusion_space(16, "neumann", 1.0)
    method = time_integrator({"method": CrankNicolson}, device="cpu")
    with pytest.raises(ValueError, match="zero wind"):
        method.prepare(space, (0.05, 1, 0, 0))
    with pytest.raises(ValueError, match="reaction-free"):
        method.prepare(diffusion_space(16, "neumann", 1.0, linear_loss=0.1), (0.05, 0, 0, 0))
    action = method.prepare(space, (0.05, 0, 0, 0))
    with pytest.raises(ValueError, match="zero quadratic loss"):
        method.solve(action, space.initial_state, [0.0], beta=1.0, load=space.load)
    forcing = np.ma.array([100.0], mask=True)
    with pytest.raises(ValueError, match="forcing"):
        method.solve(action, space.initial_state, forcing, beta=0.0, load=space.load)
    with pytest.raises(ValueError, match="Reduce the time step"):
        method.prepare(diffusion_space(1, "neumann", 1.0), (0.05, 0, 0, 0))


def test_cn_example_rejects_unverified_grid_with_negative_downstream_response():
    # При Q[0,1] < 0 из u=(0,1) сразу получается отрицательное u[0].
    grid = SimpleNamespace(
        size=2,
        dt=0.2,
        model=dict(diffusion=1.0, velocity=(0, 0)),
        load=np.array([1.0, 0.0]),
        transport_generator=lambda theta: csc_matrix([[1.0, -1.0], [0.0, 0.0]]),
    )
    method = time_integrator(CrankNicolson("cpu"), device="cpu")
    with pytest.raises(ValueError, match="rectangle-upwind"):
        method.prepare(grid, (1.0, 0, 0, 0))


@pytest.mark.parametrize(
    "changes", [{"diffusion": 0.1}, {"velocity": (0.1, 0)}, {"diffusion": lambda xy, t: 0.05}]
)
def test_cn_example_cannot_override_the_assembled_transport(changes):
    grid = diffusion_space(16, "dirichlet", 1.0, **changes)
    method = time_integrator(CrankNicolson("cpu"), device="cpu")
    with pytest.raises(ValueError, match="same constant diffusion and wind"):
        method.prepare(grid, (0.05, 0, 0, 0))
