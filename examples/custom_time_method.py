"""Схема Кранка–Николсона для диффузии с точечным источником на штатной сетке ADRKit.

Координаты в метрах, время в секундах, поверхностная концентрация в кг/м².
Интенсивность q в кг/с задаётся средним на каждом шаге. Коэффициент D постоянен.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import eye, csc_matrix
from scipy.sparse.linalg import SuperLU, splu

from adrkit.backends.bounded import BoundedResidual
from adrkit.coefficients import ADRUnits
from adrkit.integrators import time_integrator
from adrkit.spatial import spatial_discretization


def _values(value, name):
    array = np.ma.asarray(value)
    if np.ma.is_masked(array) or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} requires finite real values at every coordinate")
    with np.errstate(over="ignore"):
        values = np.asarray(array, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} requires finite real values at every coordinate")
    return values


class DiffusionStep(NamedTuple):
    dt: float
    load: np.ndarray
    explicit: csc_matrix
    implicit: SuperLU


class Trajectory(NamedTuple):
    states: np.ndarray


@dataclass(frozen=True)
class CrankNicolson:
    """Прямое интегрирование на CPU при постоянной диффузии и однородной границе."""

    device: str
    version = 1
    method = "cn-diffusion"
    devices = frozenset({"cpu"})
    capabilities = frozenset({"forward"})

    def plan(self, space, bounds):
        """Для прямого разложения матрицы границы поиска коэффициентов не нужны."""
        return None

    def prepare(self, space, theta, partials=None, plan=None):
        """Факторизовать I − dt Q/2 для генератора Q пространственной сетки."""
        if type(space) is not BoundedResidual:
            raise ValueError("This CN example requires the built-in rectangle-upwind grid")
        theta = _values(theta, "theta")
        if theta.shape != (4,) or theta[0] <= 0 or np.any(theta[1:] != 0):
            raise ValueError("CN diffusion requires positive D, zero wind and zero growth")
        model = space.model
        if not np.array_equal(model["diffusion"], theta[0]) or not np.array_equal(
            model["velocity"], theta[1:3]
        ):
            raise ValueError("The grid and theta must have the same constant diffusion and wind")
        if (
            model.get("linear_loss", 0) != 0
            or space.gamma != 0
            or model.get("reaction") is not None
            or model.get("state_residual") is not None
        ):
            raise ValueError("CN diffusion supports only a reaction-free model")
        if space.load is None:
            raise ValueError("CN diffusion requires an assembled point load")
        half_step = -0.5 * space.dt * space.operator_at(0)
        identity = eye(space.size, format="csc")
        explicit = (identity + half_step).tocsc()
        if np.any(explicit.diagonal() < 0):
            raise ValueError("Reduce the time step to preserve nonnegative concentrations")
        return DiffusionStep(space.dt, space.load, explicit, splu((identity - half_step).tocsc()))

    def solve(self, action, initial, forcing, *, beta, load):
        """Выполнить шаги с правой частью (I + dt Q/2) u + dt q load."""
        beta = _values(beta, "beta")
        if beta.shape != () or beta != 0:
            raise ValueError("CN diffusion requires zero quadratic loss")
        if not np.array_equal(_values(load, "load"), action.load):
            raise ValueError("Use the point load from the assembled mesh")
        initial = _values(initial, "initial")
        forcing = _values(forcing, "forcing")
        if initial.shape != action.load.shape or np.any(initial < 0):
            raise ValueError("Provide the nonnegative initial field in mesh order")
        if forcing.ndim != 1 or not forcing.size or np.any(forcing < 0):
            raise ValueError("Provide one nonnegative mean intensity per time interval")
        states = np.empty((1 + len(forcing), initial.size))
        states[0] = initial
        for k, intensity in enumerate(forcing):
            rhs = action.explicit @ states[k] + action.dt * intensity * action.load
            states[k + 1] = action.implicit.solve(rhs)
        return Trajectory(states)


def main(settings=None):
    mesh = spatial_discretization("rectangle-upwind", (0, 1, 0, 1), spacing=0.125)
    model = dict(
        units=ADRUnits("m", "s", "kg/m^2"),
        diffusion=0.05,
        velocity=(0, 0),
        linear_loss=0,
        horizon=1,
        initial_state=0,
        source_position=(0.5, 0.5),
        boundary_condition="neumann",
    )
    steps = 32
    space = mesh.assemble(model, time_steps=steps)
    forcing = np.r_[np.ones(steps // 2), np.zeros(steps // 2)]
    # На той же сетке и с тем же источником меняется только метод по времени.
    methods = (
        (
            {"method": "backward-euler", "residual_tolerance": 1e-12},
            {"method": CrankNicolson},
        )
        if settings is None
        else (settings,)
    )
    for settings in methods:
        method = time_integrator(settings, device="cpu", required=("forward",))
        action = method.prepare(space, (model["diffusion"], 0, 0, 0))
        trajectory = method.solve(action, space.initial_state, forcing, beta=0, load=space.load)
        mass = space.spatial_quadrature_weights @ trajectory.states[-1]
        np.testing.assert_allclose(mass, space.dt * forcing.sum(), rtol=1e-13, atol=0)
        print(f"{method.method}: final mass {mass:.6g} kg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON file with the time integrator settings")
    args = parser.parse_args()
    main(json.loads(args.config.read_text(encoding="utf-8"))["time"] if args.config else None)
