"""Resolve real package entry-point metadata through the public numerical factories."""

import json
from pathlib import Path

import numpy as np
import pytest

from adrkit.integrators import time_integrator
from adrkit.spatial import spatial_discretization


def install_metadata(path, name, body):
    directory = path / f"{name}-1.dist-info"
    directory.mkdir()
    (directory / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1\n")
    (directory / "entry_points.txt").write_text(body)


def test_same_experiment_selects_installed_time_and_space_methods(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "lab_mesh.py").write_text(
        "from adrkit.spatial import spatial_discretization\n"
        "def uniform(bounds, spacing, *, refinement):\n"
        "    return spatial_discretization('rectangle-upwind', bounds, spacing / refinement)\n"
    )
    install_metadata(
        tmp_path,
        "lab",
        "[adrkit.time_integrators]\ncn = custom_time_method:CrankNicolson\n"
        "[adrkit.spatial_discretizations]\nrefined = lab_mesh:uniform\n",
    )
    settings = json.loads(
        '{"space":{"method":"refined","parameters":{"refinement":2},"version":1},'
        '"time":{"method":"cn","version":1}}'
    )
    mesh = spatial_discretization(settings["space"], (0, 1, 0, 1), 0.25)
    space = mesh.assemble(
        dict(
            diffusion=0.05,
            velocity=(0, 0),
            linear_loss=0.0,
            horizon=0.1,
            source_position=(0.5, 0.5),
            boundary_condition="neumann",
        ),
        time_steps=16,
    )
    assert space.size == 9**2
    theta = (0.05, 0, 0, 0)
    states = []
    for time in ({"method": "backward-euler", "residual_tolerance": 1e-12}, settings["time"]):
        method = time_integrator(time, device="cpu")
        plan = method.plan(space, [(0.05, 0.05), (0, 0), (0, 0)])
        action = method.prepare(space, theta, plan=plan)
        trajectory = method.solve(
            action, space.initial_state, np.ones(16), beta=0, load=space.load
        )
        states.append(trajectory.states[-1])
        np.testing.assert_allclose(space.spatial_quadrature_weights @ states[-1], 0.1, atol=1e-13)
    assert np.max(np.abs(states[0] - states[1])) > 1e-4
    with pytest.raises(ValueError, match="joint_vjp"):
        time_integrator(settings["time"], device="cpu", required=("joint_vjp",))
    with pytest.raises(ValueError, match="cuda"):
        time_integrator(settings["time"], device="cuda")
    with pytest.raises(ValueError, match="version"):
        time_integrator(dict(settings["time"], version=2), device="cpu")


@pytest.mark.parametrize("group", ["time_integrators", "spatial_discretizations"])
def test_unknown_and_duplicate_providers_are_rejected_before_import(tmp_path, monkeypatch, group):
    monkeypatch.syspath_prepend(str(tmp_path))

    def resolve():
        if group == "time_integrators":
            return time_integrator({"method": "lab-scheme"}, device="cpu")
        return spatial_discretization("lab-scheme", (0, 1, 0, 1), 0.25)

    with pytest.raises(ValueError, match="Unknown"):
        resolve()
    for name in ("lab1", "lab2"):
        install_metadata(tmp_path, name, f"[adrkit.{group}]\nlab-scheme = never_import:factory\n")
    with pytest.raises(ValueError, match="Multiple providers"):
        resolve()
