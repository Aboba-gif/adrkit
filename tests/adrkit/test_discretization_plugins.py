"""Resolve real package entry-point metadata through the public numerical factories."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adrkit.integrators import StrangAffine, time_integrator
from adrkit.spatial import spatial_discretization


def install_metadata(path, name, body):
    directory = path / f"{name}-1.dist-info"
    directory.mkdir()
    (directory / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1\n")
    (directory / "entry_points.txt").write_text(body)


def test_same_experiment_selects_installed_time_and_space_methods(tmp_path, monkeypatch):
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
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    monkeypatch.syspath_prepend(str(tmp_path))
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
    for name in ("lab1", "lab2"):
        install_metadata(tmp_path, name, f"[adrkit.{group}]\nlab-scheme = never_import:factory\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    def resolve(method):
        if group == "time_integrators":
            return time_integrator({"method": method}, device="cpu")
        return spatial_discretization(method, (0, 1, 0, 1), 0.25)

    with pytest.raises(ValueError, match="Unknown"):
        resolve("missing-lab-scheme")
    with pytest.raises(ValueError, match="Multiple providers"):
        resolve("lab-scheme")


def test_external_solve_checks_masks_before_a_provider_can_discard_them():
    received = []

    def solve(action, initial, forcing, *, beta, load, output=None):
        received.append((initial, forcing, beta, load, output))
        return np.asarray(initial)

    provider = SimpleNamespace(
        device="cpu",
        devices={"cpu"},
        capabilities={"forward"},
        plan=lambda: None,
        prepare=lambda: None,
        solve=solve,
    )
    method = time_integrator(provider, device="cpu")
    field = np.array([1 + 1e-8, 1.0])
    inputs = dict(initial=field, forcing=np.zeros(2), beta=0.0, load=np.ones(2))
    for name in inputs:
        value = np.ma.array(100.0, mask=True)
        masked = value if name == "beta" else [value, 0.0]
        with pytest.raises(ValueError, match=f"{name} contains masked values"):
            method.solve(None, **dict(inputs, **{name: masked}))
    assert not received
    marker = object()
    assert (
        method.solve(None, field, inputs["forcing"], beta=0.0, load=inputs["load"], output=marker)
        is field
    )
    initial, forcing, _, load, output = received[0]
    assert initial is field and forcing is inputs["forcing"] and load is inputs["load"]
    assert output is marker


class _LabStrang(StrangAffine):
    def __init__(self, device):
        super().__init__(1e-11, device, required=frozenset({"joint_jvp"}))
        self.calibration = object()


@pytest.mark.parametrize("factory", [False, True])
def test_strang_subclass_preserves_custom_configuration_when_binding_requirements(factory):
    original = _LabStrang("cpu")
    settings = {"method": _LabStrang} if factory else original
    bound = time_integrator(settings, device="cpu", required=("joint_vjp",))
    assert type(bound) is _LabStrang
    assert bound.tolerance == original.tolerance
    assert bound.required == {"forward", "joint_jvp", "joint_vjp"}
    if not factory:
        assert bound.calibration is original.calibration
        assert original.required == {"joint_jvp"}


def test_rebinding_an_overridden_strang_solve_keeps_its_mask_check():
    class LabSolver(_LabStrang):
        def solve(self, action, initial, forcing, **kwargs):
            return self.required, np.asarray(initial)

    original = LabSolver("cpu")
    first = time_integrator(original, device="cpu")
    second = time_integrator(first, device="cpu", required=("joint_hvp",))
    regular = np.ones(2)
    requirements, result = second.solve(None, regular, np.zeros(2))
    assert result is regular
    assert requirements == {"forward", "joint_jvp", "joint_hvp"}
    assert first.required == {"forward", "joint_jvp"} and original.required == {"joint_jvp"}
    with pytest.raises(ValueError, match="initial contains masked values"):
        second.solve(None, np.ma.array(regular, mask=[True, False]), np.zeros(2))
