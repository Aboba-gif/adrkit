"""A cell-centred flux discretization used through the public spatial factory."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from adrkit import ADRProblem, ADRUnits, CapabilityError
from adrkit.integrators import time_integrator
from adrkit.spatial import spatial_discretization


class TwoCellMesh:
    """Two insulated equal-volume cells with a diffusive flux on their common face."""

    version = 3

    def __init__(self, bounds, spacing, *, axis):
        self.bounds = np.array(bounds).reshape(2, 2)
        self.spacing = spacing
        self.axis = axis

    def assemble(self, model, *, time_steps):
        if model["boundary_condition"] != "neumann":
            raise CapabilityError("This scheme implements insulated boundaries only")
        width = np.diff(self.bounds).ravel()
        h = width[self.axis] / 2
        center = self.bounds.mean(axis=1)
        xy = np.vstack([center, center])
        xy[:, self.axis] += np.array([-0.5, 0.5]) * h
        area = width.prod() / 2
        if not np.array_equal(model["source_position"], xy[0]):
            raise ValueError("The point source must be at the first cell center")
        exchange = sparse.csr_matrix([[-1.0, 1.0], [1.0, -1.0]]) / h**2

        def generator(theta):
            if np.any(np.asarray(theta)[1:3]):
                raise CapabilityError("This test mesh supports diffusion only")
            return theta[0] * exchange

        return SimpleNamespace(
            size=2,
            xy=xy,
            dt=model["horizon"] / time_steps,
            initial_state=model["initial_state"],
            boundary_condition=model["boundary_condition"],
            units=model["units"],
            spatial_quadrature_weights=np.array([area, area]),
            load=np.array([1 / area, 0]),
            transport_generator=generator,
            uniformization_rate=lambda bounds: bounds[0][1] / h**2,
        )


def medium(**changes):
    data = dict(
        diffusion=0.5,
        velocity=(0.0, 0.0),
        linear_loss=0.0,
        horizon=1.0,
        initial_state=[1.0, 0.0],
        boundary_condition="neumann",
        source_position=(0.5, 1.0),
    )
    return ADRProblem(**dict(data, **changes))


def two_cell_mesh(factory=TwoCellMesh):
    return spatial_discretization(
        {"method": factory, "parameters": {"axis": 0}, "version": 3},
        (0, 20, 0, 20),
        10,
        coordinate_scale=10,
    )


def test_external_space_changes_the_flux_and_preserves_point_load_mass():
    mesh = two_cell_mesh()
    assert mesh.spacing == 1.0
    space = mesh.assemble(medium(), time_steps=2)
    np.testing.assert_array_equal(space.xy, [[0.5, 1.0], [1.5, 1.0]])
    assert space.spatial_quadrature_weights @ space.load == 1.0
    theta = (0.5, 0.0, 0.0, 0.0)
    method = time_integrator(
        {"method": "strang-affine", "operator_tolerance": 1e-13}, device="cpu"
    )
    plan = method.plan(space, [(0.5, 0.5), (0, 0), (0, 0)])
    action = method.prepare(space, theta, plan=plan)
    trajectory = method.solve(action, space.initial_state, [1.0, 1.0], beta=0.0, load=space.load)
    # Mean increases by Q / total area = 1/4; cell difference obeys z' = -z + 1/2.
    times = np.arange(3) * space.dt
    mean = 0.5 + times / 4
    half_difference = (1 + np.exp(-times)) / 4
    np.testing.assert_allclose(
        trajectory.states,
        np.column_stack((mean + half_difference, mean - half_difference)),
        atol=1e-12,
        rtol=0,
    )
    with pytest.raises(CapabilityError, match="partial|derivative|joint"):
        method.generator_partials(space, theta)


def test_joint_capabilities_follow_the_spatial_dependence_on_diffusion():
    space = two_cell_mesh().assemble(medium(), time_steps=2)
    settings = {"method": "strang-affine", "operator_tolerance": 1e-13}
    first = time_integrator(settings, device="cpu", required=("joint_jvp", "joint_vjp"))
    second = time_integrator(settings, device="cpu", required=("joint_hvp",))
    bounds = [(0.25, 0.75), (0, 0), (0, 0)]
    theta = np.array([0.5, 0.0, 0.0, 0.0])
    with pytest.raises(CapabilityError, match="generator_partials"):
        first.plan(space, bounds)
    # Nonlinear parameter dependence: a forward generator cannot be reconstructed
    # by multiplying its derivative by D (Euler's identity would give 2Q).
    exchange = space.transport_generator((1.0, 0, 0, 0))
    zero = exchange * 0
    space.transport_generator = lambda at: at[0] ** 2 * exchange
    space.uniformization_rate = lambda bounds: bounds[0][1] ** 2
    space.generator_partials = lambda at, *, zero_velocity_signs=None: {
        "diffusion": 2 * at[0] * exchange,
        "v_x": zero,
        "v_y": zero,
    }
    partials = first.generator_partials(space, theta)
    h = 1e-4
    step = np.array([h, 0, 0, 0])
    diff = (space.transport_generator(theta + step) - space.transport_generator(theta - step)) / (
        2 * h
    )
    np.testing.assert_allclose(partials["diffusion"].toarray(), diff.toarray(), atol=1e-12)
    plan = first.plan(space, bounds)
    action = first.prepare(space, theta, plan=plan)
    trajectory = first.solve(action, space.initial_state, [0.0], beta=0.0, load=space.load)
    difference = np.exp(-2 * theta[0] ** 2 * space.dt)
    np.testing.assert_allclose(
        trajectory.states[-1], [(1 + difference) / 2, (1 - difference) / 2], atol=1e-13, rtol=0
    )
    direction = -0.3
    tangent = trajectory.jvp(dQ=direction * partials["diffusion"])
    # The mean is independent of D; the difference is exp(-2 D² dt).
    exact = np.array([-1.0, 1.0]) * (2 * theta[0] * space.dt * difference)
    np.testing.assert_allclose(tangent[-1], direction * exact, atol=1e-13, rtol=0)
    cotangent = np.array([[7.0, -2.0], [1.0, -3.0]])
    gradient = trajectory.vjp(cotangent, partials)["operator"]["diffusion"]
    np.testing.assert_allclose(gradient, cotangent[-1] @ exact, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        np.vdot(cotangent, tangent), gradient * direction, atol=1e-13, rtol=0
    )
    with pytest.raises(CapabilityError, match="affine"):
        second.plan(space, bounds)
    with pytest.raises(CapabilityError, match="affine"):
        second.prepare(space, theta, plan=plan)


def test_builtin_implicit_euler_refuses_to_replace_an_external_mesh():
    space = two_cell_mesh().assemble(medium(), time_steps=2)
    method = time_integrator(
        {"method": "backward-euler", "residual_tolerance": 1e-10}, device="cpu"
    )
    with pytest.raises(CapabilityError, match="rectangle-upwind"):
        method.plan(space, [(0.5, 0.5), (0, 0), (0, 0)])
    with pytest.raises(CapabilityError, match="rectangle-upwind"):
        method.prepare(space, (0.5, 0, 0, 0))


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    [
        ("xy", [[0.5, 1.0], [2.2, 1.0]], "bounds"),
        ("xy", [[0.5], [1.5]], "coordinates"),
        ("size", True, "coordinates"),
        ("spatial_quadrature_weights", [2.0, 0.0], "positive weight"),
        ("initial_state", [0.0], "initial_state"),
        ("initial_state", np.ma.array([0, 0], mask=[0, 1]), "masked"),
        ("dt", 0.25, "time step"),
        ("load", [1, 0], "unit spatial quadrature mass"),
        ("load", [0.75, -0.25], "nonnegative"),
        ("boundary_condition", "dirichlet", "boundary condition"),
        ("units", None, "units"),
    ],
)
def test_malformed_spatial_output_is_rejected_at_assembly(attribute, value, message):
    class InvalidMesh(TwoCellMesh):
        def assemble(self, model, *, time_steps):
            space = super().assemble(model, time_steps=time_steps)
            setattr(space, attribute, value)
            return space

    with pytest.raises(ValueError, match=message):
        two_cell_mesh(InvalidMesh).assemble(
            medium(units=ADRUnits(length="m", time="s", concentration="kg/m^3")), time_steps=2
        )


def test_spatial_factory_checks_source_position_version_and_options():
    with pytest.raises(ValueError, match="strictly inside"):
        two_cell_mesh().assemble(medium(source_position=(3, 1)), time_steps=2)
    with pytest.raises(ValueError, match="version"):
        spatial_discretization(
            {"method": TwoCellMesh, "version": 1, "parameters": {"axis": 0}}, (0, 2, 0, 2), 1
        )
    with pytest.raises(ValueError, match="parameters"):
        spatial_discretization({"method": TwoCellMesh, "parameters": []}, (0, 2, 0, 2), 1)
    with pytest.raises(TypeError, match="assemble"):
        spatial_discretization(lambda bounds, spacing: object(), (0, 2, 0, 2), 1)


def test_strang_checks_the_external_generator_and_its_declared_partials():
    space = two_cell_mesh().assemble(medium(), time_steps=2)
    method = time_integrator(
        {"method": "strang-affine", "operator_tolerance": 1e-13}, device="cpu"
    )
    bounds = [(0.5, 0.5), (0, 0), (0, 0)]
    theta = (0.5, 0, 0, 0)
    plan = method.plan(space, bounds)
    with pytest.raises(CapabilityError, match="Cached upwind partials"):
        method.prepare(space, theta, partials={}, plan=plan)
    space.generator_partials = lambda at, **opts: {"diffusion": np.eye(2)}
    with pytest.raises(ValueError, match="diffusion, v_x and v_y"):
        method.generator_partials(space, theta)
    space.transport_generator = lambda at: np.zeros((3, 3))
    with pytest.raises(ValueError, match="shape"):
        method.prepare(space, theta, plan=plan)
    space.uniformization_rate = lambda box: 0.0
    with pytest.raises(ValueError, match="positive"):
        method.plan(space, bounds)
