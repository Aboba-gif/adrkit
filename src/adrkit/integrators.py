"""Trajectory factories for a rectangular ADR discretization and interval-mean point loads."""

from dataclasses import dataclass, replace
from collections.abc import Mapping

import numpy as np

from .backends.bounded import BoundedResidual, BoundedSolver
from .backends.cached import CachedSolver
from ._discretization import external_factory
from ._numeric import real_array, real_scalar
from .coefficients import ReactionLaw
from .errors import CapabilityError
from .time_integration import PositiveAffineAction, _matrix, poisson_degree, solve_strang


def _transport_coefficients(theta):
    values = real_array(theta, name="diffusion, velocity and growth")
    if values.shape != (4,) or values[0] <= 0:
        raise ValueError("Expected (D, vx, vy, alpha) with positive diffusion")
    return values


def _as_generator_partials(operator_partials):
    """Convert spatial derivatives of L to derivatives of Q = -L."""
    return {
        "diffusion": -operator_partials["diffusion"],
        "v_x": -operator_partials["velocity_x"],
        "v_y": -operator_partials["velocity_y"],
    }


@dataclass(frozen=True)
class StrangAffine:
    """Second-order splitting with a fixed uniformization plan over the coefficient box."""

    tolerance: float
    device: str
    required: frozenset = frozenset()
    method = "strang-affine"
    version = 1
    devices = frozenset(("cpu", "cuda"))
    capabilities = frozenset(("forward", "joint_jvp", "joint_vjp", "joint_hvp"))

    def _check_space(self, space):
        if not callable(getattr(space, "transport_generator", None)):
            raise CapabilityError("strang-affine requires a spatial transport_generator(theta)")
        if self.required & {"joint_jvp", "joint_vjp", "joint_hvp"} and not callable(
            getattr(space, "generator_partials", None)
        ):
            raise CapabilityError("Joint transport derivatives require spatial generator_partials")
        if "joint_hvp" in self.required and getattr(space, "affine_transport", False) is not True:
            raise CapabilityError(
                "Joint HVP requires a generator affine in transport on this branch"
            )

    def plan(self, space, bounds):
        """Fix the polynomial degree independently of the active coefficients."""
        self._check_space(space)
        bounds = real_array(bounds, name="transport bounds")
        if bounds.shape != (3, 2) or np.any(bounds[:, 0] > bounds[:, 1]) or bounds[0, 0] <= 0:
            raise ValueError("Expected finite ordered bounds for diffusion and the two velocities")
        bound = getattr(space, "uniformization_rate", None)
        if not callable(bound):
            raise CapabilityError("strang-affine requires a spatial uniformization_rate(bounds)")
        rate = real_scalar(bound(bounds), name="uniformization rate")
        if rate <= 0:
            raise ValueError("The spatial uniformization rate must be positive")
        return rate, poisson_degree(rate * space.dt, self.tolerance)

    def generator_partials(self, space, theta, *, zero_velocity_signs=None):
        """Return derivatives of Q = -L at theta for joint sensitivity calculations.

        Parameters
        ----------
        space : object
            Assembled mesh providing generator_partials for constant transport coefficients.
        theta : array_like, shape (4,)
            Diffusion, x and y velocities, and linear growth.
        zero_velocity_signs : tuple, optional
            One-sided signs (-1 or +1) for axes with zero velocity.

        Returns
        -------
        dict
            Sparse derivatives of the transport generator keyed by
            ``diffusion``, ``v_x`` and ``v_y``.
        """
        theta = _transport_coefficients(theta)
        derivative = getattr(space, "generator_partials", None)
        if not callable(derivative):
            raise CapabilityError("Joint transport derivatives require spatial generator_partials")
        partials = derivative(theta, zero_velocity_signs=zero_velocity_signs)
        if not isinstance(partials, Mapping) or set(partials) != {"diffusion", "v_x", "v_y"}:
            raise ValueError("Expected spatial generator partials for diffusion, v_x and v_y")
        if getattr(type(space), "generator_partials", None) is BoundedResidual.generator_partials:
            return partials
        return {name: _matrix(value, name, size=space.size) for name, value in partials.items()}

    def prepare(self, space, theta, partials=None, plan=None):
        """Assemble the forward action from the chosen spatial generator at (D, vx, vy, alpha).

        Pass the result of plan(space, bounds) as the plan keyword. To reuse matrices
        within a rectangle-upwind velocity sector, partials may be supplied by
        generator_partials (derivatives of Q) or space.transport_derivatives
        (derivatives of L). Other schemes supply their operator at the active theta.
        """
        theta = _transport_coefficients(theta)
        self._check_space(space)
        if plan is None:
            raise ValueError("Pass the uniformization plan from plan(space, bounds)")
        rate, degree = plan
        if partials is None:
            operator = space.transport_generator(theta)
        else:
            if (
                getattr(type(space), "transport_generator", None)
                is not BoundedResidual.transport_generator
            ):
                raise CapabilityError(
                    "Cached upwind partials require rectangle-upwind; omit partials to assemble the spatial generator"
                )
            if "velocity_x" in partials:
                partials = _as_generator_partials(partials)
            operator = space.transport_generator(theta, partials)
        if np.shape(operator) != (space.size, space.size):
            raise ValueError("The spatial generator must have shape (size, size)")
        return PositiveAffineAction(
            operator,
            theta[3],
            step=space.dt,
            rate=rate,
            degree=degree,
            backend="cupy" if self.device == "cuda" else "numpy",
        )

    solve = staticmethod(solve_strang)

    def diagnostics(self, trajectory):
        action = trajectory.affine
        return {
            "uniformization": {
                "rate": action.rate,
                "degree": action.degree,
                "tail": action.transport_tail,
                "operator_tolerance": self.tolerance,
            },
            "polynomial_truncation_bound": float(trajectory.polynomial_error_bound),
            "polynomial_truncation_scope": "state_linf; polynomial truncation only; excludes rounding, time splitting, source averaging, spatial approximation and parameter error",
        }

    def valid(self, summary):
        return (
            np.isfinite(summary["polynomial_truncation_bound"])
            and summary["uniformization"]["tail"] <= self.tolerance
        )


@dataclass(frozen=True)
class _ImplicitOperators:
    space: object
    coefficients: tuple
    array_module = np
    to_host = staticmethod(np.asarray)


@dataclass(frozen=True)
class BackwardEuler:
    """Fully implicit first-order CPU solver for transport, growth and quadratic loss."""

    tolerance: float
    device: str
    method = "backward-euler"
    version = 1
    devices = frozenset(("cpu",))
    capabilities = frozenset(("forward",))

    @staticmethod
    def _check_space(space):
        # This method rebuilds a BoundedSolver; a different stencil would be discarded.
        if type(space) not in (BoundedResidual, BoundedSolver, CachedSolver):
            raise CapabilityError("backward-euler requires the built-in rectangle-upwind space")

    def plan(self, space, bounds):
        """Newton steps do not require a bounding polynomial plan."""
        self._check_space(space)
        return None

    def prepare(self, space, theta, partials=None, plan=None):
        """Bind the grid and the transport and growth coefficients."""
        self._check_space(space)
        return _ImplicitOperators(space, tuple(_transport_coefficients(theta)))

    def solve(self, action, initial, forcing, *, beta, load):
        """Advance with nonnegative interval-mean intensities at the assembled point source."""
        space = action.space
        diffusion, vx, vy, alpha = action.coefficients
        if space.load is None or not np.array_equal(real_array(load, name="load"), space.load):
            raise ValueError(
                "Backward Euler requires the point load assembled on its spatial grid"
            )
        if alpha * space.dt >= 1:
            raise ValueError("Backward Euler with positive growth requires step * alpha < 1")
        initial = real_array(initial, name="initial")
        forcing = real_array(forcing, name="forcing")
        beta = real_scalar(beta, name="beta")
        if initial.shape != (space.size,) or np.any(initial < 0):
            raise ValueError("Backward Euler requires a nonnegative nodal initial field")
        if forcing.ndim != 1 or not forcing.size or np.any(forcing < 0) or beta < 0:
            raise ValueError("Backward Euler requires nonnegative interval intensities and beta")
        reaction = ReactionLaw(
            lambda u, xy, time: u * (beta * u - alpha),
            lambda u, xy, time: 2 * beta * u - alpha,
            pure=True,
        )
        solver = BoundedSolver(
            {
                "diffusion": diffusion,
                "velocity": (vx, vy),
                "linear_loss": 0.0,
                "horizon": len(forcing) * space.dt,
                "initial_state": initial,
                "boundary_condition": space.boundary_condition,
                "source_position": space.xy[space.source_index],
                "background": 0.0,
                "reaction": reaction,
            },
            domain=space.bounds,
            interior_points=space.interior_points,
            time_steps=len(forcing),
            residual_tolerance=self.tolerance,
        )
        return solver.solve_controls(np.r_[0.0, forcing])

    def diagnostics(self, trajectory):
        return {
            "max_scaled_residual": trajectory.max_scaled_residual,
            "residual_tolerance": self.tolerance,
            "nonlinear_iterations": trajectory.nonlinear_iterations,
        }

    def valid(self, summary):
        return 0 <= summary["max_scaled_residual"] <= self.tolerance


def time_integrator(settings, *, device, required=()):
    """Select a method for the assembled spatial grid.

    A built-in settings mapping retains its named accuracy option. An external
    specification has ``method`` (a factory or an installed entry-point name),
    optional ``parameters`` and optional integer ``version``. The entry-point group
    is ``adrkit.time_integrators``. The factory is called with
    ``device=device, **parameters``. A configured method instance may also be
    passed directly. Its plan, prepare and solve operations advance a trajectory.
    The method declares its devices and capabilities, including 'forward'.
    """
    methods = {
        StrangAffine.method: (StrangAffine, "operator_tolerance"),
        BackwardEuler.method: (BackwardEuler, "residual_tolerance"),
    }
    if isinstance(required, str):
        raise ValueError("required must be a collection of capability names")
    required = frozenset(required) | {"forward"}
    if isinstance(settings, Mapping):
        method = settings.get("method")
        if isinstance(method, str) and method in methods:
            cls, option = methods[method]
            if device not in cls.devices or not required <= cls.capabilities:
                raise ValueError(f"{method} does not support {sorted(required)} on {device}")
            if set(settings) != {"method", option}:
                raise ValueError(f"{method} requires the accuracy setting {option!r}")
            value = real_scalar(settings[option], name=option)
            if not 0 < value < 1:
                raise ValueError(f"{option} must lie strictly between zero and one")
            if cls is StrangAffine:
                return cls(float(value), device, required=required)
            return cls(float(value), device)
        if "method" not in settings or set(settings) - {"method", "parameters", "version"}:
            raise ValueError("Expected method, optional parameters and version")
        parameters = settings.get("parameters", {})
        if not isinstance(parameters, Mapping) or "device" in parameters:
            raise ValueError("Time method parameters must be a mapping without device")
        factory = (
            method
            if callable(method)
            else external_factory(method, group="adrkit.time_integrators", label="time integrator")
        )
        instance = factory(device=device, **parameters)
        if "version" in settings:
            version = settings["version"]
            if (
                type(version) is not int
                or version < 1
                or version != getattr(instance, "version", None)
            ):
                raise ValueError("Requested time method version differs from the implementation")
    else:
        instance = settings
    if not all(callable(getattr(instance, name, None)) for name in ("plan", "prepare", "solve")):
        raise TypeError("A time integrator must provide plan, prepare and solve")
    if (
        getattr(instance, "device", None) != device
        or device not in getattr(instance, "devices", ())
        or not required.issubset(getattr(instance, "capabilities", ()))
    ):
        raise ValueError(f"Time integrator does not support {sorted(required)} on {device}")
    if isinstance(instance, StrangAffine):
        return replace(instance, required=instance.required | required)
    return instance
