"""Trajectory factories for a rectangular ADR discretization and interval-mean point loads."""

from copy import copy
from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np

from .backends.bounded import BoundedResidual, BoundedSolver, _uses_upwind_transport
from .backends.cached import CachedSolver
from ._discretization import (
    declares_for,
    external_factory,
    transport_bounds,
    transport_coefficients,
)
from ._numeric import _contains_masked_values, real_array, real_scalar
from .coefficients import ReactionLaw
from .errors import CapabilityError
from .time_integration import PositiveAffineAction, _matrix, poisson_degree, solve_strang


def _spatial_partials(space):
    derivative = getattr(space, "generator_partials", None)
    if not callable(derivative) or not declares_for(
        space, "generator_partials", "transport_generator"
    ):
        raise CapabilityError(
            "Joint transport derivatives require generator_partials for this generator"
        )
    return derivative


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
        if self.required & {"joint_jvp", "joint_vjp", "joint_hvp"}:
            _spatial_partials(space)
        if "joint_hvp" in self.required and not (
            getattr(space, "affine_transport", False) is True
            and declares_for(
                space,
                "affine_transport",
                "transport_generator",
                "generator_partials",
                "transport_derivatives",
            )
        ):
            raise CapabilityError(
                "Joint HVP requires a generator affine in transport on this branch"
            )

    def plan(self, space, bounds):
        """Fix the polynomial degree independently of the active coefficients."""
        self._check_space(space)
        bounds = transport_bounds(bounds)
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
        theta = transport_coefficients(theta)
        derivative = _spatial_partials(space)
        partials = derivative(theta, zero_velocity_signs=zero_velocity_signs)
        if not isinstance(partials, Mapping) or set(partials) != {"diffusion", "v_x", "v_y"}:
            raise ValueError("Expected spatial generator partials for diffusion, v_x and v_y")
        if _uses_upwind_transport(space):
            return partials
        return {name: _matrix(value, name, size=space.size) for name, value in partials.items()}

    def prepare(self, space, theta, partials=None, plan=None):
        """Assemble the forward action from the chosen spatial generator at (D, vx, vy, alpha).

        Pass the result of plan(space, bounds) as the plan keyword. To reuse matrices
        within a rectangle-upwind velocity sector, partials may be supplied by
        generator_partials (derivatives of Q) or space.transport_derivatives
        (derivatives of L). Other schemes supply their operator at the active theta.
        """
        theta = transport_coefficients(theta)
        self._check_space(space)
        if plan is None:
            raise ValueError("Pass the uniformization plan from plan(space, bounds)")
        rate, degree = plan
        if partials is None:
            operator = space.transport_generator(theta)
        else:
            if not _uses_upwind_transport(space):
                raise CapabilityError(
                    "Cached upwind partials require rectangle-upwind; omit partials to assemble the spatial generator"
                )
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
        """Report the Poisson tail and the accumulated state truncation bound."""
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
        """Require a finite nonnegative state error bound and a tail within tolerance."""
        return (
            0 <= summary["polynomial_truncation_bound"] < np.inf
            and 0 <= summary["uniformization"]["tail"] <= self.tolerance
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
        if (
            type(space) not in (BoundedResidual, BoundedSolver, CachedSolver)
            or not _uses_upwind_transport(space)
            or getattr(space.operator_at, "__func__", None) is not BoundedResidual.operator_at
        ):
            raise CapabilityError("backward-euler requires the built-in rectangle-upwind space")

    def plan(self, space, bounds):
        """Newton steps do not require a bounding polynomial plan."""
        self._check_space(space)
        return None

    def prepare(self, space, theta, partials=None, plan=None):
        """Bind the grid and the transport and growth coefficients."""
        self._check_space(space)
        return _ImplicitOperators(space, tuple(transport_coefficients(theta)))

    def solve(self, action, initial, forcing, *, beta, load):
        """Advance with nonnegative interval-mean intensities at the assembled point source."""
        space = action.space
        self._check_space(space)
        diffusion, vx, vy, alpha = action.coefficients
        load = real_array(load, name="load")
        if (
            space.load is None
            or load.shape != (space.size,)
            or np.any(load < 0)
            or not np.array_equal(load, space.load)
        ):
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
                "source_position": None,
                "background": 0.0,
                "reaction": reaction,
            },
            domain=space.bounds,
            interior_points=space.interior_points,
            time_steps=len(forcing),
            residual_tolerance=self.tolerance,
        )
        # Backward Euler takes the same deposited load as the spatial scheme.
        return solver._solve_steps(lambda k: solver.dt * load * forcing[k - 1])

    def diagnostics(self, trajectory):
        """Return the largest scaled step residual and the total number of nonlinear updates."""
        return {
            "max_scaled_residual": trajectory.max_scaled_residual,
            "residual_tolerance": self.tolerance,
            "nonlinear_iterations": trajectory.nonlinear_iterations,
        }

    def valid(self, summary):
        """Check that the largest scaled step residual satisfies the configured tolerance."""
        return 0 <= summary["max_scaled_residual"] <= self.tolerance


class _ExternalTimeMethod:
    """Check masks on the standard solve inputs before the provider sees their buffers."""

    def __init__(self, implementation):
        self._implementation = implementation

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_implementation"), name)

    def solve(self, action, initial, forcing, **kwargs):
        for name, value in (
            ("initial", initial),
            ("forcing", forcing),
            ("beta", kwargs.get("beta")),
            ("load", kwargs.get("load")),
        ):
            if _contains_masked_values(value):
                raise ValueError(f"{name} contains masked values")
        return self._implementation.solve(action, initial, forcing, **kwargs)


def time_integrator(settings, *, device, required=()):
    """Select a method for the assembled spatial grid.

    A built-in settings mapping retains its named accuracy option. An external
    specification has ``method`` (a factory or an installed entry-point name),
    optional ``parameters`` and optional integer ``version``. The entry-point group
    is ``adrkit.time_integrators``. The factory is called with
    ``device=device, **parameters``. A configured method instance may also be
    passed directly. Its plan, prepare and solve operations advance a trajectory.
    The method declares its devices and capabilities, including 'forward'.
    In ``solve(action, initial, forcing, *, beta, load)`` the factory adapter
    rejects masked initial, forcing, beta and load values before calling the provider.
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
    if isinstance(instance, _ExternalTimeMethod):
        instance = instance._implementation
    if not all(callable(getattr(instance, name, None)) for name in ("plan", "prepare", "solve")):
        raise TypeError("A time integrator must provide plan, prepare and solve")
    if (
        getattr(instance, "device", None) != device
        or device not in getattr(instance, "devices", ())
        or not required.issubset(getattr(instance, "capabilities", ()))
    ):
        raise ValueError(f"Time integrator does not support {sorted(required)} on {device}")
    if isinstance(instance, StrangAffine) and not required.issubset(instance.required):
        configured = copy(instance)
        if configured is instance:
            raise TypeError(
                "A StrangAffine extension must support copying to bind new requirements"
            )
        object.__setattr__(configured, "required", instance.required | required)
        instance = configured
    solve = instance.solve
    if solve is solve_strang or getattr(solve, "__func__", None) is BackwardEuler.solve:
        return instance
    return _ExternalTimeMethod(instance)
