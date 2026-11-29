"""Spatial assembly on a bounded domain and the built-in rectangular upwind mesh."""

from collections.abc import Mapping
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy import sparse

from ._numeric import real_array, real_scalar
from .backends.bounded import BoundedResidual
from .pde import ADRProblem


@dataclass(frozen=True)
class RectangleUpwind:
    """Uniform rectangular grid with centered diffusion and upwind advection."""

    bounds: tuple
    interior_points: tuple
    method = "rectangle-upwind"
    version = 1

    def assemble(self, model, *, time_steps):
        """Build the nodal order, quadrature, transport operators and point load."""
        return BoundedResidual(
            model, domain=self.bounds, interior_points=self.interior_points, time_steps=time_steps
        )

    def neumann_transfer_to(self, other):
        """Map concentrations between Neumann nodal control volumes of the same rectangle.

        The row weights are overlap measures divided by destination cell area.
        They preserve constants, nonnegativity and the spatial quadrature integral.
        Arrays use x-fastest ordering. The transpose transports Euclidean covectors.
        """
        if self.bounds != other.bounds:
            raise ValueError("Conservative transfer requires identical rectangular bounds")

        # The two outer control volumes have half width. Overlap fractions
        # are scale invariant, so each axis can be represented on [0, 1].
        def overlap(source, target):
            def edges(interior):
                intervals = interior + 1
                return np.r_[0.0, (np.arange(intervals) + 0.5) / intervals, 1.0]

            old, new = edges(source), edges(target)
            rows, columns, weights = [], [], []
            col = row = 0
            while row + 1 < len(new) and col + 1 < len(old):
                left = max(old[col], new[row])
                right = min(old[col + 1], new[row + 1])
                rows.append(row)
                columns.append(col)
                weights.append((right - left) / (new[row + 1] - new[row]))
                row, col = row + (new[row + 1] == right), col + (old[col + 1] == right)
            return sparse.csr_matrix(
                (weights, (rows, columns)), shape=(len(new) - 1, len(old) - 1)
            )

        x, y = (
            overlap(a, b) for a, b in zip(self.interior_points, other.interior_points, strict=True)
        )
        return sparse.kron(y, x, format="csr")


@dataclass(frozen=True)
class _ExternalMesh:
    implementation: object
    bounds: tuple

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "implementation"), name)

    def assemble(self, model, *, time_steps):
        """Validate the physical model and the common nodal space returned by the scheme."""
        problem = model if isinstance(model, ADRProblem) else ADRProblem.from_model(model)
        if isinstance(time_steps, (bool, np.bool_)):
            raise ValueError("time_steps must be a positive integer")
        try:
            steps = index(time_steps)
        except TypeError as exc:
            raise ValueError("time_steps must be a positive integer") from exc
        if steps < 1:
            raise ValueError("time_steps must be a positive integer")
        lower, upper = np.asarray(self.bounds).reshape(2, 2).T
        source = problem.source_position
        if source is not None and not (np.all(lower < source) and np.all(source < upper)):
            raise ValueError("The point source must lie strictly inside the bounds")

        space = self.implementation.assemble(problem.to_model(), time_steps=steps)
        xy = real_array(space.xy, name="spatial node coordinates")
        size = xy.shape[0] if xy.ndim == 2 else 0
        if (
            size < 1
            or xy.shape != (size, 2)
            or isinstance(space.size, (bool, np.bool_))
            or not isinstance(space.size, (int, np.integer))
            or size != space.size
        ):
            raise ValueError("Spatial node coordinates must have shape (size, 2)")
        tol = 16 * np.finfo(float).eps
        margin = tol * np.maximum(np.abs(lower), np.abs(upper))
        if np.any((xy < lower) & ~np.isclose(xy, lower, atol=margin, rtol=0)) or np.any(
            (xy > upper) & ~np.isclose(xy, upper, atol=margin, rtol=0)
        ):
            raise ValueError("Spatial node coordinates must lie inside the requested bounds")
        dt = real_scalar(space.dt, name="spatial time step")
        if dt <= 0 or not np.isclose(dt, problem.horizon / steps, rtol=tol, atol=0):
            raise ValueError("The assembled time step must agree with horizon / time_steps")
        if getattr(space, "boundary_condition", None) != problem.boundary_condition:
            raise ValueError("Assembled boundary condition differs from the requested model")
        if getattr(space, "units", None) != problem.units:
            raise ValueError("Assembled units differ from the requested model")
        weights = real_array(space.spatial_quadrature_weights, name="spatial quadrature weights")
        if weights.shape != (size,) or np.any(weights <= 0):
            raise ValueError("Spatial quadrature requires one positive weight per state node")
        if real_array(space.initial_state, name="initial_state").shape != (size,):
            raise ValueError("The assembled initial_state must have shape (size,)")
        if source is None:
            if space.load is not None:
                raise ValueError("A model without a point source requires load=None")
        else:
            load = real_array(space.load, name="point load")
            if (
                load.shape != (size,)
                or np.any(load < 0)
                or not np.isclose(weights @ load, 1.0, rtol=1e-12, atol=0)
            ):
                raise ValueError(
                    "The point load must be nonnegative with unit spatial quadrature mass"
                )
        return space


def spatial_discretization(method, bounds, spacing, *, coordinate_scale=1.0):
    """Build a nodal spatial discretization for a two-dimensional bounded ADR model.

    An external method is a factory or an installed `adrkit.spatial_discretizations`
    entry-point name. The mapping form accepts `method`, optional `parameters` and
    optional positive integer `version`. The factory receives
    `factory(bounds, spacing, **parameters)` with both lengths divided by
    `coordinate_scale`. It returns a mesh with `assemble(model, *, time_steps)`.

    The assembled nodal space supplies size, xy, initial_state, positive
    spatial_quadrature_weights, dt, boundary_condition and load (nonnegative
    with unit quadrature mass for a point source, otherwise None). It exposes units when ADRUnits
    are specified. The chosen time integrator defines its operator contract.
    """
    parameters = {}
    requested_version = None
    if isinstance(method, Mapping):
        if "method" not in method or set(method) - {"method", "parameters", "version"}:
            raise ValueError(
                "Expected spatial settings with method, optional parameters and version"
            )
        parameters = method.get("parameters", {})
        if not isinstance(parameters, Mapping) or any(not isinstance(k, str) for k in parameters):
            raise ValueError("Spatial method parameters must be a mapping with string keys")
        if "version" in method:
            requested_version = method["version"]
            if type(requested_version) is not int or requested_version < 1:
                raise ValueError("Spatial method version must be a positive integer")
        method = method["method"]
    bounds = real_array(bounds, name="rectangular bounds")
    if bounds.shape != (4,) or np.any(bounds[::2] >= bounds[1::2]):
        raise ValueError("Expected four finite bounds increasing on each axis")
    spacing = real_scalar(spacing, name="spacing")
    coordinate_scale = real_scalar(coordinate_scale, name="coordinate_scale")
    if min(spacing, coordinate_scale) <= 0:
        raise ValueError("Grid spacing and coordinate scale must be positive finite scalars")
    with np.errstate(over="ignore", under="ignore"):
        scaled = bounds / coordinate_scale
        step = spacing / coordinate_scale
    if (
        not np.all(np.isfinite(scaled))
        or not np.isfinite(step)
        or step <= 0
        or np.any(scaled[::2] >= scaled[1::2])
    ):
        raise ValueError("Scaled grid bounds and spacing must remain finite and resolved")
    scaled = tuple(scaled.tolist())
    if not isinstance(method, str) or method != RectangleUpwind.method:
        factory = method
        if not callable(factory):
            from ._discretization import external_factory

            factory = external_factory(
                method, group="adrkit.spatial_discretizations", label="spatial discretization"
            )
        mesh = factory(scaled, step, **parameters)
        if not callable(getattr(mesh, "assemble", None)):
            raise TypeError(
                "A spatial factory must return a mesh with assemble(model, *, time_steps)"
            )
        if requested_version is not None and getattr(mesh, "version", None) != requested_version:
            raise ValueError("Requested spatial method version differs from the implementation")
        return _ExternalMesh(mesh, scaled)
    if parameters or requested_version not in (None, RectangleUpwind.version):
        raise ValueError("rectangle-upwind version 1 accepts no additional parameters")
    intervals = np.diff(bounds.reshape(2, 2), axis=1).ravel() / spacing
    counts = np.rint(intervals)
    if (
        not np.isfinite(intervals).all()
        or np.any(counts < 4)
        or not np.allclose(intervals, counts, rtol=0, atol=1e-10)
    ):
        raise ValueError("The spacing must partition both sides into at least four intervals")
    return RectangleUpwind(
        scaled,
        tuple(int(count) - 1 for count in counts),
    )
