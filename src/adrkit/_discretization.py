"""Numerical inputs and provider lookup shared by spatial and temporal discretizations."""

from importlib.metadata import entry_points

import numpy as np

from ._numeric import real_array


def transport_coefficients(theta):
    values = real_array(theta, name="diffusion, velocity and growth")
    if values.shape != (4,) or values[0] <= 0:
        raise ValueError("Expected (D, vx, vy, alpha) with positive diffusion")
    return values


def transport_bounds(bounds):
    box = real_array(bounds, name="transport bounds")
    if box.shape != (3, 2) or np.any(box[:, 0] > box[:, 1]) or box[0, 0] <= 0:
        raise ValueError("Expected finite ordered bounds for diffusion and the two velocities")
    return box


def declares_for(space, name, *methods):
    """Whether a hook is declared alongside or below the methods whose behavior it describes."""
    namespaces = (getattr(space, "__dict__", {}), *(vars(cls) for cls in type(space).__mro__))
    for namespace in namespaces:
        if name in namespace:
            return True
        if any(method in namespace for method in methods):
            return False
    return False


def external_factory(method, *, group, label):
    if not isinstance(method, str) or not method or method.strip() != method:
        raise ValueError(f"Expected a nonempty {label} name or a factory")
    providers = tuple(entry_points(group=group, name=method))
    if not providers:
        raise ValueError(f"Unknown {label} {method!r}")
    if len(providers) != 1:
        raise ValueError(f"Multiple providers for {label} {method!r} in {group}")
    factory = providers[0].load()
    if not callable(factory):
        raise TypeError(f"The provider for {label} {method!r} must be a factory")
    return factory
