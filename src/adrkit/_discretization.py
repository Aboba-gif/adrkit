"""Look up the installed provider of one explicitly selected numerical method."""

from importlib.metadata import entry_points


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
