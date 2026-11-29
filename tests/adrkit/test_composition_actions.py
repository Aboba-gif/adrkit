"""Public composition, selection and derivative capabilities."""

from types import SimpleNamespace

import numpy as np
import pytest

from adrkit.config.composition import build_identity
from adrkit.contracts import MapCapabilities
from adrkit.errors import CapabilityError
from adrkit.inverse.objectives import compose_maps
from adrkit.maps import map_from_functions
from adrkit.predictions import SelectedPrediction
from adrkit.selection import Selection
from adrkit.spaces import ArraySpace, matrix_map
from adrkit.state_maps import state_map_from_solver


def axes():
    return ArraySpace((2,), axes=("x",), coordinates=((0, 1),), units="1")


def test_selection_uses_the_declared_providers_and_preserves_the_analytic_rows():
    space = axes()
    matrix = matrix_map([[2, 0], [0, 3]], domain=space, codomain=space)
    selected = SelectedPrediction(matrix, [1]).capabilities()
    np.testing.assert_array_equal(selected([1, 2]), [6])
    np.testing.assert_array_equal(selected.apply_jvp([0, 0], [1, 2]), [6])
    np.testing.assert_array_equal(selected.apply_vjp([0, 0], [2]), [0, 6])
    np.testing.assert_array_equal(selected.jacobian.jacobian([0, 0]), [[0, 3]])
    forward = MapCapabilities(matrix.predict, space, space)
    limited = SelectedPrediction(forward, [0]).capabilities()
    assert limited.jvp is limited.vjp is limited.jacobian is None
    with pytest.raises(CapabilityError):
        limited.apply_jvp([0, 0], [1, 2])


def test_standalone_identity_and_selection_reject_invalid_coordinates():
    space = axes()
    mapping = build_identity({}, space)
    for operation in (
        lambda: mapping([3]),
        lambda: mapping.apply_jvp([0, 0], [1j, 2]),
        lambda: mapping.apply_vjp([0, 0], np.ma.array([1, 100], mask=[False, True])),
        lambda: Selection(np.ma.array([0, 1], mask=[True, False]), space),
    ):
        with pytest.raises((TypeError, ValueError)):
            operation()


def test_selection_respects_a_model_with_separate_capability_providers():
    space = axes()
    matrix = matrix_map([[2, 0], [0, 3]], domain=space, codomain=space)
    model = SimpleNamespace(domain=space, codomain=space, capabilities=lambda: matrix)
    selected = SelectedPrediction(model, [1]).capabilities()
    np.testing.assert_array_equal(selected([1, 2]), [6])
    np.testing.assert_array_equal(selected.apply_vjp([0, 0], [2]), [0, 6])


def test_derivatives_do_not_evaluate_the_last_forward_model():
    space = axes()

    def forbidden(x):
        pytest.fail("derivative evaluated the final forward model")

    last = map_from_functions(
        domain=space,
        codomain=space,
        predict=forbidden,
        jvp=lambda x, h: 2 * h,
        vjp=lambda x, z: 2 * z,
        jacobian=lambda x: 2 * np.eye(2),
    )
    composed = compose_maps(build_identity({}, space), last)
    x = np.ones(2)
    np.testing.assert_array_equal(composed.apply_jvp(x, x), 2 * x)
    np.testing.assert_array_equal(composed.apply_vjp(x, x), 2 * x)
    np.testing.assert_array_equal(composed.jacobian.jacobian(x), 2 * np.eye(2))


@pytest.mark.parametrize("method", ["matvec", "rmatvec"])
def test_linearized_solver_preserves_masks(method):
    space = axes()
    mapped = state_map_from_solver(
        domain=space,
        codomain=space,
        solve=lambda x: x,
        states=lambda t: t,
        jvp=lambda t, h: h,
        vjp=lambda t, z: z,
    )
    op = mapped.predict.linear_operator(np.zeros(2))
    with pytest.raises(ValueError, match="masked"):
        getattr(op, method)(np.ma.array([1, 100], mask=[False, True]))
