"""Public JSON assembly with compact metrics, selections and action-specific options."""

import json
from pathlib import Path

import numpy as np
import pytest

from adrkit.config.composition import assemble, load
from adrkit.errors import ConfigError


@pytest.fixture
def document():
    path = Path(__file__).resolve().parents[2] / "examples" / "configuration.json"
    return json.loads(path.read_text(encoding="utf-8"))


def from_document(tmp_path, document):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return load([path])


@pytest.mark.parametrize("rows", [None, [4, 1]])
def test_json_preserves_the_source_jacobian(tmp_path, document, rows):
    science = document["science"]
    expected = np.array([[1, 0, 0], [0.5, 0.5, 0], [0, 1, 0], [0, 0.5, 0.5], [0, 0, 1]])
    if rows is not None:
        science["observation"] = {"kind": "selection", "parameters": {"indices": rows}}
        science["target"] = [science["target"][i] for i in rows]
        expected = expected[rows]
    science["covariance"] = [1] * len(expected)
    science["coefficient_metric"] = [1, 4, 9]
    assembled = assemble(from_document(tmp_path, document))
    mapping = assembled.prediction
    np.testing.assert_array_equal(mapping.jacobian.jacobian(assembled.initial), expected)
    np.testing.assert_array_equal(assembled.coefficient_metric.gram, np.diag([1, 4, 9]))
    np.testing.assert_array_equal(mapping([2, 3, 4]), expected @ [2, 3, 4])


@pytest.mark.parametrize(
    "action,required", [("score", None), ("sensitivity", "sensitivity"), ("solve", "optimizer")]
)
def test_only_the_selected_action_requires_its_options(tmp_path, document, action, required):
    science = document["science"]
    science["action"] = action
    for field in ("optimizer", "sensitivity"):
        if field != required:
            del science[field]
    assemble(from_document(tmp_path, document))
    if required:
        del science[required]
        with pytest.raises(ConfigError, match=required):
            from_document(tmp_path, document)


def test_integer_and_float_bounds_have_the_same_scientific_identity(tmp_path, document):
    first = from_document(tmp_path, document).science_identity.to_bytes()
    document["science"]["bounds"][0][0] = 0.0
    assert from_document(tmp_path, document).science_identity.to_bytes() == first


def test_unordered_layers_and_overrides_are_rejected(tmp_path, document):
    from_document(tmp_path, document)
    path = tmp_path / "config.json"
    with pytest.raises(ConfigError, match="ordered"):
        load({path})
    with pytest.raises(ConfigError, match="ordered"):
        load([path], overrides={'/science/action="score"'})
