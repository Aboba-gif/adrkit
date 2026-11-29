"""Физические каналы, недоступные контрольные значения и внешние метрики заданы явно."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from timeseries.contracts import (
    DataContractError,
    NetworkPanel,
    PanelSpec,
    closed,
    conceal,
    result_from_inputs,
)
from timeseries.metrics import (
    MetricFamily,
    MetricSet,
    build_metrics,
    evaluate_metrics,
    metric_from_function,
)
from timeseries.pipeline import Population, build_pipeline, evaluate_prediction


def population(channels=("temperature", "pressure"), units=None):
    units = units or {"temperature": "degC", "pressure": "hPa"}
    spec = PanelSpec(
        dict(
            start="2020-01-01 00:00",
            stop="2020-01-01 04:00",
            frequency="1h",
            origin="2020-01-01 00:00",
            clock="naive",
            timezone=None,
            calendar="proleptic_gregorian",
            sites=["lab-west", "lab-east"],
            channels=list(channels),
            units={name: units[name] for name in channels},
        )
    )
    values = np.zeros((4, 2, len(channels)))
    for j, name in enumerate(channels):
        values[:, :, j] = np.arange(4)[:, None] - 8 if name == "temperature" else 1000
    observed = np.ones_like(values, dtype=bool)
    panel = NetworkPanel(
        spec,
        tuple(pd.date_range("2020-01-01", periods=4, freq="1h")),
        values,
        observed,
        observed,
        ~observed,
    )
    hide = np.zeros_like(observed)
    hide[1:3] = True
    inputs, truth = conceal(
        panel,
        artificial_mask=hide,
        mit_mask=np.zeros_like(hide),
        protocol_id="generic",
        population_id="heldout",
        population_kind="test",
    )
    prediction = values.copy()
    prediction[hide] += np.broadcast_to(np.arange(1, len(channels) + 1), values.shape)[hide]
    result = result_from_inputs(inputs, prediction)
    return Population(inputs, truth), result


def test_errors_have_channel_site_units_without_mixed_rmse():
    pop, result = population()
    report = evaluate_prediction(pop, result)
    assert report["rmse"] is None and report["unit"] is None
    assert report["requested"] == report["scored"] == 8
    rows = {row["channel"]: row for row in report["by_channel"]}
    assert rows["temperature"]["rmse"] == 1 and rows["temperature"]["unit"] == "degC"
    assert rows["pressure"]["rmse"] == 2 and rows["pressure"]["metric_units"]["bias"] == "hPa"
    assert [(r["channel"], r["site"]) for r in report["by_site_channel"]] == [
        ("temperature", "lab-west"),
        ("temperature", "lab-east"),
        ("pressure", "lab-west"),
        ("pressure", "lab-east"),
    ]


def test_equal_unit_labels_do_not_pool_distinct_channels():
    pop, result = population(units={"temperature": "unknown", "pressure": "unknown"})
    assert evaluate_prediction(pop, result)["rmse"] is None


def test_single_channel_retains_exact_previous_flat_arithmetic():
    pop, result = population(("temperature",))
    scored = pop.truth.target_mask & np.isfinite(pop.truth.values) & result.availability
    error = result.prediction[scored] - pop.truth.values[scored]
    report = evaluate_prediction(pop, result)
    assert report["rmse"] == float(np.sqrt(np.mean(error**2)))
    assert report["mae"] == float(np.mean(np.abs(error)))
    assert report["bias"] == float(np.mean(error))


@pytest.mark.parametrize("magnitude", [1e-170, 1e160, np.finfo(float).max])
def test_rmse_of_one_error_is_its_magnitude(magnitude):
    assert build_metrics().score([magnitude], [0.0])["rmse"] == magnitude


@pytest.mark.parametrize("dtype,base", [(np.int64, 2**53), (np.uint64, 2**64 - 8)])
def test_counter_residuals_are_subtracted_before_rounding(dtype, base):
    targets = np.array([base, base + 4], dtype=dtype)
    pred = targets + 1
    metrics = build_metrics(
        [{"kind": kind, "parameters": {}} for kind in ("rmse", "mae", "bias", "mse")]
    )
    assert metrics.score(targets, pred) == dict(rmse=1, mae=1, bias=1, mse=1)
    assert metrics.score(pred, targets)["bias"] == -1


def test_integer_counter_compared_to_float_or_opposite_signedness():
    a = np.array([2**63], dtype=np.uint64)
    b = np.array([2**63 - 1], dtype=np.int64)
    assert build_metrics().score(a, b) == dict(rmse=1, mae=1, bias=-1)
    assert build_metrics().score(a.astype(float), b) == dict(rmse=1, mae=1, bias=-1)


def test_user_max_error_receives_float64_for_exact_uint64_in_both_directions():
    def max_error(target, prediction):
        assert target.dtype == prediction.dtype == np.dtype("float64")
        assert not target.flags.writeable and not prediction.flags.writeable
        return np.max(np.abs(prediction - target))

    metric = metric_from_function("max_error", max_error, unit="channel")
    y = np.array([2**53 + 4], dtype=np.uint64)
    p = np.array([2**53 + 2], dtype=np.uint64)
    assert metric.score(y, p) == metric.score(p, y) == 2


def test_user_metric_rejects_unrepresentable_visible_counter_before_callback():
    metric = metric_from_function(
        "max_error", lambda *args: pytest.fail("rounded inputs"), unit="channel"
    )
    y = np.array([2**53 + 3], dtype=np.uint64)
    with pytest.raises(DataContractError, match="target.*exactly in float64"):
        metric.score(y, [0.0])
    assert metric.score(np.ma.array(y, mask=True), [0.0]) is None


@pytest.mark.parametrize("kind", ["i", "u", "f"])
def test_signed_mean_preserves_unit_after_cancellation(kind):
    n = 2**53
    if kind == "f":
        target = np.array([0.0, -1.0, n])
        prediction = np.array([n, 0.0, 0.0])
    else:
        dtype = np.int64 if kind == "i" else np.uint64
        target = np.array([0, n], dtype=dtype)
        prediction = np.array([n + 1, 0], dtype=dtype)
    bias = build_metrics([{"kind": "bias", "parameters": {}}])
    for order in (slice(None), slice(None, None, -1)):
        assert bias.score(target[order], prediction[order])["bias"] == 1 / len(target)


def test_bias_retains_increment_within_a_residual_and_handles_overflowing_sum():
    bias = build_metrics([{"kind": "bias", "parameters": {}}])
    assert bias.score([-1.0, 1e16], [1e16, 0.0])["bias"] == 0.5
    limit = np.finfo(float).max
    assert bias.score([-limit, limit, 0.0], [limit, limit, 0.0])["bias"] == (limit / 3) * 2
    assert bias.score([np.uint64(2**63 + 1)], [float(2**63)])["bias"] == -1


def test_metrics_reject_other_holdout_even_when_it_hides_all_scored_points():
    pop, result = population()
    smaller = pop.truth.target_mask.copy()
    smaller[1] = False
    panel = NetworkPanel(
        pop.inputs.spec,
        pop.inputs.times,
        np.where(pop.inputs.visible, pop.inputs.values, pop.truth.values),
        pop.inputs.row_present,
        pop.inputs.original_observed,
        ~pop.inputs.original_observed,
    )
    inputs, truth = conceal(
        panel,
        artificial_mask=smaller,
        mit_mask=np.zeros_like(smaller),
        protocol_id=pop.inputs.protocol_id,
        population_id=pop.inputs.population_id,
        population_kind=pop.inputs.population_kind,
    )
    with pytest.raises(DataContractError, match="holdout"):
        evaluate_metrics(truth, result)
    with pytest.raises(DataContractError, match="holdout"):
        evaluate_metrics(pop.truth, result_from_inputs(inputs, panel.values))
    # Explicit truth from an older client still rejects a visible control answer.
    with pytest.raises(DataContractError, match="hidden"):
        evaluate_metrics(
            replace(pop.truth, visible_mask=None), result_from_inputs(inputs, panel.values)
        )


def test_panel_rejects_a_visible_counter_that_would_lose_one_event():
    pop, _ = population()
    template = pop.inputs
    observed = np.ones(template.values.shape, dtype=bool)
    counters = np.full(observed.shape, 2**53, dtype=np.int64)
    counters[0] += 1
    with pytest.raises(DataContractError, match="exactly in float64"):
        NetworkPanel(template.spec, template.times, counters, observed, observed, ~observed)
    observed[0] = False
    panel = NetworkPanel(
        template.spec,
        template.times,
        np.ma.array(counters, mask=~observed),
        np.ones_like(observed),
        observed,
        ~observed,
    )
    assert np.isnan(panel.values[0]).all()
    assert np.all(panel.values[1:] == 2**53)


def test_grouped_metrics_intersect_availability_once():
    pop, result = population()
    calls = []

    class CountAvailability(np.ndarray):
        def __and__(self, other):
            if other is result.availability:
                calls.append(other)
            return np.asarray(self) & other

    # Instrument only the target mask so per-group operations on sliced
    # arrays are unaffected.
    object.__setattr__(pop.truth, "target_mask", pop.truth.target_mask.view(CountAvailability))
    report = evaluate_metrics(pop.truth, result)
    assert len(calls) == 1
    assert report["available"] == sum(row["available"] for row in report["by_site_channel"])


def test_one_overflowing_difference_has_representable_average_and_rmse():
    m = np.finfo(float).max
    scores = build_metrics().score([-m, 0, 0, 0], [m, 0, 0, 0])
    assert scores == {"rmse": m, "mae": 0.5 * m, "bias": 0.5 * m}


def test_mean_metrics_handle_a_large_sum_of_finite_errors():
    m = np.finfo(float).max
    assert build_metrics().score([0, 0], [m, m]) == {"rmse": m, "mae": m, "bias": m}


def test_missing_truth_and_abstentions_are_counted_separately():
    pop, result = population(("temperature",))
    values = pop.truth.values.copy()
    values[1, 0, 0] = np.nan
    truth = replace(pop.truth, values=values)
    prediction = result.prediction.copy()
    prediction[2, 1, 0] = np.nan
    result = result_from_inputs(pop.inputs, prediction)
    report = evaluate_prediction(replace(pop, truth=truth), result)
    assert (report["requested"], report["known_truth"], report["available"], report["scored"]) == (
        4,
        3,
        3,
        2,
    )


def test_empty_scores_do_not_call_custom_metric():
    pop, result = population(("temperature",))
    truth = replace(pop.truth, values=np.full_like(pop.truth.values, np.nan))
    metric = metric_from_function("never", lambda *_: pytest.fail("empty callback"), unit="1")
    report = evaluate_metrics(truth, result, metrics=MetricSet((metric,)))
    assert report["never"] is None and report["scored"] == 0


def test_callback_arrays_cannot_contaminate_later_metrics_or_originals():
    pop, result = population(("temperature",))

    def mutate(y, p):
        y.setflags(write=True)
        y[:] = 12345
        return 0

    metrics = MetricSet(
        (metric_from_function("mutator", mutate, unit="1"), *build_metrics().metrics)
    )
    report = evaluate_prediction(pop, result, metrics=metrics)
    assert report["rmse"] == 1 and pop.truth.values[1, 0, 0] == -7


def test_metric_set_scores_only_pairs_visible_in_both_vectors():
    target = np.ma.array([3, 100, 8], mask=[False, True, False])
    prediction = np.ma.array([4.0, 0.0, np.inf], mask=[False, False, True])
    assert build_metrics().score(target, prediction) == {"rmse": 1.0, "mae": 1.0, "bias": 1.0}


def test_no_overlapping_unmasked_values_skips_metric_callback():
    metric = metric_from_function("custom", lambda *_: pytest.fail("no pairs"), unit="1")
    target = np.ma.array([1.0, 2.0], mask=[True, False])
    prediction = np.ma.array([1.0, 2.0], mask=[False, True])
    assert metric.score(target, prediction) is None


@pytest.mark.parametrize("value", [np.inf, np.nan, 1j, [1], True, np.ma.array(7.0, mask=True)])
def test_invalid_callback_scalar_rejected(value):
    metric = metric_from_function("invalid", lambda *_: value, unit="1")
    with pytest.raises(DataContractError, match="finite real scalar"):
        metric.score([1.0], [2.0])


def test_custom_metric_registry_in_pipeline_with_signed_values(tmp_path):
    pop, _ = population(("temperature",))
    family = MetricFamily(
        lambda p: dict(closed(p, set())),
        lambda p: metric_from_function(
            "max_error", lambda y, prediction: np.max(np.abs(prediction - y)), unit="channel"
        ),
    )
    spec = dict(
        protocol_id="generic",
        seed=4,
        imputer={"kind": "linear", "parameters": {"edge_policy": "abstain"}},
        metrics=[{"kind": "max_error", "parameters": {}}],
    )
    pipeline = build_pipeline(spec, metric_families={"max_error": family})
    spec["metrics"][0]["kind"] = "rmse"
    output = pipeline.run(
        train=None, calibration=None, test=pop, output_root=tmp_path / "new-output"
    )
    assert output.metrics["test"]["max_error"] == 0
    assert (output.test.prediction < 0).all()
    import json

    metadata = json.loads((output.output_root / "pipeline.json").read_text())
    assert metadata["metric_configuration"][0]["kind"] == "max_error"
    assert metadata["metric_definitions"] == [{"name": "max_error", "unit": "channel"}]


def test_squared_metric_units_and_closed_configuration():
    pop, result = population(("temperature",))
    report = evaluate_prediction(
        pop, result, metrics=build_metrics([{"kind": "mse", "parameters": {}}])
    )
    assert report["mse"] == 1 and report["metric_units"]["mse"] == "(degC)^2"
    with pytest.raises(DataContractError):
        build_metrics([{"kind": "rmse", "parameters": {"unused": 1}}])
    with pytest.raises(DataContractError):
        build_metrics([{"kind": "rmse", "parameters": {}}] * 2)
    with pytest.raises(DataContractError):
        build_metrics(families={"rmse": MetricFamily(lambda p: p, lambda p: None)})


def test_float_overflow_is_explicit_and_does_not_write_a_fake_score():
    with pytest.raises(DataContractError, match="finite real scalar"):
        build_metrics().metrics[0].score([1e308], [-1e308])


@pytest.mark.parametrize("parameters", [[], {"scale": np.nan}])
def test_external_validator_must_return_a_finite_parameters_object(parameters):
    family = MetricFamily(
        lambda p: parameters, lambda p: metric_from_function("never", lambda *_: 0.0, unit="1")
    )
    with pytest.raises(DataContractError, match="parameters"):
        build_metrics([{"kind": "external", "parameters": {}}], families={"external": family})
