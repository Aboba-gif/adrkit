"""Значения нескольких CSV, маски, точное происхождение строк и проверка их идентификаторов."""

import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from timeseries.contracts import DataContractError, DuplicateObservationError, conceal
from timeseries.data import build_data
from timeseries.features import calendar_features
from timeseries.imputation import build_imputer
from timeseries.metrics import evaluate_metrics


def counter_csv(csv_case, baseline, middle):
    specs, layout = csv_case()
    layout.update(sites=["Z"], stop="2020-01-01 03:00:00")
    path = Path(specs[0]["path"])
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "site", "value"])
        for hour, value in enumerate([baseline, middle, baseline]):
            writer.writerow([f"2020-01-01 {hour:02d}:00:00", "Z", value])
    return build_data(specs, panel_spec=layout)


@pytest.mark.parametrize(
    "token",
    ["9007199254740993", "-9007199254740993", "9007199254740993.0", "9.007199254740993E15"],
)
def test_csv_rejects_unrepresentable_integral_value_with_row_and_channel(csv_case, token):
    source = counter_csv(csv_case, 2**53, token)
    with pytest.raises(DataContractError, match="row_number=3.*channel='x'.*exactly in float64"):
        source.load()


@pytest.mark.parametrize("baseline,step", [(2**53 - 1, 1), (2**53, 2), (-(2**53), -2)])
def test_csv_counter_holdout_keeps_the_true_nonzero_error(csv_case, baseline, step):
    panel = counter_csv(csv_case, baseline, baseline + step).load().panel
    hidden = np.zeros(panel.values.shape, dtype=bool)
    hidden[1] = True
    inputs, truth = conceal(
        panel,
        artificial_mask=hidden,
        mit_mask=np.zeros_like(hidden),
        protocol_id="counter",
        population_id="hourly",
        population_kind="test",
    )
    method = build_imputer({"kind": "linear", "parameters": {"edge_policy": "nearest"}})
    score = evaluate_metrics(truth, method.predict(inputs, fitted=method.no_fit_state))
    assert score["scored"] == 1 and score["rmse"] == abs(step) and score["bias"] == -step


@pytest.mark.parametrize("delimiter", ["\t", " "])
def test_whitespace_csv_delimiter_preserves_timestamp_and_values(csv_case, delimiter):
    specs, panel = csv_case()
    path = Path(specs[0]["path"])
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    with path.open("w", newline="") as handle:
        csv.writer(handle, delimiter=delimiter).writerows(rows)
    specs[0]["format"]["parameters"]["separator"] = delimiter
    loaded = build_data(specs, panel_spec=panel).load().panel
    np.testing.assert_array_equal(loaded.values[:, 0, 0], [10, np.nan, 14, 16])


@pytest.mark.parametrize("shards", [1, 3, 7])
@pytest.mark.parametrize("reverse", [False, True])
def test_csv_partition_order_does_not_change_panel(csv_case, shards, reverse):
    specs, panel = csv_case(shards)
    if reverse:
        specs.reverse()
    result = build_data(specs, panel_spec=panel).load()
    expected = np.array([[10, 1], [np.nan, np.nan], [14, 5], [16, 7.0]])[:, :, None]
    np.testing.assert_array_equal(result.panel.values, expected)
    np.testing.assert_array_equal(result.panel.original_observed, np.isfinite(expected))
    assert not result.panel.row_present[1, 0, 0]  # Строка отсутствует.
    assert result.panel.raw_missing[1, 1, 0]  # Строка присутствует с пустым значением.
    assert len(result.panel.row_origins) == 7
    by_id = {s["id"]: s for s in specs}
    for entry in result.panel.row_origins:
        source = by_id[entry.row.source_id]
        with Path(source["path"]).open(newline="") as stream:
            raw = list(csv.reader(stream))[entry.row.row_number - 1]
        assert raw == [entry.row.raw_time, entry.row.site, entry.row.raw_value]


def test_inert_data_builder_reads_current_csv_and_keeps_its_own_spec(csv_case):
    specs, panel = csv_case()
    assembly = build_data(specs, panel_spec=panel)
    specs[0]["units"]["x"] = "changed"
    path = Path(assembly.specs[0].to_dict()["path"])
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "2020-01-01 00:00:00,A,1", "2020-01-01 00:00:00,A,2"
        ),
        encoding="utf-8",
    )
    result = assembly.load()
    assert result.panel.values[0, 1, 0] == 2.0
    assert assembly.specs[0].to_dict()["units"]["x"] == "ug/m3"


@pytest.mark.parametrize("frequency", ["1D", "24h", "1 days 00:00:00"])
def test_daily_csv_uses_elapsed_hours_over_dst(csv_case, frequency):
    specs, panel = csv_case()
    clock = dict(
        clock="localized", timezone="Europe/Berlin", origin="2025-03-29", frequency=frequency
    )
    panel.update(clock, sites=["A"], start="2025-03-29", stop="2025-04-01 01:00")
    specs[0]["time"].update(clock)
    specs[0]["time"]["frequency"] = "24h"
    dates = ["2025-03-29 00:00:00", "2025-03-30 00:00:00", "2025-03-31 01:00:00"]
    with Path(specs[0]["path"]).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "site", "value"])
        writer.writerows((date, "A", value) for value, date in enumerate(dates))
    loaded = build_data(specs, panel_spec=panel).load().panel
    assert [stamp.strftime("%Y-%m-%d %H:%M:%S") for stamp in loaded.times] == dates
    assert loaded.times[2] - loaded.times[1] == pd.Timedelta(hours=24)
    np.testing.assert_array_equal(loaded.values[:, 0, 0], [0, 1, 2])
    empty = np.zeros_like(loaded.original_observed)
    masked, _ = conceal(
        loaded,
        artificial_mask=empty,
        mit_mask=empty,
        protocol_id="dst",
        population_id="daily",
        population_kind="export",
    )
    np.testing.assert_array_equal(
        calendar_features(["hour"]).transform(masked).values[:, 0, 0], [0, 0, 1]
    )


def autumn_panel(csv_case, rows, *, policy="shift"):
    specs, panel = csv_case()
    clock = dict(clock="localized", timezone="Europe/Berlin", origin="2025-10-26 01:00:00")
    panel.update(clock, start=clock["origin"], stop="2025-10-26 04:00:00", sites=["A", "B"])
    specs[0]["time"].update(clock, dst_policy=policy)
    specs[0]["route"] = "quarantine"
    with Path(specs[0]["path"]).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "site", "value"])
        writer.writerows(
            (f"2025-10-26 {hour:02d}:00:00", site, value) for hour, site, value in rows
        )
    return build_data(specs, panel_spec=panel).load()


@pytest.mark.parametrize("interleaved", [False, True])
def test_inference_uses_each_sites_sequence_during_autumn_fold(csv_case, interleaved):
    a = [(1, "A", 10), (2, "A", 11), (2, "A", 12), (3, "A", 13)]
    b = [(1, "B", 20), (2, "B", 21), (2, "B", 22), (3, "B", 23)]
    rows = [row for pair in zip(a, b) for row in pair] if interleaved else a + b
    panel = autumn_panel(csv_case, rows).panel
    np.testing.assert_array_equal(panel.values[:, :, 0], [[10, 20], [11, 21], [12, 22], [13, 23]])
    assert [stamp.tz_convert("UTC").hour for stamp in panel.times] == [23, 0, 1, 2]
    for accepted in panel.row_origins:
        _, site, value = rows[accepted.row.row_number - 2]
        assert accepted.row.site == site
        assert panel.values[accepted.index] == value


@pytest.mark.parametrize("first,second", [("A", "B"), ("B", "A")])
def test_lone_repeated_hours_from_different_sites_are_ambiguous(csv_case, first, second):
    with pytest.raises(DataContractError, match="DST"):
        autumn_panel(csv_case, [(2, first, 10), (2, second, 20)])


def test_drop_quarantines_both_sites_ambiguous_observations(csv_case):
    loaded = autumn_panel(
        csv_case, [(1, "A", 5), (1, "B", 7), (2, "A", 10), (2, "B", 20)], policy="drop"
    )
    assert [record.row.site for record in loaded.quarantine] == ["A", "B"]
    assert np.isnan(loaded.panel.values[1:3, :, 0]).all()


@pytest.mark.parametrize("failure", ["duplicate_id", "units", "clock", "unknown"])
def test_data_contract_rejects_ambiguous_inputs(csv_case, failure):
    specs, panel = csv_case()
    if failure == "duplicate_id":
        specs.append(deepcopy(specs[0]))
    elif failure == "units":
        specs[0]["units"]["x"] = "mg/m3"
    elif failure == "clock":
        specs[0]["time"]["frequency"] = "30min"
    else:
        specs[0]["silently_fill"] = True
    with pytest.raises(DataContractError):
        build_data(specs, panel_spec=panel)


def test_cross_file_duplicate_is_not_arbitrarily_deduplicated(csv_case, tmp_path):
    specs, panel = csv_case()
    second = deepcopy(specs[0])
    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_bytes(Path(second["path"]).read_bytes())
    second.update(id="second", path=str(duplicate))
    with pytest.raises(DuplicateObservationError):
        build_data([*specs, second], panel_spec=panel).load()
