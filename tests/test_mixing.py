"""Mixing several sources into one weighted, shuffled dataset."""

from __future__ import annotations

import pickle  # ruff: ignore[suspicious-pickle-import]
from collections import Counter
from typing import TYPE_CHECKING, TypedDict, cast, override

import numpy as np
import pytest

from prejectory import ExecutionRequest, run
from prejectory.io import DatasetReader, MixedDataset, MixedSampler, MixSource, SceneRecord
from tests.support import demo_descriptor

if TYPE_CHECKING:
    from pathlib import Path

    from prejectory.datasets import DatasetDescriptor


class _SamplingOptions(TypedDict, total=False):
    weights: list[float]
    counts: list[int]
    epoch_size: int


class _Tagged(DatasetReader[SceneRecord]):
    """Reader whose records are `(name, index)` tags, so tests can see where reads land."""

    def __init__(self, name: str, size: int) -> None:
        self.name: str = name
        self.size: int = size

    @override
    def __len__(self) -> int:
        return self.size

    @override
    def __getitem__(self, at: int) -> SceneRecord:
        if not 0 <= at < self.size:
            raise IndexError(at)
        # Tags stand in for records; only their identity matters here.
        return cast("SceneRecord", cast("object", (self.name, at)))


def _sources(dataset: MixedDataset, indices: list[int]) -> Counter[int]:
    return Counter(dataset.locate(at)[0] for at in indices)


def test_indexes_sources_back_to_back() -> None:
    dataset = MixedDataset([_Tagged("a", 3), _Tagged("b", 0), _Tagged("c", 2)])
    assert len(dataset) == 5
    assert [dataset[i] for i in range(5)] == [
        ("a", 0),
        ("a", 1),
        ("a", 2),
        ("c", 0),
        ("c", 1),
    ]
    assert dataset[-1] == ("c", 1)
    assert dataset.locate(3) == (2, 0)
    with pytest.raises(IndexError):
        _ = dataset[5]


def test_unweighted_epoch_visits_every_record_once() -> None:
    dataset = MixedDataset([_Tagged("a", 7), _Tagged("b", 5)])
    sampler = MixedSampler(dataset, seed=3)
    indices = list(sampler)
    assert len(sampler) == 12
    assert sorted(indices) == list(range(12))
    assert indices != list(range(12))


def test_ordered_epoch_keeps_source_order() -> None:
    dataset = MixedDataset([_Tagged("a", 3), _Tagged("b", 2)])
    assert list(MixedSampler(dataset, shuffle=False)) == [0, 1, 2, 3, 4]


def test_counts_set_the_number_of_visits_per_source() -> None:
    dataset = MixedDataset([_Tagged("a", 10), _Tagged("b", 4), _Tagged("c", 100), _Tagged("d", 8)])
    sampler = MixedSampler(dataset, counts=[10, 10, 30, 0], seed=1)
    assert sampler.epoch_sizes == (10, 10, 30, 0)
    indices = list(sampler)
    assert len(indices) == 50
    assert _sources(dataset, indices) == {0: 10, 1: 10, 2: 30}

    # A repeated source shows every record twice plus two distinct extras.
    counts = Counter(dataset.locate(at)[1] for at in indices if dataset.locate(at)[0] == 1)
    assert sorted(counts.values()) == [2, 2, 3, 3]
    # A subsampled source draws distinct records.
    subsampled = [at for at in indices if dataset.locate(at)[0] == 2]
    assert len(set(subsampled)) == 30


def test_subsampled_source_changes_with_epoch_and_is_reproducible() -> None:
    dataset = MixedDataset([_Tagged("a", 1000)])
    sampler = MixedSampler(dataset, counts=[50], seed=5)
    first = list(sampler)
    assert list(sampler) == first
    assert list(MixedSampler(dataset, counts=[50], seed=5)) == first
    sampler.set_epoch(1)
    assert set(sampler) != set(first)
    assert list(MixedSampler(dataset, counts=[50], seed=6)) != first


@pytest.mark.parametrize("weight", [0.5, 2.0])
def test_equal_weights_balance_unequal_sources(weight: float) -> None:
    dataset = MixedDataset([_Tagged("large", 16), _Tagged("small", 4)])
    sampler = MixedSampler(dataset, weights=[weight, weight])
    assert len(dataset) == 20
    assert sampler.epoch_sizes == (10, 10)
    assert _sources(dataset, list(sampler)) == {0: 10, 1: 10}


def test_relative_weights_round_and_exclude_zero_weight_sources_from_budget() -> None:
    dataset = MixedDataset([
        _Tagged("a", 3),
        _Tagged("b", 3),
        _Tagged("c", 4),
        _Tagged("skip", 100),
    ])
    sampler = MixedSampler(dataset, weights=[1, 1, 2, 0])
    assert sampler.epoch_sizes == (3, 2, 5, 0)
    assert _sources(dataset, list(sampler)) == {0: 3, 1: 2, 2: 5}


def test_explicit_epoch_size_sets_the_weighted_budget() -> None:
    dataset = MixedDataset([_Tagged("a", 7), _Tagged("b", 11)])
    sampler = MixedSampler(dataset, weights=[3, 1], epoch_size=20_000)
    assert sampler.epoch_sizes == (15_000, 5_000)
    assert len(sampler) == 20_000
    assert _sources(dataset, list(sampler)) == {0: 15_000, 1: 5_000}


def test_zero_weights_allow_an_empty_epoch() -> None:
    dataset = MixedDataset([_Tagged("empty", 0), _Tagged("skipped", 10)])
    sampler = MixedSampler(dataset, weights=[0, 0])
    assert sampler.epoch_sizes == (0, 0)
    assert list(sampler) == []


def test_sampler_and_dataset_pickle_for_workers() -> None:
    dataset = MixedDataset([_Tagged("a", 4), _Tagged("b", 3)])
    sampler = MixedSampler(dataset, counts=[4, 6], seed=4)
    restored = pickle.loads(pickle.dumps(sampler))  # ruff: ignore[suspicious-pickle-usage]
    assert list(restored) == list(sampler)
    copy = pickle.loads(pickle.dumps(dataset))  # ruff: ignore[suspicious-pickle-usage]
    assert [copy[i] for i in range(len(copy))] == [dataset[i] for i in range(len(dataset))]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"weights": [1], "counts": [3]}, "either weights or counts"),
        ({"epoch_size": 3}, "epoch_size requires weights"),
        ({"counts": [3], "epoch_size": 3}, "epoch_size requires weights"),
        ({"weights": []}, "one weight per source"),
        ({"counts": [1, 2]}, "one count per source"),
        ({"counts": [-1]}, "non-negative"),
        ({"weights": [-1]}, "non-negative"),
        ({"weights": [float("inf")]}, "finite"),
        ({"weights": [1], "epoch_size": -1}, "non-negative"),
        ({"weights": [0], "epoch_size": 1}, "at least one positive weight"),
    ],
)
def test_sampler_rejects_invalid_options(kwargs: _SamplingOptions, message: str) -> None:
    dataset = MixedDataset([_Tagged("a", 3)])
    with pytest.raises(ValueError, match=message):
        _ = MixedSampler(dataset, **kwargs)


def test_split_requires_an_export_path() -> None:
    with pytest.raises(ValueError, match="export path"):
        _ = MixSource(_Tagged("a", 3), split="train")


def test_dataset_requires_a_source() -> None:
    with pytest.raises(ValueError, match="at least one source"):
        _ = MixedDataset([])


def test_empty_source_cannot_receive_samples() -> None:
    dataset = MixedDataset([_Tagged("a", 0)])
    with pytest.raises(ValueError, match="is empty but has a positive count"):
        _ = MixedSampler(dataset, counts=[3])
    with pytest.raises(ValueError, match="is empty but has a positive weight"):
        _ = MixedSampler(dataset, weights=[1])


def _lookup(descriptor: DatasetDescriptor) -> object:
    def lookup(_name: str) -> DatasetDescriptor:
        return descriptor

    return lookup


def test_mixes_export_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("prejectory.runtime.api.get_dataset", _lookup(demo_descriptor()))
    source = tmp_path / "input"
    source.mkdir()
    exports = [
        run(
            ExecutionRequest(
                dataset="demo",
                input_dir=source,
                output_dir=tmp_path / name,
                storage_backend="packed",
            )
        ).output_dir
        for name in ("first", "second")
    ]
    dataset = MixedDataset([
        exports[0],
        MixSource(exports[1], split="unsplit"),
    ])
    assert len(dataset) == 2
    sampler = dataset.sampler(weights=[1, 3], epoch_size=4, seed=0)
    assert sampler.epoch_sizes == (1, 3)
    indices = list(sampler)
    assert sorted(indices) == [0, 1, 1, 1]
    record = dataset[indices[0]]
    assert isinstance(record, SceneRecord)
    assert record.features.dtype == np.float32
