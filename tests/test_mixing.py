"""Mixing several sources into one weighted, shuffled dataset."""

from __future__ import annotations

import pickle  # ruff: ignore[suspicious-pickle-import]
from collections import Counter
from typing import TYPE_CHECKING, cast, override

import numpy as np
import pytest

from prejectory import ExecutionRequest, run
from prejectory.io import DatasetReader, MixedDataset, MixedSampler, MixSource, SceneRecord
from tests.support import demo_descriptor

if TYPE_CHECKING:
    from pathlib import Path

    from prejectory.datasets import DatasetDescriptor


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


def _mix(*sources: MixSource) -> MixedDataset:
    return MixedDataset(sources)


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


def test_repeat_and_samples_weight_each_source() -> None:
    dataset = _mix(
        MixSource(_Tagged("a", 10)),
        MixSource(_Tagged("b", 4), repeat=2.5),
        MixSource(_Tagged("c", 100), samples=30),
        MixSource(_Tagged("d", 8), repeat=0),
    )
    assert dataset.epoch_sizes == (10, 10, 30, 0)
    indices = list(MixedSampler(dataset, seed=1))
    assert len(indices) == 50
    assert _sources(dataset, indices) == {0: 10, 1: 10, 2: 30}

    # A repeated source shows every record twice plus two distinct extras.
    counts = Counter(dataset.locate(at)[1] for at in indices if dataset.locate(at)[0] == 1)
    assert sorted(counts.values()) == [2, 2, 3, 3]
    # A subsampled source draws distinct records.
    subsampled = [at for at in indices if dataset.locate(at)[0] == 2]
    assert len(set(subsampled)) == 30


def test_subsampled_source_changes_with_epoch_and_is_reproducible() -> None:
    dataset = _mix(MixSource(_Tagged("a", 1000), samples=50))
    sampler = MixedSampler(dataset, seed=5)
    first = list(sampler)
    assert list(sampler) == first
    assert list(MixedSampler(dataset, seed=5)) == first
    sampler.set_epoch(1)
    assert set(sampler) != set(first)
    assert list(MixedSampler(dataset, seed=6)) != first


def test_ranks_split_the_epoch_without_overlap() -> None:
    dataset = MixedDataset([_Tagged("a", 11), _Tagged("b", 6)])
    ranks = [MixedSampler(dataset, seed=2, num_replicas=3, rank=r) for r in range(3)]
    parts = [list(sampler) for sampler in ranks]
    assert [len(part) for part in parts] == [6, 6, 6]
    combined = [at for part in parts for at in part]
    # 17 indices padded to 18 by repeating one from the start of the epoch.
    assert set(combined) == set(range(17))
    assert len(combined) - len(set(combined)) == 1

    dropped = [
        list(MixedSampler(dataset, seed=2, num_replicas=3, rank=r, drop_last=True))
        for r in range(3)
    ]
    assert [len(part) for part in dropped] == [5, 5, 5]
    assert len({at for part in dropped for at in part}) == 15


def test_sampler_and_dataset_pickle_for_workers() -> None:
    dataset = _mix(MixSource(_Tagged("a", 4)), MixSource(_Tagged("b", 3), repeat=2))
    sampler = MixedSampler(dataset, seed=4)
    restored = pickle.loads(pickle.dumps(sampler))  # ruff: ignore[suspicious-pickle-usage]
    assert list(restored) == list(sampler)
    copy = pickle.loads(pickle.dumps(dataset))  # ruff: ignore[suspicious-pickle-usage]
    assert [copy[i] for i in range(len(copy))] == [dataset[i] for i in range(len(dataset))]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"repeat": 1.0, "samples": 3}, "either repeat or samples"),
        ({"repeat": -1.0}, "non-negative"),
        ({"repeat": float("nan")}, "finite"),
        ({"samples": -1}, "non-negative"),
        ({"split": "train"}, "export path"),
    ],
)
def test_source_rejects_invalid_weighting(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _ = MixSource(_Tagged("a", 3), **kwargs)  # pyright: ignore[reportArgumentType]


def test_empty_source_with_samples_is_rejected() -> None:
    with pytest.raises(ValueError, match="is empty"):
        _ = _mix(MixSource(_Tagged("a", 0), samples=3))
    with pytest.raises(ValueError, match="at least one source"):
        _ = MixedDataset([])


def test_invalid_rank_is_rejected() -> None:
    dataset = MixedDataset([_Tagged("a", 3)])
    with pytest.raises(ValueError, match="Invalid rank"):
        _ = MixedSampler(dataset, num_replicas=2, rank=2)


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
        MixSource(exports[1], split="unsplit", repeat=3),
    ])
    assert len(dataset) == 2
    assert dataset.epoch_sizes == (1, 3)
    indices = list(MixedSampler(dataset, seed=0))
    assert sorted(indices) == [0, 1, 1, 1]
    record = dataset[indices[0]]
    assert isinstance(record, SceneRecord)
    assert record.features.dtype == np.float32
