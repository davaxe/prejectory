from __future__ import annotations

import importlib
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast, override

import numpy as np
import pytest

from prejectory.io import MixedDataset, MixedSampler
from prejectory.io.base import DatasetReader
from prejectory.io.records import SceneRecord
from tests.benchmarks.conftest import BATCH_SIZE, SCENES, SEED, SyntheticCorpus

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from pytest_benchmark.fixture import BenchmarkFixture


BACKENDS = ["packed", "packed-zstd", "pickle"]

pytestmark = [
    pytest.mark.slow,
    pytest.mark.performance,
    pytest.mark.usefixtures("single_torch_thread"),
]


@dataclass(frozen=True)
class ReadResult:
    scene_numbers: tuple[int, ...]
    agents: int


def _consume(
    records: Iterable[Any], adapter: str, view: str, *, batched: bool = False
) -> ReadResult:
    scenes: list[int] = []
    agents = 0
    for record in records:
        if batched and adapter == "torch":
            for item in record:
                scenes.append(int(item.scene_number))
                agents += int(item.agent_ids.shape[0])
        elif adapter == "pyg":
            if batched:
                scenes.extend(record.scene_number.tolist())
            else:
                scenes.append(int(record.scene_number))
            agents += int(record["agent"].num_nodes)
        else:
            output = record.forecast() if adapter == "native" and view == "forecast" else record
            scenes.append(int(output.scene_number))
            agents += int(output.agent_ids.shape[0])
    return ReadResult(tuple(scenes), agents)


def _wrap(reader: DatasetReader[SceneRecord], adapter: str, view: str) -> Any:  # ruff: ignore[any-type]
    if adapter == "native":
        return reader
    pytest.importorskip("torch")
    if adapter == "pyg":
        pytest.importorskip("torch_geometric")
    module = importlib.import_module(f"prejectory.io.adapters.{adapter}")
    name = "Torch" if adapter == "torch" else "Hetero"
    name += "SceneDataset" if view == "full" else "ForecastDataset"
    return getattr(module, name)(reader)


class _InOrder:
    """Re-iterable sequential pass over an indexable dataset."""

    def __init__(self, dataset: Any) -> None:  # ruff: ignore[any-type]
        self.dataset: Any = dataset

    def __iter__(self) -> Generator[Any]:
        for at in range(len(self.dataset)):
            yield self.dataset[at]


def _identity_collate(records: list[Any]) -> list[Any]:
    # Scene records have variable agent/map dimensions; preserve their full payloads.
    return records


@contextmanager
def _loader(
    reader: DatasetReader[SceneRecord],
    adapter: str,
    view: str,
    workers: int,
    sampler: MixedSampler | None = None,
) -> Generator[Any]:
    # Map adapters let DataLoader partition indices between workers.
    dataset = _wrap(reader, adapter, view)
    import torch  # ruff: ignore[import-outside-top-level]

    collate = _identity_collate
    if adapter == "pyg":
        module = importlib.import_module("prejectory.io.adapters.pyg")
        collate = getattr(
            module,
            "collate_hetero_with_time_padding"
            if view == "full"
            else "collate_forecast_hetero_with_time_padding",
        )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=workers,
        collate_fn=collate,
        persistent_workers=bool(workers),
        multiprocessing_context="spawn" if workers else None,
        prefetch_factor=2 if workers else None,
    )
    try:
        yield loader
    finally:
        # Stop persistent workers even when assertions fail; no workers survive the test.
        iterator = cast("Any", loader)._iterator  # ruff: ignore[private-member-access]
        if iterator is not None:
            iterator._shutdown_workers()  # ruff: ignore[private-member-access]


def _measure(
    benchmark: BenchmarkFixture,
    records: Iterable[Any],
    corpus: SyntheticCorpus,
    adapter: str,
    view: str,
    *,
    batched: bool = False,
) -> None:
    benchmark.extra_info.update({
        "scenes_per_round": SCENES,
        "agents_per_round": sum(r.agent_ids.size for r in corpus.records),
        "cache": "warm OS cache; backend caches retained across rounds",
        "batch_size": BATCH_SIZE if batched else None,
    })
    # Writing, reader creation, worker startup and cache warmup are outside timing.
    warmup = _consume(records, adapter, view, batched=batched)
    result = cast("ReadResult", benchmark(_consume, records, adapter, view, batched=batched))
    for output in (warmup, result):
        assert sorted(output.scene_numbers) == list(range(SCENES))
        assert output.agents == benchmark.extra_info["agents_per_round"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("pattern", ["sequential", "random"])
@pytest.mark.benchmark(group="indexed-read", min_rounds=5, max_time=0.5)
def test_indexed_read_speed(
    benchmark: BenchmarkFixture, synthetic_corpus: SyntheticCorpus, backend: str, pattern: str
) -> None:
    reader = synthetic_corpus.reader(backend)
    synthetic_corpus.validate(reader)
    indices = list(range(SCENES))
    if pattern == "random":
        np.random.default_rng(SEED).shuffle(indices)

    def read() -> ReadResult:
        return _consume((reader[i] for i in indices), "native", "full")

    benchmark.extra_info["scenes_per_round"] = SCENES
    result = cast("ReadResult", benchmark(read))
    assert result.scene_numbers == tuple(indices)
    assert result.agents == sum(r.agent_ids.size for r in synthetic_corpus.records)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("pattern", ["sequential", "random"])
@pytest.mark.benchmark(group="indexed-read-fresh-reader")
def test_fresh_reader_read_speed(
    benchmark: BenchmarkFixture, synthetic_corpus: SyntheticCorpus, backend: str, pattern: str
) -> None:
    reader = synthetic_corpus.reader(backend)
    synthetic_corpus.validate(reader)
    indices = list(range(SCENES))
    if pattern == "random":
        np.random.default_rng(SEED).shuffle(indices)

    def setup() -> tuple[tuple[DatasetReader[SceneRecord]], dict[str, Any]]:
        return (synthetic_corpus.reader(backend),), {}

    def read(fresh_reader: DatasetReader[SceneRecord]) -> ReadResult:
        return _consume((fresh_reader[i] for i in indices), "native", "full")

    benchmark.extra_info.update({
        "scenes_per_round": SCENES,
        "cache": "fresh backend; warm OS cache",
    })
    # Reopen before each round without timing construction, so index loading and
    # first-touch mapping costs that a retained reader skips are included.
    result = cast(
        "ReadResult",
        benchmark.pedantic(read, setup=setup, rounds=5, iterations=1, warmup_rounds=1),
    )
    assert result.scene_numbers == tuple(indices)
    assert result.agents == sum(r.agent_ids.size for r in synthetic_corpus.records)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("view", ["full", "forecast"])
@pytest.mark.benchmark(group="native-iteration", min_rounds=5, max_time=0.5)
def test_iteration_read_speed(
    benchmark: BenchmarkFixture, synthetic_corpus: SyntheticCorpus, backend: str, view: str
) -> None:
    reader = synthetic_corpus.reader(backend)
    synthetic_corpus.validate(reader)
    _measure(benchmark, reader, synthetic_corpus, "native", view)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("adapter", ["torch", "pyg"])
@pytest.mark.parametrize("view", ["full", "forecast"])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.benchmark(group="dataloader", min_rounds=5, max_time=0.5)
def test_dataloader_read_speed(
    benchmark: BenchmarkFixture,
    synthetic_corpus: SyntheticCorpus,
    backend: str,
    adapter: str,
    view: str,
    workers: int,
) -> None:
    reader = synthetic_corpus.reader(backend)
    synthetic_corpus.validate(reader)
    with _loader(reader, adapter, view, workers) as loader:
        _measure(benchmark, loader, synthetic_corpus, adapter, view, batched=True)


class _SampledOrder(DatasetReader[SceneRecord]):
    """Records of a mixed dataset, indexed in its sampler's order."""

    def __init__(self, dataset: MixedDataset, sampler: MixedSampler) -> None:
        self.dataset: MixedDataset = dataset
        self.order: list[int] = list(sampler)

    @override
    def __len__(self) -> int:
        return len(self.order)

    @override
    def __getitem__(self, at: int) -> SceneRecord:
        return self.dataset[self.order[at]]


def _mixed(
    corpus: SyntheticCorpus, backend: str, sources: int
) -> tuple[MixedDataset, MixedSampler]:
    reader = corpus.reader(backend, sources)
    dataset = reader if isinstance(reader, MixedDataset) else MixedDataset([reader])
    assert len(dataset.readers) == sources
    corpus.validate(dataset)
    return dataset, MixedSampler(dataset, seed=SEED)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sources", [1, 4, 16])
@pytest.mark.parametrize("adapter", ["native", "torch", "pyg"])
@pytest.mark.parametrize("view", ["full", "forecast"])
@pytest.mark.benchmark(group="mixed-sources", min_rounds=5, max_time=0.5)
def test_mixed_read_speed(
    benchmark: BenchmarkFixture,
    synthetic_corpus: SyntheticCorpus,
    backend: str,
    sources: int,
    adapter: str,
    view: str,
) -> None:
    dataset, sampler = _mixed(synthetic_corpus, backend, sources)
    records = _InOrder(_wrap(_SampledOrder(dataset, sampler), adapter, view))
    _measure(benchmark, records, synthetic_corpus, adapter, view)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("adapter", ["torch", "pyg"])
@pytest.mark.parametrize("view", ["full", "forecast"])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.benchmark(group="mixed-dataloader", min_rounds=5, max_time=0.5)
def test_mixed_dataloader_read_speed(
    benchmark: BenchmarkFixture,
    synthetic_corpus: SyntheticCorpus,
    backend: str,
    adapter: str,
    view: str,
    workers: int,
) -> None:
    dataset, sampler = _mixed(synthetic_corpus, backend, 16)
    with _loader(dataset, adapter, view, workers, sampler) as loader:
        _measure(benchmark, loader, synthetic_corpus, adapter, view, batched=True)
