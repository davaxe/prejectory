"""Combine several local exports into one weighted, shuffled dataset.

A [`MixedDataset`][prejectory.io.MixedDataset] concatenates the records of
several sources behind one index. A [`MixedSampler`][prejectory.io.MixedSampler]
decides which of those records each epoch visits, and in what order: it
applies each source's weighting, shuffles all sources together, and splits the
epoch between distributed ranks.

``python
from torch.utils.data import DataLoader

from prejectory.io import MixedDataset, MixedSampler, MixSource
from prejectory.io.adapters.torch import TorchSceneDataset

mix = MixedDataset([
    MixSource("processed/argoverse2", split="train"),
    MixSource("processed/eth", split="train", repeat=4),
    MixSource("processed/highd", split="train", samples=20_000),
])
sampler = MixedSampler(mix, seed=0)
loader = DataLoader(TorchSceneDataset(mix), sampler=sampler, batch_size=32, num_workers=4)
for epoch in range(epochs):
    sampler.set_epoch(epoch)
    for batch in loader: ...
``

Both classes are framework-neutral; the sampler is a plain iterable of
indices, which Torch's ``DataLoader`` accepts as ``sampler``.
"""

from __future__ import annotations

import math
import sys
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, override

import numpy as np

from prejectory.io.base import DatasetReader
from prejectory.io.dataset import open_dataset
from prejectory.io.records import SceneRecord

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    import numpy.typing as npt

    from prejectory.core.categories import DatasetSplit


@dataclass(frozen=True, slots=True)
class MixSource:
    """One source of a [`MixedDataset`][prejectory.io.MixedDataset] and its weighting.

    Give at most one of `repeat` and `samples`; with neither, every record is
    visited once per epoch.
    """

    data: str | Path | DatasetReader[SceneRecord]
    """Export directory, opened with [`open_dataset`][prejectory.io.open_dataset], or a reader."""
    split: DatasetSplit | str | None = None
    """Split to read from an export directory; `None` reads all of them."""
    repeat: float | None = None
    """Visits per record per epoch. `2` doubles the source, `0.25` keeps a quarter."""
    samples: int | None = None
    """Fixed number of records visited per epoch, whatever the source's size."""

    def __post_init__(self) -> None:
        """Reject conflicting or invalid weighting."""
        if self.repeat is not None and self.samples is not None:
            msg = "Give either repeat or samples for a mixed source, not both."
            raise ValueError(msg)
        if self.repeat is not None and not (math.isfinite(self.repeat) and self.repeat >= 0):
            msg = f"Mixed source repeat must be finite and non-negative, got {self.repeat}."
            raise ValueError(msg)
        if self.samples is not None and self.samples < 0:
            msg = f"Mixed source samples must be non-negative, got {self.samples}."
            raise ValueError(msg)
        if self.split is not None and isinstance(self.data, DatasetReader):
            msg = "A split can only be selected for an export path, not for a reader."
            raise ValueError(msg)

    def epoch_samples(self, size: int) -> int:
        """Return how many records a source of `size` records contributes per epoch."""
        if self.samples is not None:
            target = self.samples
        elif self.repeat is not None:
            target = round(self.repeat * size)
        else:
            target = size
        if target and not size:
            msg = f"Mixed source {self.data!s} is empty but asks for {target} samples per epoch."
            raise ValueError(msg)
        return target


class MixedDataset(DatasetReader[SceneRecord]):
    """Map-style concatenation of several sources' records.

    Index `i` addresses the records of all sources back to back, in the given
    order. Weighting has no effect on indexing; it is applied by
    [`MixedSampler`][prejectory.io.MixedSampler].

    Parameters
    ----------
    sources : sequence of MixSource, path or reader
        Sources to combine. A bare path or reader is an unweighted source.
    """

    def __init__(
        self, sources: Sequence[MixSource | str | Path | DatasetReader[SceneRecord]]
    ) -> None:
        if not sources:
            msg = "A mixed dataset needs at least one source."
            raise ValueError(msg)
        self.sources: tuple[MixSource, ...] = tuple(
            source if isinstance(source, MixSource) else MixSource(source) for source in sources
        )
        self.readers: tuple[DatasetReader[SceneRecord], ...] = tuple(
            _open_source(source) for source in self.sources
        )
        self.sizes: tuple[int, ...] = tuple(len(reader) for reader in self.readers)
        self._ends: tuple[int, ...] = tuple(accumulate(self.sizes))
        self.starts: tuple[int, ...] = (0, *self._ends[:-1])
        """Global index of each source's first record."""
        self.epoch_sizes: tuple[int, ...] = tuple(
            source.epoch_samples(size)
            for source, size in zip(self.sources, self.sizes, strict=True)
        )
        """Records each source contributes per epoch, after weighting."""

    @override
    def __len__(self) -> int:
        return self._ends[-1]

    @override
    def __getitem__(self, at: int) -> SceneRecord:
        source, local = self.locate(at)
        return self.readers[source][local]

    def locate(self, at: int) -> tuple[int, int]:
        """Return the source number and the index within it for global index `at`."""
        if at < 0:
            at += len(self)
        if not 0 <= at < len(self):
            raise IndexError(at)
        source = bisect_right(self._ends, at)
        return source, at - self.starts[source]


class MixedSampler:
    """Weighted, seeded order of [`MixedDataset`][prejectory.io.MixedDataset] indices per epoch.

    Each epoch, a source that asks for `k` samples from `n` records
    contributes every record `k // n` times plus a random subset of
    `k % n` distinct records, drawn anew each epoch so that subsampled
    sources are covered over several epochs. With `shuffle`, all chosen
    indices are then shuffled together.

    The order depends only on `seed` and the epoch: call
    [`set_epoch`][prejectory.io.MixedSampler.set_epoch] before each epoch,
    with the same seed on every rank.

    Parameters
    ----------
    dataset : MixedDataset
        Dataset whose indices to sample.
    shuffle : bool
        Shuffle all sources together. Without it, sources follow each other in
        order and each source's records keep their stored order.
    seed : int
        Seed shared by all ranks.
    num_replicas, rank : int, optional
        Distributed world size and this process's rank. By default they are
        read from an initialized ``torch.distributed`` process group, else 1
        and 0.
    drop_last : bool
        Drop the tail of the epoch so it divides evenly between ranks. By
        default the tail is padded with indices from the start of the epoch.
    """

    def __init__(
        self,
        dataset: MixedDataset,
        *,
        shuffle: bool = True,
        seed: int = 0,
        num_replicas: int | None = None,
        rank: int | None = None,
        drop_last: bool = False,
    ) -> None:
        default_replicas, default_rank = _distributed_defaults()
        self.num_replicas: int = default_replicas if num_replicas is None else num_replicas
        self.rank: int = default_rank if rank is None else rank
        if self.num_replicas < 1 or not 0 <= self.rank < self.num_replicas:
            msg = f"Invalid rank {self.rank} for {self.num_replicas} replicas."
            raise ValueError(msg)
        self.starts: tuple[int, ...] = dataset.starts
        self.sizes: tuple[int, ...] = dataset.sizes
        self.epoch_sizes: tuple[int, ...] = dataset.epoch_sizes
        self.shuffle: bool = shuffle
        self.seed: int = seed
        self.drop_last: bool = drop_last
        self.epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch whose order the next iteration yields."""
        self.epoch = epoch

    @property
    def total_size(self) -> int:
        """Indices per epoch across all ranks, after padding or dropping the tail."""
        samples = sum(self.epoch_sizes)
        if self.drop_last:
            return samples - samples % self.num_replicas
        return math.ceil(samples / self.num_replicas) * self.num_replicas

    def __len__(self) -> int:
        """Return the number of indices this rank yields per epoch."""
        return self.total_size // self.num_replicas

    def __iter__(self) -> Iterator[int]:
        """Yield this rank's dataset indices for the current epoch."""
        return iter(self.indices().tolist())

    def indices(self) -> npt.NDArray[np.int64]:
        """Return this rank's dataset indices for the current epoch."""
        rng = np.random.default_rng((self.seed, self.epoch))
        chosen = [
            start + _source_indices(size, samples, rng, ordered=not self.shuffle)
            for start, size, samples in zip(self.starts, self.sizes, self.epoch_sizes, strict=True)
        ]
        order = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
        if self.shuffle:
            rng.shuffle(order)
        total = self.total_size
        if total > len(order):
            order = np.resize(order, total)  # Repeats from the start to pad.
        return order[self.rank : total : self.num_replicas]


def _source_indices(
    size: int, samples: int, rng: np.random.Generator, *, ordered: bool
) -> npt.NDArray[np.int64]:
    full, remainder = divmod(samples, size) if size else (0, 0)
    parts = [np.arange(size, dtype=np.int64)] * full
    if remainder:
        subset = rng.choice(size, remainder, replace=False).astype(np.int64)
        parts.append(np.sort(subset) if ordered else subset)
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def _open_source(source: MixSource) -> DatasetReader[SceneRecord]:
    if isinstance(source.data, DatasetReader):
        return source.data
    return open_dataset(source.data, split=source.split)


def _distributed_defaults() -> tuple[int, int]:
    # Only consult torch.distributed if the caller already imported it.
    distributed = sys.modules.get("torch.distributed")
    if distributed is not None and distributed.is_available() and distributed.is_initialized():
        return int(distributed.get_world_size()), int(distributed.get_rank())
    return 1, 0
