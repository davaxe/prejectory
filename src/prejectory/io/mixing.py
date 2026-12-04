"""Combine several local exports into one weighted, shuffled dataset.

[`MixedDataset`][prejectory.io.MixedDataset] and
[`MixedSampler`][prejectory.io.MixedSampler] are framework-neutral. To use
them with PyTorch, pass the sampler to `DataLoader`.

```python
from torch.utils.data import DataLoader

from prejectory.io import MixedDataset, MixSource
from prejectory.io.adapters.torch import TorchSceneDataset

mix = MixedDataset([
    MixSource("processed/argoverse2", split="train"),
    MixSource("processed/eth", split="train"),
])
sampler = mix.sampler(weights=[3, 1], epoch_size=20_000, seed=0)
loader = DataLoader(TorchSceneDataset(mix), sampler=sampler, batch_size=32, collate_fn=list)
for epoch in range(epochs):
    sampler.set_epoch(epoch)
    for batch in loader: ...
```
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from operator import index
from typing import TYPE_CHECKING, override

import numpy as np

from prejectory.io.base import DatasetReader
from prejectory.io.dataset import open_dataset
from prejectory.io.records import SceneRecord

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path
    from typing import SupportsIndex

    import numpy.typing as npt

    from prejectory.core.categories import DatasetSplit


@dataclass(frozen=True, slots=True)
class MixSource:
    """An export or reader to include in a [`MixedDataset`][prejectory.io.MixedDataset]."""

    data: str | Path | DatasetReader[SceneRecord]
    """Export directory, opened with [`open_dataset`][prejectory.io.open_dataset], or a reader."""
    split: DatasetSplit | str | None = None
    """Split to read from an export directory; `None` reads all of them."""

    def __post_init__(self) -> None:
        """Validate the requested split."""
        if self.split is not None and isinstance(self.data, DatasetReader):
            msg = "A split can only be selected for an export path, not for a reader."
            raise ValueError(msg)


class MixedDataset(DatasetReader[SceneRecord]):
    """Map-style dataset that indexes records by concatenating its sources in order."""

    def __init__(
        self, sources: Sequence[MixSource | str | Path | DatasetReader[SceneRecord]]
    ) -> None:
        """Open and concatenate the given sources, export paths, or readers."""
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

    def sampler(
        self,
        *,
        weights: Sequence[float] | None = None,
        epoch_size: SupportsIndex | None = None,
        counts: Sequence[SupportsIndex] | None = None,
        shuffle: bool = True,
        seed: int = 0,
    ) -> MixedSampler:
        """Create a [`MixedSampler`][prejectory.io.MixedSampler] for this dataset."""
        return MixedSampler(
            self,
            weights=weights,
            epoch_size=epoch_size,
            counts=counts,
            shuffle=shuffle,
            seed=seed,
        )


class MixedSampler:
    """Yield seeded indices per epoch from a [`MixedDataset`][prejectory.io.MixedDataset].

    Each source contributes full passes over its records and a distinct random
    subset for any remainder. Call `set_epoch` before each epoch to change
    the sampled subsets and shuffle order.
    """

    def __init__(
        self,
        dataset: MixedDataset,
        *,
        weights: Sequence[float] | None = None,
        epoch_size: SupportsIndex | None = None,
        counts: Sequence[SupportsIndex] | None = None,
        shuffle: bool = True,
        seed: int = 0,
    ) -> None:
        """Configure sampling. By default, visit every record once per epoch.

        Parameters
        ----------
        dataset : MixedDataset
            Dataset to sample.
        weights : sequence of float, optional
            Finite, non-negative relative weights in source order. Zero skips a source.
            Leftover samples go to the largest fractional shares, with ties in source order.
        epoch_size : int, optional
            With `weights`, total samples per epoch.
            Defaults to the combined size of sources with positive weights.
        counts : sequence of int, optional
            Exact non-negative counts in source order. Use this option on its own.
        shuffle : bool
            Shuffle all sampled indices together. Otherwise yield them in source order.
        seed : int
            Random seed for subsampling and shuffling.
        """
        self.starts: tuple[int, ...] = dataset.starts
        self.sizes: tuple[int, ...] = dataset.sizes
        self.epoch_sizes: tuple[int, ...] = _epoch_sizes(self.sizes, weights, epoch_size, counts)
        """Sample counts per epoch in source order."""
        self.shuffle: bool = shuffle
        self.seed: int = seed
        self.epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch whose order the next iteration yields."""
        self.epoch = epoch

    def __len__(self) -> int:
        """Return the number of indices per epoch."""
        return sum(self.epoch_sizes)

    def __iter__(self) -> Iterator[int]:
        """Yield the dataset indices for the current epoch."""
        return iter(self.indices().tolist())

    def indices(self) -> npt.NDArray[np.int64]:
        """Return the dataset indices for the current epoch."""
        rng = np.random.default_rng((self.seed, self.epoch))
        # Draw subsets before allocating the final order. NumPy may allocate
        # scratch space proportional to the source size for a large subset.
        sources: list[tuple[int, int, int, npt.NDArray[np.int64] | None]] = []
        for start, size, samples in zip(self.starts, self.sizes, self.epoch_sizes, strict=True):
            if not samples:
                continue
            full, remainder = divmod(samples, size)
            subset = rng.choice(size, remainder, replace=False) if remainder else None
            if subset is not None and not self.shuffle:
                subset.sort()
            sources.append((start, size, full, subset))

        order = np.empty(sum(self.epoch_sizes), dtype=np.int64)
        offset = 0
        for start, size, full, subset in sources:
            if full:
                end = offset + full * size
                order[offset:end].reshape(full, size)[:] = np.arange(
                    start, start + size, dtype=np.int64
                )
                offset = end
            if subset is not None:
                end = offset + len(subset)
                _ = np.add(subset, start, out=order[offset:end])
                offset = end
        if self.shuffle:
            rng.shuffle(order)
        return order


def _epoch_sizes(
    sizes: tuple[int, ...],
    weights: Sequence[float] | None,
    epoch_size: SupportsIndex | None,
    counts: Sequence[SupportsIndex] | None,
) -> tuple[int, ...]:
    if weights is not None and counts is not None:
        msg = "Choose either weights or counts for MixedSampler."
        raise ValueError(msg)
    if weights is None and epoch_size is not None:
        msg = "epoch_size requires weights."
        raise ValueError(msg)
    options = counts if weights is None else weights
    if options is None:
        return sizes
    kind = "count" if weights is None else "weight"
    if len(options) != len(sizes):
        msg = f"Provide one {kind} per source."
        raise ValueError(msg)

    sample_counts = tuple(map(index, counts)) if counts is not None else sizes
    values = sample_counts if weights is None else weights
    for source, (size, value) in enumerate(zip(sizes, values, strict=True)):
        if value < 0 or (weights is not None and not math.isfinite(value)):
            requirement = "non-negative" if weights is None else "finite and non-negative"
            msg = f"{kind.capitalize()} for source {source} must be {requirement}."
            raise ValueError(msg)
        if value and not size:
            msg = f"Source {source} is empty but has a positive {kind}."
            raise ValueError(msg)
    return sample_counts if weights is None else _weighted_counts(sizes, weights, epoch_size)


def _weighted_counts(
    sizes: tuple[int, ...], weights: Sequence[float], epoch_size: SupportsIndex | None
) -> tuple[int, ...]:
    budget = (
        sum(size for size, weight in zip(sizes, weights, strict=True) if weight > 0)
        if epoch_size is None
        else index(epoch_size)
    )
    if budget < 0:
        msg = "epoch_size must be non-negative."
        raise ValueError(msg)
    if budget == 0:
        return (0,) * len(sizes)

    # Keep decimal shares exact when comparing remainders.
    shares = [Fraction(str(weight)) for weight in weights]
    total_weight = sum(shares)
    if total_weight == 0:
        msg = "A positive epoch_size requires at least one positive weight."
        raise ValueError(msg)
    allocations = [divmod(budget * share, total_weight) for share in shares]
    counts = [count for count, _ in allocations]
    remaining = budget - sum(counts)
    order = sorted(range(len(sizes)), key=lambda source: allocations[source][1], reverse=True)
    for source in order[:remaining]:
        counts[source] += 1
    return tuple(counts)


def _open_source(source: MixSource) -> DatasetReader[SceneRecord]:
    if isinstance(source.data, DatasetReader):
        return source.data
    return open_dataset(source.data, split=source.split)
