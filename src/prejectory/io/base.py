from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Callable
from enum import StrEnum
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, override

from prejectory.core.categories import DatasetSplit

if TYPE_CHECKING:
    from collections.abc import Iterator

    from prejectory.core.scene import Scene


class StorageBackend(StrEnum):
    """Supported persisted storage backends."""

    PACKED = "packed"
    """Scene-contiguous packed files read through memory maps.

    Fast random access with no decoding step, or with optional per-scene zstd
    compression. Uncompressed output requires no extra dependencies.
    """
    PICKLE = "pickle"
    """Pickle storage backend. Requires no extra dependencies."""
    NULL = "null"
    """Null storage backend that discards all data. Useful for testing."""


class DatasetReader[RecordT](ABC):
    """Abstract base class for scene readers."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of scene records."""

    def __iter__(self) -> Iterator[RecordT]:
        """Iterate over decoded scene records."""
        for i in range(len(self)):
            yield self[i]

    @abstractmethod
    def __getitem__(self, at: int) -> RecordT:
        """Return a single decoded scene record."""


class ConcatReader[RecordT](DatasetReader[RecordT]):
    """Readers concatenated into one global index, in order."""

    def __init__(self, readers: tuple[DatasetReader[RecordT], ...]) -> None:
        self.readers: tuple[DatasetReader[RecordT], ...] = readers
        self._ends: tuple[int, ...] = tuple(accumulate(len(reader) for reader in readers))
        self.starts: tuple[int, ...] = (0, *self._ends[:-1])
        """Global index of each reader's first record."""

    @override
    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    @override
    def __iter__(self) -> Iterator[RecordT]:
        for reader in self.readers:
            yield from reader

    @override
    def __getitem__(self, at: int) -> RecordT:
        reader, local = self.locate(at)
        return self.readers[reader][local]

    def locate(self, at: int) -> tuple[int, int]:
        """Return the reader number and the index within it for global index `at`."""
        if at < 0:
            at += len(self)
        if not 0 <= at < len(self):
            raise IndexError(at)
        reader = bisect_right(self._ends, at)
        return reader, at - self.starts[reader]


class DatasetWriter(Protocol):
    """Protocol for writing processed scenes to persisted storage."""

    def write(self, scene: Scene) -> None:
        """Write one processed scene or raise if it cannot be committed."""
        ...

    def finish_local(self) -> None:
        """Finalize worker-local state once the current worker is done."""
        _ = self

    def flush_local(self) -> None:
        """Flush worker-local state to persisted storage without finalizing."""
        _ = self


type WriterFactory = Callable[[int], DatasetWriter]
"""Picklable callable creating the writer for one worker id (0 for sequential runs)."""


def split_directory_name(split: DatasetSplit | str | None) -> str:
    """Return the storage subdirectory name for one dataset split."""
    if split is None:
        return "unsplit"
    return split.value if isinstance(split, DatasetSplit) else str(split)


def split_path(root: str | Path, split: DatasetSplit | str | None) -> Path:
    """Return an existing split directory of an export, raising if it is missing."""
    path = Path(root) / split_directory_name(split)
    if not path.exists():
        msg = f"Dataset split directory does not exist: {path}"
        raise FileNotFoundError(msg)
    if not path.is_dir():
        msg = f"Dataset split path is not a directory: {path}"
        raise NotADirectoryError(msg)
    return path
