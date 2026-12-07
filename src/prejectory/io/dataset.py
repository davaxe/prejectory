"""Manifest-aware access to complete local dataset exports."""

from __future__ import annotations

from pathlib import Path

from prejectory.core.categories import DatasetSplit
from prejectory.core.errors import ConfigurationError, UnsupportedStorageBackendError
from prejectory.io.base import ConcatReader, DatasetReader, split_path
from prejectory.io.manifest import DatasetManifest, read_manifest
from prejectory.io.records import SceneRecord


class OpenedDataset(ConcatReader[SceneRecord]):
    """Indexed and iterable records with their manifest and selected partitions.

    Construct with :func:`open_dataset`. Iteration visits partitions in order;
    indexing uses global record positions.
    """

    def __init__(
        self,
        manifest: DatasetManifest,
        splits: tuple[str, ...],
        readers: tuple[DatasetReader[SceneRecord], ...],
    ) -> None:
        super().__init__(readers)
        self.manifest: DatasetManifest = manifest
        self.splits: tuple[str, ...] = splits


def open_dataset(
    path: str | Path,
    *,
    split: DatasetSplit | str | None = None,
) -> OpenedDataset:
    """Open a local export, detecting its backend from the manifest.

    Omit `split` to read all manifest partitions in order; use `"unsplit"`
    for unassigned records. Missing paths, splits, and count mismatches raise.
    Only open trusted pickle exports, since unpickling can execute code.

    Combine several exports with [`MixedDataset`][prejectory.io.MixedDataset].
    """
    root = Path(path)
    manifest = read_manifest(root)
    supported = ("packed", "pickle")
    if manifest.storage_backend not in supported:
        raise UnsupportedStorageBackendError(manifest.storage_backend, supported)
    splits = _select_splits(root, manifest, split)

    readers: list[DatasetReader[SceneRecord]] = []
    for name in splits:
        reader: DatasetReader[SceneRecord]
        if manifest.storage_backend == "packed":
            from prejectory.io.readers.packed import PackedReader  # ruff: ignore[import-outside-top-level]

            reader = PackedReader(root, split=name)
        else:
            from prejectory.io.readers.pickle import PickleReader  # ruff: ignore[import-outside-top-level]

            reader = PickleReader(root, split=name)
        if len(reader) != manifest.split_counts[name]:
            msg = (
                f"Split {name!r} has {len(reader)} records; "
                f"manifest declares {manifest.split_counts[name]}."
            )
            raise ConfigurationError(
                msg,
            )
        readers.append(reader)
    return OpenedDataset(manifest, splits, tuple(readers))


def _select_splits(
    root: Path,
    manifest: DatasetManifest,
    split: DatasetSplit | str | None,
) -> tuple[str, ...]:
    """Validate the selected partitions before constructing any backend readers."""
    if not manifest.splits:
        msg = "Manifest has no output partitions; the export may be incomplete."
        raise ConfigurationError(msg)
    selected = split.value if isinstance(split, DatasetSplit) else split
    splits = manifest.splits if selected is None else (selected,)
    for name in splits:
        if name not in manifest.split_counts:
            msg = (
                f"Unknown output split {name!r}. "
                f"Available splits: {', '.join(manifest.splits) or 'none'}."
            )
            raise ConfigurationError(msg)
        _ = split_path(root, name)

    return splits
