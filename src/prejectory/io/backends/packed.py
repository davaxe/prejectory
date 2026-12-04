"""Packed scene writer backend.

Each worker appends whole scenes, one contiguous aligned block per scene, to
its own ``part-NNNNN.bin`` file per split and keeps a small NumPy index of where
each scene starts. Readers memory-map the part files and view arrays in place,
so random access costs one index lookup and no decoding. Optionally, each
scene is compressed into its own zstd frame instead; reads then decompress one
scene. Uncompressed output needs no optional dependency.

The index files are rewritten on every flush, after the payload bytes they
describe, so a flushed part is always readable without a dataset-wide
finalization step.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, BinaryIO, override

import numpy as np

from prejectory.core.errors import ConfigurationError
from prejectory.core.scene import get_trajectory_schema
from prejectory.io.base import DatasetWriter, split_directory_name
from prejectory.io.encoding import encode_scene_record
from prejectory.io.encoding import packed as layout

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from prejectory.config.models import OutputConfig
    from prejectory.core.categories import DatasetSplit
    from prejectory.core.scene import Scene, TrajectorySchema
    from prejectory.io.records import PredictionBounds, SceneRecord

_WRITE_BUFFER_BYTES = 8 * 1024 * 1024
_PADDING = bytes(layout.ALIGNMENT)


class PackedDatasetWriter(DatasetWriter):
    """Write canonical scene records to worker-local packed part files."""

    def __init__(
        self,
        output_dir: Path,
        identifier: int,
        *,
        config: OutputConfig,
        prediction_bounds: PredictionBounds | None = None,
        splits: Iterable[DatasetSplit] | None = None,
    ) -> None:
        self._output_dir: Path = output_dir
        self._name: str = f"part-{identifier:05d}"
        self._config: OutputConfig = config
        self._dtype: type[np.float32 | np.float64] = (
            np.float32 if config.precision == "float32" else np.float64
        )
        self._trajectory_schema: TrajectorySchema = get_trajectory_schema(config.trajectory_schema)
        self._prediction_bounds: PredictionBounds | None = prediction_bounds
        self._compression_level: int | None = config.packed.compression_level
        if self._compression_level is not None:
            _ = layout.zstd_codec()  # Fail before processing if zstd is unavailable.
        self._splits: tuple[DatasetSplit, ...] | None = (
            tuple(dict.fromkeys(splits)) if splits is not None else None
        )
        self._parts: dict[DatasetSplit | None, _PackedPart] = {}

    @override
    def write(self, scene: Scene) -> None:
        """Encode one scene and append it to its split's part file."""
        split = scene.split_assignment
        allowed = self._splits if self._splits is not None else (None,)
        if split not in allowed:
            msg = (
                f"Scene {scene.scene_number} belongs to split {split}, "
                "but no packed writer is configured for this split."
            )
            raise ConfigurationError(msg)

        record = encode_scene_record(
            scene,
            dtype=self._dtype,
            recenter_position=self._config.recenter_positions,
            trajectory_schema=self._trajectory_schema,
            prediction_bounds=self._prediction_bounds,
        )
        part = self._parts.get(split)
        if part is None:
            part = _PackedPart.create(
                self._output_dir / split_directory_name(split),
                self._name,
                compression_level=self._compression_level,
            )
            self._parts[split] = part
        part.append(record)

    @override
    def flush_local(self) -> None:
        """Persist payload bytes and then the index describing them."""
        for part in self._parts.values():
            part.flush()

    @override
    def finish_local(self) -> None:
        """Flush and close this worker's part files."""
        for part in self._parts.values():
            part.close()
        self._parts.clear()


@dataclass(slots=True)
class _PackedPart:
    directory: Path
    name: str
    file: BinaryIO
    compression_level: int | None = None
    cursor: int = 0
    rows: list[tuple[int, ...]] = field(default_factory=list)
    offsets: list[tuple[float, float]] = field(default_factory=list)
    flushed_rows: int = -1

    @classmethod
    def create(
        cls, directory: Path, name: str, *, compression_level: int | None = None
    ) -> _PackedPart:
        directory.mkdir(parents=True, exist_ok=True)
        _write_format_file(directory, compression_level)
        file = (directory / f"{name}.bin").open("wb", buffering=_WRITE_BUFFER_BYTES)
        return cls(directory=directory, name=name, file=file, compression_level=compression_level)

    def append(self, record: SceneRecord) -> None:
        agents, horizon, features = (int(n) for n in record.features.shape)
        nodes = int(record.map_node_positions.shape[0])
        edges = int(record.map_edge_indices.shape[1])
        float_dtype = layout.FLOAT_DTYPES[record.features.dtype.itemsize]
        shapes = layout.array_shapes(agents, horizon, features, nodes, edges, float_dtype)
        arrays = (
            record.features,
            record.valid_mask,
            record.agent_ids,
            record.agent_types,
            record.screened_agent_mask,
            record.map_node_positions,
            record.map_node_types,
            record.map_edge_indices,
            record.map_edge_types,
        )

        chunks: list[memoryview | bytes] = []
        for array, (dtype, shape) in zip(arrays, shapes, strict=True):
            data = np.ascontiguousarray(array, dtype=dtype)
            if data.shape != shape:
                msg = f"Packed array shape {data.shape} does not match expected {shape}."
                raise ValueError(msg)
            nbytes = data.nbytes
            if nbytes:
                chunks.append(memoryview(data).cast("B"))
            pad = layout.padded(nbytes) - nbytes
            if pad:
                chunks.append(_PADDING[:pad])

        if self.compression_level is not None:
            compress, _ = layout.zstd_codec()
            chunks = [compress(b"".join(chunks), self.compression_level)]
        start = self.cursor
        for chunk in chunks:
            self.cursor += self.file.write(chunk)

        self.rows.append((
            start,
            self.cursor - start,
            agents,
            horizon,
            features,
            nodes,
            edges,
            float_dtype.itemsize,
            int(record.scene_number),
            layout.NONE_SMALL if record.dataset_id is None else int(record.dataset_id),
            layout.NONE_EGO if record.ego_agent_id is None else int(record.ego_agent_id),
            layout.NONE_SMALL if record.prediction_origin is None else record.prediction_origin,
            layout.NONE_SMALL if record.prediction_end is None else record.prediction_end,
        ))
        offset = np.asarray(record.position_offset, dtype=np.float64)
        self.offsets.append((float(offset[0]), float(offset[1])))

    def flush(self) -> None:
        if self.flushed_rows == len(self.rows):
            return
        # Index files only ever describe bytes that already reached the file.
        self.file.flush()
        index = np.asarray(self.rows, dtype=np.int64).reshape(-1, len(layout.INDEX_COLUMNS))
        offsets = np.asarray(self.offsets, dtype=np.float64).reshape(-1, 2)
        _atomic_save(self.directory / f"{self.name}{layout.OFFSET_SUFFIX}", offsets)
        _atomic_save(self.directory / f"{self.name}{layout.INDEX_SUFFIX}", index)
        self.flushed_rows = len(self.rows)

    def close(self) -> None:
        self.flush()
        self.file.close()


def _write_format_file(directory: Path, compression_level: int | None) -> None:
    path = directory / layout.FORMAT_FILE
    if path.exists():
        return
    payload = {
        "format": layout.FORMAT_ID,
        "format_version": layout.FORMAT_VERSION,
        "byteorder": "little",
        "alignment": layout.ALIGNMENT,
        "compression": "none" if compression_level is None else "zstd",
        "compression_level": compression_level,
        "index_columns": list(layout.INDEX_COLUMNS),
        "arrays": list(layout.ARRAY_ORDER),
    }
    # Workers may race to create the same file; each writes identical content.
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    _ = temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _ = temporary.replace(path)


def _atomic_save(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as file:
        np.save(file, array, allow_pickle=False)
    _ = temporary.replace(path)
