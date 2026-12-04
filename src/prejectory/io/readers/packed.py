"""Framework-neutral reader for packed scene exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, override

import numpy as np

from prejectory.core.errors import ManifestCompatibilityError
from prejectory.io.base import DatasetReader, split_directory_name
from prejectory.io.encoding import packed as layout
from prejectory.io.records import SceneRecord

if TYPE_CHECKING:
    import numpy.typing as npt

    from prejectory.core.categories import DatasetSplit


class PackedReader(DatasetReader[SceneRecord]):
    """Read scene records from all packed part files in one split.

    Part files are memory-mapped on first access, separately in every process,
    and arrays are returned as read-only views into the mapping, or into the
    decompressed scene for compressed exports. Copy an array before modifying
    it; the Torch and PyG adapters copy by default.

    Parameters
    ----------
    path : str or Path
        Export root containing split subdirectories.
    split : DatasetSplit or str, optional
        Split to read. Defaults to ``unsplit``.
    """

    def __init__(self, path: str | Path, split: DatasetSplit | str | None = None) -> None:
        self._path: Path = Path(path) / split_directory_name(split)
        if not self._path.exists():
            msg = f"Dataset split directory does not exist: {self._path}"
            raise FileNotFoundError(msg)
        if not self._path.is_dir():
            msg = f"Dataset split path is not a directory: {self._path}"
            raise NotADirectoryError(msg)

        parts = sorted(self._path.glob(layout.PART_GLOB))
        compression: layout.Compression = _validate_format(self._path) if parts else "none"
        self._compressed: bool = compression == "zstd"
        if self._compressed:
            _ = layout.zstd_codec()  # Fail on open if zstd is unavailable.
        indexes: list[npt.NDArray[np.int64]] = []
        offsets: list[npt.NDArray[np.float64]] = []
        part_ids: list[npt.NDArray[np.int64]] = []
        self._part_paths: tuple[Path, ...] = tuple(parts)
        for part_id, part in enumerate(parts):
            index, offset = _load_part_index(part, compressed=self._compressed)
            indexes.append(index)
            offsets.append(offset)
            part_ids.append(np.full(len(index), part_id, dtype=np.int64))

        width = len(layout.INDEX_COLUMNS)
        self._index: npt.NDArray[np.int64] = (
            np.concatenate(indexes) if indexes else np.empty((0, width), dtype=np.int64)
        )
        self._offsets: npt.NDArray[np.float64] = (
            np.concatenate(offsets) if offsets else np.empty((0, 2), dtype=np.float64)
        )
        self._part_of: npt.NDArray[np.int64] = (
            np.concatenate(part_ids) if part_ids else np.empty((0,), dtype=np.int64)
        )
        # Rows as Python ints: indexing a NumPy row per access costs more than
        # the read itself.
        self._rows: list[list[int]] = cast("list[list[int]]", self._index.tolist())
        self._parts_of: list[int] = cast("list[int]", self._part_of.tolist())
        self._maps: list[np.memmap[Any, np.dtype[np.uint8]] | None] = [None] * len(parts)

    @override
    def __len__(self) -> int:
        return len(self._rows)

    @override
    def __getitem__(self, at: int) -> SceneRecord:
        if at < 0:
            at += len(self._rows)
        if not 0 <= at < len(self._rows):
            raise IndexError(at)

        row = self._rows[at]
        mapping = self._map(self._parts_of[at])
        position = row[layout.OFFSET]
        buffer: np.memmap[Any, np.dtype[np.uint8]] | bytes = mapping
        if self._compressed:
            _, decompress = layout.zstd_codec()
            buffer = decompress(mapping[position : position + row[layout.STORED_BYTES]])
            position = 0
        float_dtype = layout.FLOAT_DTYPES[row[layout.FLOAT_BYTES]]
        shapes = layout.array_shapes(
            row[layout.AGENTS],
            row[layout.HORIZON],
            row[layout.FEATURES],
            row[layout.NODES],
            row[layout.EDGES],
            float_dtype,
        )
        arrays: list[npt.NDArray[Any]] = []
        for dtype, shape in shapes:
            count = 1
            for size in shape:
                count *= size
            arrays.append(
                np.frombuffer(buffer, dtype=dtype, count=count, offset=position).reshape(shape)
            )
            position += layout.padded(count * dtype.itemsize)

        (
            features,
            valid_mask,
            agent_ids,
            agent_types,
            screened_mask,
            node_positions,
            node_types,
            edge_indices,
            edge_types,
        ) = arrays
        dataset_id = row[layout.DATASET_ID]
        ego_agent_id = row[layout.EGO_AGENT_ID]
        origin = row[layout.PREDICTION_ORIGIN]
        end = row[layout.PREDICTION_END]
        return SceneRecord(
            agent_ids=agent_ids,
            agent_types=agent_types,
            screened_agent_mask=screened_mask,
            features=features,
            valid_mask=valid_mask,
            map_node_positions=node_positions,
            map_edge_indices=edge_indices,
            map_node_types=node_types,
            map_edge_types=edge_types,
            scene_number=row[layout.SCENE_NUMBER],
            position_offset=self._offsets[at].copy(),
            dataset_id=None if dataset_id == layout.NONE_SMALL else dataset_id,
            prediction_origin=None if origin == layout.NONE_SMALL else origin,
            prediction_end=None if end == layout.NONE_SMALL else end,
            ego_agent_id=None if ego_agent_id == layout.NONE_EGO else ego_agent_id,
        )

    def _map(self, part: int) -> np.memmap[Any, np.dtype[np.uint8]]:
        mapping = self._maps[part]
        if mapping is None:
            mapping = np.memmap(self._part_paths[part], dtype=np.uint8, mode="r")
            self._maps[part] = mapping
        return mapping

    @override
    def __getstate__(self) -> dict[str, Any]:
        """Pickle without memory maps; each process maps the files itself."""
        state = self.__dict__.copy()
        state["_maps"] = [None] * len(self._part_paths)
        return state


def _validate_format(directory: Path) -> layout.Compression:
    path = directory / layout.FORMAT_FILE
    if not path.exists():
        msg = f"Missing {layout.FORMAT_FILE} in packed split {directory}."
        raise ValueError(msg)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != layout.FORMAT_ID:
        msg = f"Unsupported packed payload format in {directory}."
        raise ValueError(msg)
    version = payload.get("format_version")
    if version != layout.FORMAT_VERSION:
        raise ManifestCompatibilityError(version, layout.FORMAT_VERSION)
    if (
        payload.get("byteorder") != "little"
        or payload.get("alignment") != layout.ALIGNMENT
        or tuple(payload.get("index_columns", ())) != layout.INDEX_COLUMNS
        or tuple(payload.get("arrays", ())) != layout.ARRAY_ORDER
    ):
        msg = f"Packed layout description in {path} does not match this reader."
        raise ValueError(msg)
    compression = payload.get("compression")
    if compression not in {"none", "zstd"}:
        msg = f"Unsupported packed compression {compression!r} in {path}."
        raise ValueError(msg)
    return cast("layout.Compression", compression)


def _load_part_index(
    part: Path, *, compressed: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    stem = part.name.removesuffix(".bin")
    index_path = part.with_name(f"{stem}{layout.INDEX_SUFFIX}")
    offset_path = part.with_name(f"{stem}{layout.OFFSET_SUFFIX}")
    if not index_path.exists():
        # A part whose first flush never completed holds no committed scenes.
        return (
            np.empty((0, len(layout.INDEX_COLUMNS)), dtype=np.int64),
            np.empty((0, 2), dtype=np.float64),
        )
    index = np.load(index_path, allow_pickle=False)
    offsets = np.load(offset_path, allow_pickle=False)
    if index.ndim != 2 or index.shape[1] != len(layout.INDEX_COLUMNS) or index.dtype != np.int64:
        msg = f"Invalid packed index in {index_path}: {index.dtype} {index.shape}."
        raise ValueError(msg)
    if offsets.shape != (len(index), 2):
        msg = f"Invalid packed offsets in {offset_path}: {offsets.shape}."
        raise ValueError(msg)
    if len(index):
        stored = index[:, layout.STORED_BYTES]
        if not compressed and not np.array_equal(stored, layout.scene_nbytes(index)):
            msg = f"Packed index {index_path} sizes do not match its array shapes."
            raise ValueError(msg)
        ends = index[:, layout.OFFSET] + stored
        if int(ends.max()) > part.stat().st_size:
            msg = f"Packed part {part} is shorter than its index describes."
            raise ValueError(msg)
    return index, offsets
