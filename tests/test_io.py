# ruff: file-ignore[import-outside-top-level]
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pytest

from prejectory.core.categories import DatasetSplit
from prejectory.core.errors import ManifestCompatibilityError
from prejectory.io import DatasetManifest, PredictionBounds, PredictionTaskManifest, read_manifest
from prejectory.io.backends.pickle import PickleWriter
from prejectory.io.encoding import encode_scene_record
from prejectory.io.encoding.mds import decode_mds_row, encode_mds_row
from prejectory.io.manifest import write_manifest
from prejectory.io.readers import PickleReader
from tests.support import assert_scene_record_equal, output_config

if TYPE_CHECKING:
    from pathlib import Path

    import torch

    from prejectory.config.models import OutputConfig
    from prejectory.core.scene import Scene
    from prejectory.io.records import SceneRecord


def test_split_scene_record_rejects_bad_bounds(scene: Scene) -> None:
    record = encode_scene_record(scene, dtype=np.float64)

    with pytest.raises(ValueError, match="Prediction bounds"):
        _ = record.forecast(PredictionBounds(record.horizon_frames + 1, record.horizon_frames + 2))


def test_encode_scene_record_uses_passed_ids(scene: Scene) -> None:
    scene = replace(scene, passed_agent_ids=frozenset({10}))
    record = encode_scene_record(scene, dtype=np.float32)

    np.testing.assert_array_equal(record.screened_agent_mask, np.array([True, False]))
    np.testing.assert_array_equal(record.agent_ids, np.array([10, 20], dtype=np.int64))


def test_pickle_writer_roundtrip(tmp_path: Path, scene: Scene) -> None:
    scene = replace(scene, dataset="demo")
    output_dir = tmp_path / "pickle"
    writer = PickleWriter(
        output_dir=output_dir,
        config=output_config(),
        prediction_bounds=PredictionBounds(2, 3),
        splits=None,
    )

    expected = encode_scene_record(
        scene,
        dtype=np.float32,
        prediction_bounds=PredictionBounds(2, 3),
    )
    writer.write(scene)
    writer.finish_local()

    reader = PickleReader(output_dir)
    assert len(reader) == 1
    assert_scene_record_equal(reader[0], expected)


@pytest.mark.parametrize("predownload", [None, 16])
def test_mds_writer_roundtrip(tmp_path: Path, scene: Scene, predownload: int | None) -> None:
    pytest.importorskip("streaming")
    scene = replace(scene, dataset="demo")

    from prejectory.io.backends.mds import MDSDatasetWriter
    from prejectory.io.readers import MDSReader

    output_dir = tmp_path / "mds"
    writer = MDSDatasetWriter(
        output_dir=output_dir,
        config=output_config(),
        splits=None,
        parallel=False,
    )

    expected = encode_scene_record(scene, dtype=np.float32)
    writer.write(scene)
    writer.finish_local()
    writer.finish_final()

    reader = (
        MDSReader(path=output_dir)
        if predownload is None
        else MDSReader(path=output_dir, predownload=predownload)
    )
    backend = reader._backend  # pyright: ignore[reportPrivateUsage]  # ruff: ignore[private-member-access]
    assert backend.predownload == (64 if predownload is None else predownload)
    assert len(reader) == 1
    assert reader[0].ego_agent_id == 10
    assert_scene_record_equal(reader[0], expected)


@pytest.mark.parametrize("splits", [None, (), (DatasetSplit.TRAIN,)])
def test_mds_parallel_writer_merges_worker_outputs(
    tmp_path: Path, scene: Scene, splits: tuple[DatasetSplit, ...] | None
) -> None:
    pytest.importorskip("streaming")
    from prejectory.io.backends.mds import MDSDatasetWriter
    from prejectory.io.readers import MDSReader

    split = next(iter(splits or (None,)))
    for worker_id in range(2):
        writer = MDSDatasetWriter(
            output_dir=tmp_path,
            config=output_config(),
            splits=splits,
            parallel=True,
            parallel_group=worker_id,
        )
        writer.write(replace(scene, scene_number=worker_id, split_assignment=split))
        writer.finish_local()
    # Exercise both empty and populated split iterators during finalization.
    MDSDatasetWriter.finish_dataset(
        output_dir=tmp_path, splits=iter(splits) if splits is not None else None, parallel=True
    )
    reader = MDSReader(path=tmp_path, split=split)
    assert len(reader) == 2
    for record in reader:
        expected = encode_scene_record(
            replace(scene, scene_number=record.scene_number), dtype=np.float32
        )
        assert_scene_record_equal(record, expected)
    assert {reader[i].scene_number for i in range(len(reader))} == {0, 1}


def _packed_config(compression_level: int | None) -> OutputConfig:
    config = output_config()
    packed = config.packed.model_copy(update={"compression_level": compression_level})
    return config.model_copy(update={"packed": packed})


PACKED_COMPRESSION = pytest.mark.parametrize(
    "compression_level", [None, 3], ids=["uncompressed", "zstd"]
)


@PACKED_COMPRESSION
def test_packed_writer_roundtrip_across_worker_parts(
    tmp_path: Path, scene: Scene, compression_level: int | None
) -> None:
    from prejectory.io.backends.packed import PackedDatasetWriter
    from prejectory.io.readers import PackedReader

    scene = replace(scene, dataset="demo")
    bounds = PredictionBounds(2, 3)
    for worker_id, scene_number in enumerate((7, 8)):
        writer = PackedDatasetWriter(
            output_dir=tmp_path,
            identifier=worker_id,
            config=_packed_config(compression_level),
            prediction_bounds=bounds,
        )
        writer.write(replace(scene, scene_number=scene_number))
        writer.finish_local()

    reader = PackedReader(tmp_path)
    assert len(reader) == 2
    assert reader[-1].scene_number == 8
    expected = encode_scene_record(scene, dtype=np.float32, prediction_bounds=bounds)
    assert_scene_record_equal(reader[0], replace(expected, scene_number=7))
    assert_scene_record_equal(reader[1], replace(expected, scene_number=8))
    with pytest.raises(IndexError):
        _ = reader[2]


@PACKED_COMPRESSION
def test_packed_writer_roundtrips_float64_and_missing_metadata(
    tmp_path: Path, scene: Scene, compression_level: int | None
) -> None:
    from prejectory.io.backends.packed import PackedDatasetWriter
    from prejectory.io.readers import PackedReader

    config = _packed_config(compression_level).model_copy(update={"precision": "float64"})
    writer = PackedDatasetWriter(tmp_path, identifier=0, config=config)
    writer.write(scene)
    writer.finish_local()

    record = PackedReader(tmp_path)[0]
    assert record.features.dtype == np.float64
    assert_scene_record_equal(record, encode_scene_record(scene, dtype=np.float64))


def test_packed_writer_flush_makes_scenes_readable(tmp_path: Path, scene: Scene) -> None:
    from prejectory.io.backends.packed import PackedDatasetWriter
    from prejectory.io.readers import PackedReader

    writer = PackedDatasetWriter(tmp_path, identifier=0, config=output_config())
    writer.write(replace(scene, scene_number=1))
    writer.flush_local()
    assert [record.scene_number for record in PackedReader(tmp_path)] == [1]

    writer.write(replace(scene, scene_number=2))
    # Unflushed scenes are not described by the index yet.
    assert len(PackedReader(tmp_path)) == 1
    writer.finish_local()
    assert [record.scene_number for record in PackedReader(tmp_path)] == [1, 2]


def test_packed_writer_preserves_empty_map_shapes(tmp_path: Path, scene: Scene) -> None:
    from prejectory.io.backends.packed import PackedDatasetWriter
    from prejectory.io.readers import PackedReader

    writer = PackedDatasetWriter(tmp_path, identifier=0, config=output_config())
    writer.write(replace(scene, map_key=None, map_resolver=None))
    writer.finish_local()

    record = PackedReader(tmp_path)[0]
    assert record.map_node_positions.shape == (0, 2)
    assert record.map_edge_indices.shape == (2, 0)
    assert record.map_edge_types.shape == (0,)


@PACKED_COMPRESSION
def test_packed_reader_returns_read_only_views_and_pickles(
    tmp_path: Path, scene: Scene, compression_level: int | None
) -> None:
    import pickle  # ruff: ignore[suspicious-pickle-import]

    from prejectory.io.backends.packed import PackedDatasetWriter
    from prejectory.io.readers import PackedReader

    writer = PackedDatasetWriter(tmp_path, identifier=0, config=_packed_config(compression_level))
    for number in range(3):
        writer.write(replace(scene, scene_number=number))
    writer.finish_local()

    reader = PackedReader(tmp_path)
    record = reader[1]
    assert not record.features.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        record.features[:] = 0
    record.position_offset[:] = 123  # offsets are copies
    assert not np.array_equal(reader[1].position_offset, record.position_offset)

    restored = pickle.loads(pickle.dumps(reader))  # ruff: ignore[suspicious-pickle-usage]
    assert [r.scene_number for r in restored] == [0, 1, 2]
    assert_scene_record_equal(restored[2], reader[2])


def test_packed_writer_rejects_unconfigured_split(tmp_path: Path, scene: Scene) -> None:
    from prejectory.core.errors import ConfigurationError
    from prejectory.io.backends.packed import PackedDatasetWriter

    writer = PackedDatasetWriter(
        tmp_path, identifier=0, config=output_config(), splits=[DatasetSplit.TRAIN]
    )
    with pytest.raises(ConfigurationError, match="no packed writer"):
        writer.write(replace(scene, split_assignment=DatasetSplit.VAL))


@PACKED_COMPRESSION
def test_packed_reader_rejects_truncated_part(
    tmp_path: Path, scene: Scene, compression_level: int | None
) -> None:
    from prejectory.io.backends.packed import PackedDatasetWriter
    from prejectory.io.readers import PackedReader

    writer = PackedDatasetWriter(tmp_path, identifier=0, config=_packed_config(compression_level))
    writer.write(scene)
    writer.finish_local()
    part = tmp_path / "unsplit" / "part-00000.bin"
    _ = part.write_bytes(part.read_bytes()[:-1])

    with pytest.raises(ValueError, match="shorter than its index"):
        _ = PackedReader(tmp_path)


def test_packed_compression_shrinks_parts_and_is_recorded(tmp_path: Path, scene: Scene) -> None:
    import json

    from prejectory.io.backends.packed import PackedDatasetWriter
    from prejectory.io.readers import PackedReader

    sizes: dict[int | None, int] = {}
    for level in (None, 3):
        root = tmp_path / str(level)
        writer = PackedDatasetWriter(root, identifier=0, config=_packed_config(level))
        for number in range(4):
            writer.write(replace(scene, scene_number=number))
        writer.finish_local()
        split = root / "unsplit"
        sizes[level] = (split / "part-00000.bin").stat().st_size
        described = json.loads((split / "format.json").read_text(encoding="utf-8"))
        assert described["compression"] == ("none" if level is None else "zstd")
        assert described["compression_level"] == level
        assert [record.scene_number for record in PackedReader(root)] == [0, 1, 2, 3]
    assert sizes[3] < sizes[None]


def test_packed_reader_rejects_unknown_compression(tmp_path: Path, scene: Scene) -> None:
    import json

    from prejectory.io.backends.packed import PackedDatasetWriter
    from prejectory.io.readers import PackedReader

    writer = PackedDatasetWriter(tmp_path, identifier=0, config=output_config())
    writer.write(scene)
    writer.finish_local()
    path = tmp_path / "unsplit" / "format.json"
    described = json.loads(path.read_text(encoding="utf-8"))
    _ = path.write_text(json.dumps(described | {"compression": "lz4"}), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported packed compression"):
        _ = PackedReader(tmp_path)


def test_packed_zstandard_fallback_reads_standard_library_frames(
    tmp_path: Path, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("zstandard")
    import importlib

    from prejectory.io.backends.packed import PackedDatasetWriter
    from prejectory.io.encoding import packed as layout
    from prejectory.io.readers import PackedReader

    def write(root: Path) -> None:
        writer = PackedDatasetWriter(root, identifier=0, config=_packed_config(3))
        writer.write(scene)
        writer.finish_local()

    write(tmp_path / "native")
    expected = PackedReader(tmp_path / "native")[0]

    real_import = importlib.import_module

    def without_stdlib_zstd(name: str, package: str | None = None) -> object:
        if name == "compression.zstd":
            raise ModuleNotFoundError(name)
        return real_import(name, package)

    layout.zstd_codec.cache_clear()
    monkeypatch.setattr(importlib, "import_module", without_stdlib_zstd)
    try:
        assert_scene_record_equal(PackedReader(tmp_path / "native")[0], expected)
        write(tmp_path / "fallback")
    finally:
        monkeypatch.undo()
        layout.zstd_codec.cache_clear()
    assert_scene_record_equal(PackedReader(tmp_path / "fallback")[0], expected)


def test_zarr_writer_roundtrip_across_worker_shards(tmp_path: Path, scene: Scene) -> None:
    pytest.importorskip("zarr")
    from prejectory.io.backends.zarr import ZarrDatasetWriter
    from prejectory.io.readers import ZarrReader

    scene = replace(scene, dataset="demo")
    output_dir = tmp_path / "zarr"
    bounds = PredictionBounds(2, 3)
    for worker_id, scene_number in enumerate((7, 8)):
        writer = ZarrDatasetWriter(
            output_dir=output_dir,
            identifier=worker_id,
            config=output_config(),
            prediction_bounds=bounds,
        )
        writer.write(replace(scene, scene_number=scene_number))
        writer.finish_local()

    reader = ZarrReader(output_dir)
    assert len(reader) == 2
    assert reader[-1].scene_number == 8
    expected = encode_scene_record(scene, dtype=np.float32, prediction_bounds=bounds)
    assert_scene_record_equal(reader[0], expected)


def test_zarr_writer_flushes_without_closing_shard(tmp_path: Path, scene: Scene) -> None:
    pytest.importorskip("zarr")
    from prejectory.io.backends.zarr import ZarrDatasetWriter
    from prejectory.io.readers import ZarrReader

    writer = ZarrDatasetWriter(tmp_path, identifier=0, config=output_config())
    writer.write(replace(scene, scene_number=1))
    writer.flush_local()
    assert [record.scene_number for record in ZarrReader(tmp_path)] == [1]

    writer.write(replace(scene, scene_number=2))
    writer.flush_local()
    writer.finish_local()
    ZarrDatasetWriter.finish_dataset(tmp_path, splits=None)
    assert [record.scene_number for record in ZarrReader(tmp_path)] == [1, 2]


def test_zarr_writer_preserves_empty_map_shapes(tmp_path: Path, scene: Scene) -> None:
    pytest.importorskip("zarr")
    from prejectory.io.backends.zarr import ZarrDatasetWriter
    from prejectory.io.readers import ZarrReader

    writer = ZarrDatasetWriter(tmp_path, identifier=0, config=output_config())
    writer.write(replace(scene, map_key=None, map_resolver=None))
    writer.finish_local()

    record = ZarrReader(tmp_path)[0]
    assert record.map_node_positions.shape == (0, 2)
    assert record.map_edge_indices.shape == (2, 0)


def test_zarr_chunk_cache_crosses_chunks_without_sharing_records(
    tmp_path: Path, scene: Scene
) -> None:
    pytest.importorskip("zarr")
    from prejectory.config.models import ZarrOutputConfig
    from prejectory.io.backends.zarr import ZarrDatasetWriter
    from prejectory.io.readers import ZarrReader

    config = output_config().model_copy(
        update={"zarr": ZarrOutputConfig(agent_chunk=3, map_node_chunk=3, map_edge_chunk=1)}
    )
    writer = ZarrDatasetWriter(tmp_path, identifier=0, config=config)
    for number in range(3):
        writer.write(replace(scene, scene_number=number))
    writer.finish_local()

    reader = ZarrReader(tmp_path)
    expected = encode_scene_record(scene, dtype=np.float32)
    for number in (1, 0, 2, 1):
        actual = reader[number]
        assert_scene_record_equal(actual, replace(expected, scene_number=number))

    first = reader[0]
    first.features[:] = 123
    first.position_offset[:] = 123
    first.map_node_positions[:] = 123
    first.map_edge_indices[:] = 123
    assert_scene_record_equal(reader[0], replace(expected, scene_number=0))


def test_zarr_reader_evicts_cached_shards(
    tmp_path: Path, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("zarr")
    from prejectory.io.backends.zarr import ZarrDatasetWriter
    from prejectory.io.readers import ZarrReader
    from prejectory.io.readers import zarr as zarr_reader

    for identifier in range(2):
        writer = ZarrDatasetWriter(tmp_path, identifier=identifier, config=output_config())
        writer.write(replace(scene, scene_number=identifier))
        writer.finish_local()

    monkeypatch.setattr(zarr_reader, "_MAX_CACHED_SHARD_BYTES", 1)
    reader = ZarrReader(tmp_path)
    for index in (0, 1, 0):
        assert reader[index].scene_number == index
        assert len(reader._readers) == 1  # ruff: ignore[private-member-access]  # pyright: ignore[reportPrivateUsage]


def test_zarr_cached_slice_rejects_invalid_bounds(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    from prejectory.io.readers.zarr import _LastChunk  # pyright: ignore[reportPrivateUsage]

    array = zarr.open_array(tmp_path / "array.zarr", mode="w", shape=(2,), chunks=(1,))
    with pytest.raises(IndexError, match="Invalid cached Zarr slice"):
        _ = _LastChunk(array).read(2, 3)


def test_mds_reader_combines_streams_with_per_row_prediction_bounds(
    tmp_path: Path,
    scene: Scene,
) -> None:
    pytest.importorskip("streaming")
    from streaming import Stream

    from prejectory.io.backends.mds import MDSDatasetWriter
    from prejectory.io.readers import MDSReader

    roots: list[Path] = []
    for index, bounds in enumerate((PredictionBounds(1, 3), PredictionBounds(2, 3))):
        root = tmp_path / f"stream-{index}"
        writer = MDSDatasetWriter(
            output_dir=root,
            config=output_config(),
            prediction_bounds=bounds,
            splits=None,
            parallel=False,
        )
        writer.write(replace(scene, scene_number=index))
        writer.finish_local()
        roots.append(root)

    reader = MDSReader(
        streams=[Stream(local=str(root), split="unsplit") for root in roots],
        shuffle=True,
        batch_size=1,
    )
    records = list(reader)

    assert {(record.prediction_origin, record.prediction_end) for record in records} == {
        (1, 3),
        (2, 3),
    }
    assert {
        (record.forecast().observation_length, record.forecast().future_length)
        for record in records
    } == {(1, 2), (2, 1)}


@pytest.mark.parametrize("adapter", ["torch", "pyg"])
def test_mds_iterable_adapters_partition_spawned_persistent_workers(
    tmp_path: Path, scene: Scene, adapter: str
) -> None:
    streaming = pytest.importorskip("streaming")
    torch = pytest.importorskip("torch")
    from prejectory.io.backends.mds import MDSDatasetWriter
    from prejectory.io.readers.mds import MDSReader

    if adapter == "pyg":
        pytest.importorskip("torch_geometric")
        from prejectory.io.adapters.pyg import IterableHeteroSceneDataset as Adapter
    else:
        from prejectory.io.adapters.torch import IterableTorchSceneDataset as Adapter

    roots: list[Path] = []
    for stream_id in range(3):
        root = tmp_path / str(stream_id)
        writer = MDSDatasetWriter(
            output_dir=root, config=output_config(), splits=None, parallel=False
        )
        for index in range(4):
            writer.write(replace(scene, scene_number=stream_id * 4 + index))
        writer.finish_local()
        roots.append(root)
    reader = MDSReader(
        streams=[streaming.Stream(local=str(root), split="unsplit") for root in roots],
        shuffle=True,
        batch_size=2,
    )
    loader = torch.utils.data.DataLoader(
        Adapter(reader),
        batch_size=2,
        num_workers=2,
        multiprocessing_context="spawn",
        persistent_workers=True,
        collate_fn=list,
    )
    for _ in range(2):
        numbers = [int(record.scene_number) for batch in loader for record in batch]
        assert sorted(numbers) == list(range(12))


def test_mds_encoder_decoder_roundtrip(scene: Scene) -> None:
    scene = replace(scene, dataset="demo")
    expected = encode_scene_record(
        scene,
        dtype=np.float32,
        prediction_bounds=PredictionBounds(2, 3),
    )
    record = encode_mds_row(expected)
    decoded = decode_mds_row(record)

    assert_scene_record_equal(decoded, expected)


def test_split_scene_record_preserves_identity(scene: Scene) -> None:
    record = encode_scene_record(scene, dtype=np.float32)

    split = record.forecast(PredictionBounds(2, int(record.features.shape[1])))

    np.testing.assert_array_equal(split.agent_ids, record.agent_ids)
    assert split.ego_agent_id == record.ego_agent_id


def test_manifest_write_and_read_roundtrip(tmp_path: Path) -> None:
    manifest = DatasetManifest(
        dataset="test_dataset",
        storage_backend="pickle",
        prejectory_version="2.0.0",
        source_trajectory_schema="positions_only",
        source_trajectory_schema_fields=("frame", "id", "x", "y", "agent_category"),
        trajectory_schema="canonical",
        trajectory_schema_fields=(
            "frame",
            "id",
            "x",
            "y",
            "vx",
            "vy",
            "ax",
            "ay",
            "yaw",
            "agent_category",
        ),
        derived_features=("vx", "vy", "yaw"),
        feature_columns=("x", "y", "vx", "vy", "ax", "ay", "yaw"),
        horizon_frames=10,
        precision="float32",
        recenter_positions=True,
        has_map=True,
        sample_time=0.1,
        original_sample_time=0.1,
        prediction_task=PredictionTaskManifest(
            name="benchmark",
            source_prediction_origin=4,
            source_prediction_end=10,
            prediction_origin=4,
            prediction_end=10,
        ),
    )

    write_manifest(tmp_path, manifest)
    loaded = read_manifest(tmp_path)

    assert loaded == manifest
    assert loaded.dataset_names == ("test_dataset",)


def test_manifest_rejects_legacy_pre_rename_format() -> None:
    with pytest.raises(ManifestCompatibilityError, match=r"version '1'.*Supported version: 3"):
        _ = DatasetManifest.from_json_dict({"format_version": 1})


def test_manifest_rejects_bad_prediction_bounds() -> None:
    with pytest.raises(ValueError, match="effective prediction bounds"):
        _ = DatasetManifest(
            dataset="test_dataset",
            storage_backend="pickle",
            prejectory_version="2.0.0",
            source_trajectory_schema="positions_only",
            source_trajectory_schema_fields=("frame", "id", "x", "y", "agent_category"),
            trajectory_schema="canonical",
            trajectory_schema_fields=(
                "frame",
                "id",
                "x",
                "y",
                "vx",
                "vy",
                "ax",
                "ay",
                "yaw",
                "agent_category",
            ),
            derived_features=("vx", "vy", "yaw"),
            feature_columns=("x", "y", "vx", "vy", "ax", "ay", "yaw"),
            horizon_frames=10,
            precision="float32",
            recenter_positions=True,
            has_map=True,
            sample_time=0.1,
            original_sample_time=0.1,
            prediction_task=PredictionTaskManifest(
                name=None,
                source_prediction_origin=4,
                source_prediction_end=11,
                prediction_origin=4,
                prediction_end=11,
            ),
        )


def _build_pickle_reader(
    tmp_path: Path,
    scene: Scene,
    *,
    bounds: PredictionBounds | None = None,
) -> tuple[PickleReader, SceneRecord]:
    scene = replace(scene, dataset="demo")
    output_dir = tmp_path / "pickle"
    writer = PickleWriter(
        output_dir=output_dir,
        config=output_config(),
        prediction_bounds=bounds,
        splits=None,
    )

    expected = encode_scene_record(scene, dtype=np.float32, prediction_bounds=bounds)
    writer.write(scene)
    writer.finish_local()

    return PickleReader(output_dir), expected


def _to_numpy(tensor: torch.Tensor) -> npt.NDArray[Any]:
    return tensor.detach().cpu().numpy()


def _assert_tensor_allclose(tensor: torch.Tensor, expected: npt.NDArray[Any]) -> None:
    np.testing.assert_allclose(_to_numpy(tensor), expected)


def _assert_tensor_array_equal(tensor: torch.Tensor, expected: npt.NDArray[Any]) -> None:
    np.testing.assert_array_equal(_to_numpy(tensor), expected)


def test_torch_dataset_roundtrip(tmp_path: Path, scene: Scene) -> None:
    pytest.importorskip("torch")
    from prejectory.io.adapters.torch import TorchSceneDataset

    reader, expected = _build_pickle_reader(tmp_path, scene)
    dataset = TorchSceneDataset(reader)
    record = dataset[0]
    assert next(iter(dataset)).scene_number == record.scene_number

    assert record.scene_number == expected.scene_number
    assert record.dataset_id == expected.dataset_id
    _assert_tensor_allclose(record.position_offset, expected.position_offset)
    _assert_tensor_array_equal(record.agent_ids, expected.agent_ids)
    _assert_tensor_array_equal(record.agent_types, expected.agent_types)
    assert record.ego_agent_id == expected.ego_agent_id
    _assert_tensor_array_equal(record.screened_agent_mask, expected.screened_agent_mask)
    _assert_tensor_allclose(record.features, expected.features)
    _assert_tensor_array_equal(record.valid_mask, expected.valid_mask)
    _assert_tensor_allclose(record.map_node_positions, expected.map_node_positions)
    _assert_tensor_array_equal(record.map_edge_indices, expected.map_edge_indices)
    _assert_tensor_array_equal(record.map_node_types, expected.map_node_types)
    _assert_tensor_array_equal(record.map_edge_types, expected.map_edge_types)


def test_torch_scene_record_splits_features(tmp_path: Path, scene: Scene) -> None:
    pytest.importorskip("torch")
    from prejectory.io.adapters.torch import TorchSceneDataset

    reader, expected = _build_pickle_reader(tmp_path, scene)
    record = TorchSceneDataset(reader)[0]
    split = record.forecast(PredictionBounds(2, int(record.features.shape[1])))

    assert split.scene_number == expected.scene_number
    assert split.dataset_id == expected.dataset_id
    _assert_tensor_allclose(split.position_offset, expected.position_offset)
    _assert_tensor_array_equal(split.agent_ids, expected.agent_ids)
    assert split.ego_agent_id == expected.ego_agent_id
    _assert_tensor_allclose(split.history_features, expected.features[:, :2])
    _assert_tensor_array_equal(split.history_mask, expected.valid_mask[:, :2])
    _assert_tensor_allclose(split.future_features, expected.features[:, 2:])
    _assert_tensor_array_equal(split.future_mask, expected.valid_mask[:, 2:])
    _assert_tensor_array_equal(split.map_edge_indices, expected.map_edge_indices)


def test_torch_forecast_dataset_uses_row_bounds_and_explicit_override(
    tmp_path: Path,
    scene: Scene,
) -> None:
    pytest.importorskip("torch")
    from prejectory.io.adapters.torch import TorchForecastDataset

    reader, expected = _build_pickle_reader(tmp_path, scene, bounds=PredictionBounds(2, 3))
    split = TorchForecastDataset(reader)[0]
    _assert_tensor_allclose(split.history_features, expected.features[:, :2])
    _assert_tensor_allclose(split.future_features, expected.features[:, 2:3])

    overridden = TorchForecastDataset(reader, bounds=PredictionBounds(1, 2))[0]
    _assert_tensor_allclose(overridden.history_features, expected.features[:, :1])
    _assert_tensor_allclose(overridden.future_features, expected.features[:, 1:2])


def test_torch_forecast_dataset_rejects_task_free_record(tmp_path: Path, scene: Scene) -> None:
    pytest.importorskip("torch")
    from prejectory.io.adapters.torch import TorchForecastDataset

    reader, _ = _build_pickle_reader(tmp_path, scene)
    with pytest.raises(ValueError, match="no prediction bounds"):
        _ = TorchForecastDataset(reader)[0]


def test_pyg_dataset_roundtrip(tmp_path: Path, scene: Scene) -> None:
    pytest.importorskip("torch_geometric")
    from prejectory.io.adapters.pyg import HeteroSceneDataset

    reader, expected = _build_pickle_reader(tmp_path, scene)
    dataset = HeteroSceneDataset(reader)
    record = dataset.get(0)
    assert next(iter(dataset)).scene_number == record.scene_number

    assert record.scene_number == expected.scene_number
    assert record.dataset_id == (-1 if expected.dataset_id is None else expected.dataset_id)
    _assert_tensor_allclose(record.position_offset, expected.position_offset)
    _assert_tensor_allclose(record["agent"].features, expected.features)
    _assert_tensor_array_equal(record["agent"].agent_id, expected.agent_ids)
    _assert_tensor_array_equal(record["agent"].valid_mask, expected.valid_mask)
    _assert_tensor_array_equal(record["agent"].agent_type, expected.agent_types)
    _assert_tensor_array_equal(record["agent"].screened_agent_mask, expected.screened_agent_mask)
    _assert_tensor_allclose(record["map"].x, expected.map_node_positions)
    _assert_tensor_array_equal(record["map"].node_type, expected.map_node_types)
    _assert_tensor_array_equal(
        record["map", "connects", "map"].edge_index,
        expected.map_edge_indices,
    )
    _assert_tensor_array_equal(record["map", "connects", "map"].edge_type, expected.map_edge_types)
    assert record.ego_agent_id == expected.ego_agent_id


def test_pyg_collate_pads_full_horizon(tmp_path: Path, scene: Scene) -> None:
    pytest.importorskip("torch_geometric")
    from prejectory.io.adapters.pyg import HeteroSceneDataset, collate_hetero_with_time_padding

    reader, _ = _build_pickle_reader(tmp_path, scene)
    record = HeteroSceneDataset(reader).get(0)

    shorter = record.clone()
    shorter["agent"].features = shorter["agent"].features[:, :1, :]
    shorter["agent"].valid_mask = shorter["agent"].valid_mask[:, :1]

    batch = collate_hetero_with_time_padding([shorter, record])

    assert int(batch["agent"].features.size(1)) == int(record["agent"].features.size(1))


def test_pyg_forecast_collate_aligns_history_and_future(tmp_path: Path, scene: Scene) -> None:
    pytest.importorskip("torch_geometric")
    from prejectory.io.adapters.pyg import (
        HeteroForecastDataset,
        collate_forecast_hetero_with_time_padding,
    )

    reader, _ = _build_pickle_reader(tmp_path, scene)
    short_history = HeteroForecastDataset(reader, bounds=PredictionBounds(1, 3)).get(0)
    long_history = HeteroForecastDataset(reader, bounds=PredictionBounds(2, 3)).get(0)
    batch = collate_forecast_hetero_with_time_padding([short_history, long_history])

    assert tuple(batch["agent"].history_features.shape[1:]) == (2, 7)
    assert tuple(batch["agent"].future_features.shape[1:]) == (2, 7)
    assert not bool(batch["agent"].history_mask[:2, 0].any())
    assert not bool(batch["agent"].future_mask[2:, 1].any())


@pytest.mark.parametrize("forecast", [False, True])
def test_pyg_collation_preserves_inputs_and_owns_batch_tensors(
    tmp_path: Path, scene: Scene, *, forecast: bool
) -> None:
    pytest.importorskip("torch_geometric")
    torch = pytest.importorskip("torch")
    from torch_geometric.data import HeteroData

    from prejectory.io.adapters.pyg import (
        HeteroForecastDataset,
        HeteroSceneDataset,
        collate_forecast_hetero_with_time_padding,
        collate_hetero_with_time_padding,
    )

    reader, _ = _build_pickle_reader(tmp_path, scene, bounds=PredictionBounds(2, 3))
    if forecast:
        records = [
            HeteroForecastDataset(reader, bounds=PredictionBounds(1, 3)).get(0),
            HeteroForecastDataset(reader, bounds=PredictionBounds(2, 3)).get(0),
        ]
        collate = collate_forecast_hetero_with_time_padding
    else:
        records = [HeteroSceneDataset(reader).get(0), HeteroSceneDataset(reader).get(0)]
        records[0]["agent"].features = records[0]["agent"].features[:, :1]
        records[0]["agent"].valid_mask = records[0]["agent"].valid_mask[:, :1]
        collate = collate_hetero_with_time_padding
    originals = [record.clone() for record in records]
    batch = collate(records)
    assert isinstance(batch, HeteroData)

    def assert_unchanged() -> None:
        for record, original in zip(records, originals, strict=True):
            for store, expected in zip(record.stores, original.stores, strict=True):
                assert set(store.keys()) == set(expected.keys())
                for key, value in expected.items():
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(store[key], value, equal_nan=True)

    assert_unchanged()
    for store in batch.stores:
        for value in store.values():
            if isinstance(value, torch.Tensor):
                _ = value.zero_()
    assert_unchanged()
