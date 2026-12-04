"""Compare storage backends at a realistic scale, outside pytest.

Writes the same scenes with every backend, then measures write time, disk
size, and read speed across several datasets mixed together: open time,
sequential and shuffled indexed reads with a warm and a cold page cache, MDS's
own shuffled stream iteration, and a shuffled Torch DataLoader with workers.

Synthetic mode writes generated ``SceneRecord`` objects with the low-level
record writers. Real mode processes raw datasets once, keeps the scenes in
memory, and feeds them to each backend's production ``DatasetWriter``; the time
spent encoding scenes to records is measured separately and subtracted.

Examples
--------
    uv run python tests/benchmarks/compare_backends.py --work .cache/backend-bench \
        synthetic --datasets 3 --scenes 3000
    uv run python tests/benchmarks/compare_backends.py --work .cache/backend-bench \
        real --datasets highd,ind,argoverse2,eth --limit 1000
"""

# ruff: file-ignore[print, import-outside-top-level, any-type]
# pyright: reportPrivateUsage=false, reportMissingTypeStubs=false

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle  # ruff: ignore[suspicious-pickle-import]
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prejectory.io.base import DatasetWriter, WriterProvider

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from prejectory.core.scene import Scene
    from prejectory.io.records import SceneRecord
    from prejectory.runtime.types import ExecutionPlan

BACKENDS = ("packed", "packed-zstd1", "packed-zstd3", "pickle", "mds", "zarr")
SEED = 7
TOUCH_STRIDE = 256


@dataclass
class Result:
    rows: dict[str, dict[str, float]] = field(default_factory=dict)

    def put(self, backend: str, metric: str, value: float) -> None:
        self.rows.setdefault(backend, {})[metric] = value
        print(f"  {backend:<12} {metric:<34} {value:10.3f}", flush=True)


# ---------------------------------------------------------------- utilities


def zstd_level(backend: str) -> int | None:
    """Return the zstd level of a ``packed-zstdN`` variant, or None."""
    prefix = "packed-zstd"
    return int(backend.removeprefix(prefix)) if backend.startswith(prefix) else None


def touch(record: SceneRecord) -> int:
    """Read every page of every array so lazy readers pay the full I/O cost."""
    total = 0
    for array in (
        record.features,
        record.valid_mask,
        record.agent_ids,
        record.agent_types,
        record.screened_agent_mask,
        record.map_node_positions,
        record.map_node_types,
        record.map_edge_indices,
        record.map_edge_types,
    ):
        if array.size:
            total += int(np.asarray(array).reshape(-1).view(np.uint8)[::TOUCH_STRIDE].sum())
    return total


def drop_page_cache(root: Path) -> None:
    """Evict a directory tree from the page cache without root privileges."""
    os.sync()
    for path in root.rglob("*"):
        if path.is_file():
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def disk_bytes(root: Path) -> int:
    return sum(p.stat().st_blocks * 512 for p in root.rglob("*") if p.is_file())


def split_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def clean_mds_shared_memory() -> None:
    from streaming.base.util import clean_stale_shared_memory

    _ = gc.collect()
    clean_stale_shared_memory()


# ---------------------------------------------------------------- readers


class Concat:
    """Map-style concatenation of several readers."""

    def __init__(self, readers: Sequence[Any]) -> None:
        self.readers: list[Any] = list(readers)
        self.ends: list[int] = np.cumsum([len(r) for r in self.readers]).tolist()

    def __len__(self) -> int:
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, at: int) -> SceneRecord:
        from bisect import bisect_right

        source = bisect_right(self.ends, at)
        return self.readers[source][at - (self.ends[source - 1] if source else 0)]


def open_readers(backend: str, roots: Sequence[Path]) -> list[Any]:
    readers: list[Any] = []
    for root in roots:
        for split in split_dirs(root):
            if backend.startswith("packed"):
                from prejectory.io.readers.packed import PackedReader

                readers.append(PackedReader(root, split.name))
            elif backend == "zarr":
                from prejectory.io.readers.zarr import ZarrReader

                readers.append(ZarrReader(root, split.name))
            elif backend == "pickle":
                from prejectory.io.readers.pickle import PickleReader

                readers.append(PickleReader(root, split.name))
            else:
                from prejectory.io.readers.mds import MDSReader

                readers.append(MDSReader(path=root, split=split.name))
    return readers


def mds_streams(roots: Sequence[Path]) -> list[Any]:
    from streaming import Stream

    return [
        Stream(local=str(root), split=split.name) for root in roots for split in split_dirs(root)
    ]


def mds_stream_reader(roots: Sequence[Path], *, shuffle: bool) -> Any:
    from prejectory.io.readers.mds import MDSReader

    clean_mds_shared_memory()
    return MDSReader(streams=mds_streams(roots), shuffle=shuffle, shuffle_seed=SEED, batch_size=32)


# ---------------------------------------------------------------- read benchmarks


def time_reads(reader: Any, order: Sequence[int] | np.ndarray) -> float:
    start = time.perf_counter()
    for at in order:
        _ = touch(reader[int(at)])
    return (time.perf_counter() - start) / max(1, len(order)) * 1e3


def time_iteration(iterable: Any, limit: int) -> float:
    iterator = iter(iterable)
    count = 0
    start = time.perf_counter()
    for record in iterator:
        _ = touch(record)
        count += 1
        if count >= limit:
            break
    return (time.perf_counter() - start) / max(1, count) * 1e3


def bench_reads(
    result: Result, backend: str, roots: Sequence[Path], reads: int, workers: int
) -> None:
    def fresh() -> Concat:
        if backend == "mds":
            clean_mds_shared_memory()
        return Concat(open_readers(backend, roots))

    drop_page_cache(roots[0].parent)
    start = time.perf_counter()
    mixed = fresh()
    for reader in mixed.readers:
        _ = touch(reader[0])
    result.put(backend, "open all sources, cold (ms)", (time.perf_counter() - start) * 1e3)
    total = len(mixed)
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(total)[:reads]
    sequential = np.arange(min(total, reads))

    # Warm the cache once with a full pass, then measure warm reads.
    _ = time_reads(mixed, np.arange(total))
    result.put(backend, "sequential, warm (ms/scene)", time_reads(mixed, sequential))
    result.put(backend, "shuffled, warm (ms/scene)", time_reads(mixed, shuffled))

    del mixed
    drop_page_cache(roots[0].parent)
    mixed = fresh()
    result.put(backend, "shuffled, cold (ms/scene)", time_reads(mixed, shuffled))
    del mixed

    if backend == "mds":
        # MDS's own path: streams shuffled together and iterated.
        _ = time_iteration(mds_stream_reader(roots, shuffle=True), total)
        result.put(
            backend,
            "stream shuffle iter, warm (ms/scene)",
            time_iteration(mds_stream_reader(roots, shuffle=True), reads),
        )
        drop_page_cache(roots[0].parent)
        result.put(
            backend,
            "stream shuffle iter, cold (ms/scene)",
            time_iteration(mds_stream_reader(roots, shuffle=True), reads),
        )

    if workers:
        result.put(
            backend,
            f"DataLoader x{workers}, warm (ms/scene)",
            bench_loader(backend, roots, workers),
        )
    _ = gc.collect()


def _identity(records: list[Any]) -> list[Any]:
    return records


def bench_loader(backend: str, roots: Sequence[Path], workers: int) -> float:
    """Return steady-state ms per scene for one shuffled epoch, after the first batch."""
    import torch
    from torch.utils.data import ConcatDataset, DataLoader

    from prejectory.io.adapters.torch import IterableTorchSceneDataset, TorchSceneDataset

    if backend == "mds":
        dataset: Any = IterableTorchSceneDataset(mds_stream_reader(roots, shuffle=True))
        shuffle = False
    else:
        dataset = ConcatDataset[Any]([TorchSceneDataset(r) for r in open_readers(backend, roots)])
        shuffle = True
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=_identity,
        multiprocessing_context="spawn",
        prefetch_factor=4,
        generator=torch.Generator().manual_seed(SEED),
    )
    iterator = iter(loader)
    first = next(iterator)
    count = 0
    start = time.perf_counter()
    for batch in iterator:
        count += len(batch)
    elapsed = time.perf_counter() - start
    del first, iterator, loader
    return elapsed / max(1, count) * 1e3


# ---------------------------------------------------------------- synthetic


def write_records(backend: str, root: Path, records: Sequence[SceneRecord]) -> None:
    split = root / "unsplit"
    if backend.startswith("packed"):
        from prejectory.io.backends.packed import _PackedPart

        part = _PackedPart.create(split, "part-00000", compression_level=zstd_level(backend))
        for record in records:
            part.append(record)
        part.close()
    elif backend == "pickle":
        split.mkdir(parents=True)
        for record in records:
            with (split / f"{record.scene_number:08d}.pkl").open("wb") as handle:
                pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)
    elif backend == "mds":
        from streaming import MDSWriter

        from prejectory.config.models import MDSOutputConfig
        from prejectory.io.encoding.mds import encode_mds_row, mds_columns

        columns = mds_columns("float32")
        size_limit = MDSOutputConfig().size_limit
        with MDSWriter(out=str(split), columns=columns, size_limit=size_limit) as writer:
            for record in records:
                writer.write(dict(encode_mds_row(record)))
    else:
        from prejectory.config.models import ZarrOutputConfig
        from prejectory.io.backends.zarr import ZarrDatasetWriter, _ZarrShard

        shard = _ZarrShard.create(
            split / "part-00000.zarr", record=records[0], config=ZarrOutputConfig()
        )
        for record in records:
            shard.append(record)
        shard.flush()
        ZarrDatasetWriter.finish_dataset(root, splits=None)


def run_synthetic(args: argparse.Namespace) -> Result:
    from tests.benchmarks.conftest import _make_record

    rng = np.random.default_rng(SEED)
    datasets = [
        [_make_record(d * args.scenes + i, rng) for i in range(args.scenes)]
        for d in range(args.datasets)
    ]
    work = Path(args.work) / "synthetic"
    result = Result()
    print(f"\nWrite {args.datasets} x {args.scenes} synthetic scenes", flush=True)
    roots: dict[str, list[Path]] = {}
    for backend in BACKENDS:
        base = work / backend
        shutil.rmtree(base, ignore_errors=True)
        roots[backend] = [base / f"ds{d}" for d in range(args.datasets)]
        start = time.perf_counter()
        for root, records in zip(roots[backend], datasets, strict=True):
            write_records(backend, root, records)
        os.sync()
        elapsed = time.perf_counter() - start
        result.put(
            backend, "write incl. sync (ms/scene)", elapsed / (args.datasets * args.scenes) * 1e3
        )
        result.put(backend, "disk size (MB)", disk_bytes(base) / 1e6)
    del datasets
    _ = gc.collect()
    print("\nRead mixed synthetic datasets", flush=True)
    for backend in BACKENDS:
        bench_reads(result, backend, roots[backend], args.reads, args.workers)
    return result


# ---------------------------------------------------------------- real


class _CaptureWriter(DatasetWriter):
    def __init__(self, scenes: list[Scene]) -> None:
        self.scenes: list[Scene] = scenes

    @override
    def write(self, scene: Scene) -> None:
        self.scenes.append(scene)


class _CaptureProvider(WriterProvider):
    def __init__(self) -> None:
        self.scenes: list[Scene] = []

    @override
    def open_worker(self, worker_id: int) -> DatasetWriter:
        return _CaptureWriter(self.scenes)


def resolve(dataset: str, backend: str, output_dir: Path, limit: int) -> ExecutionPlan:
    from prejectory.config import DatasetConfigPatch, OutputPatch, PackedOutputPatch, RuntimePatch
    from prejectory.runtime.api import resolve_request
    from prejectory.runtime.types import ExecutionRequest

    return resolve_request(
        ExecutionRequest(
            dataset=dataset,
            input_dir=Path(os.environ["TRAJ_DATA"]) / dataset,
            output_dir=output_dir,
            storage_backend="packed" if backend.startswith("packed") else backend,
            overrides=DatasetConfigPatch(
                runtime=RuntimePatch(jobs=1),
                output=OutputPatch(packed=PackedOutputPatch(compression_level=zstd_level(backend))),
            ),
            limit=limit,
            seed=SEED,
            overwrite=True,
        )
    )


@contextmanager
def capture_scenes(dataset: str, work: Path, limit: int) -> Generator[list[Scene]]:
    """Process scenes once; maps resolve lazily, so keep the executor open while used."""
    from prejectory.runtime.executor import open_executor

    plan = resolve(dataset, "null", work / "null" / dataset, limit)
    provider = _CaptureProvider()
    with open_executor(plan) as executor:
        _ = executor.execute(provider)
        yield provider.scenes


def encode_all(plan: ExecutionPlan, scenes: Sequence[Scene]) -> float:
    from prejectory.core.scene import get_trajectory_schema
    from prejectory.io.backends.provider import _prediction_bounds
    from prejectory.io.encoding import encode_scene_record

    config = plan.output_config
    schema = get_trajectory_schema(config.trajectory_schema)
    bounds = _prediction_bounds(plan)
    dtype = np.float32 if config.precision == "float32" else np.float64
    start = time.perf_counter()
    for scene in scenes:
        _ = encode_scene_record(
            scene,
            dtype=dtype,
            recenter_position=config.recenter_positions,
            trajectory_schema=schema,
            prediction_bounds=bounds,
        )
    return time.perf_counter() - start


def write_scenes(plan: ExecutionPlan, scenes: Sequence[Scene]) -> float:
    from prejectory.io.backends.provider import build_writer_provider

    provider = build_writer_provider(plan)
    start = time.perf_counter()
    writer = provider.open_worker(0)
    for scene in scenes:
        writer.write(scene)
    writer.finish_local()
    provider.finish_final()
    os.sync()
    return time.perf_counter() - start


def best_of(repeats: int, measure: Callable[[], float], reset: Callable[[], None]) -> float:
    times: list[float] = []
    for _ in range(repeats):
        reset()
        times.append(measure())
    return min(times)


def bench_real_writes(
    result: Result, args: argparse.Namespace, work: Path, name: str, scenes: Sequence[Scene]
) -> dict[str, Path]:
    baseline = resolve(name, "null", work / "null" / name, args.limit)
    encode = best_of(args.repeats, lambda: encode_all(baseline, scenes), lambda: None)
    result.put(name, "encode only (ms/scene)", encode / len(scenes) * 1e3)
    roots: dict[str, Path] = {}
    for backend in BACKENDS:
        output = work / backend / name
        plan = resolve(name, backend, output, args.limit)

        def reset(output: Path = output) -> None:
            shutil.rmtree(output, ignore_errors=True)
            output.mkdir(parents=True)

        elapsed = best_of(args.repeats, lambda plan=plan: write_scenes(plan, scenes), reset)
        label = f"{name}/{backend}"
        per_scene = 1e3 / len(scenes)
        result.put(label, "write incl. sync (ms/scene)", elapsed * per_scene)
        result.put(label, "write minus encode (ms/scene)", (elapsed - encode) * per_scene)
        result.put(label, "disk size (MB)", disk_bytes(output) / 1e6)
        roots[backend] = output
    return roots


def run_real(args: argparse.Namespace) -> Result:
    work = Path(args.work) / "real"
    result = Result()
    names = args.datasets.split(",")
    roots: dict[str, list[Path]] = {backend: [] for backend in BACKENDS}
    for name in names:
        start = time.perf_counter()
        with capture_scenes(name, work, args.limit) as scenes:
            elapsed = time.perf_counter() - start
            print(f"\n{name}: processed {len(scenes)} scenes in {elapsed:.1f}s", flush=True)
            roots_of = bench_real_writes(result, args, work, name, scenes)
        for backend, root in roots_of.items():
            roots[backend].append(root)
        _ = gc.collect()
    print(f"\nRead mixed real datasets: {', '.join(names)}", flush=True)
    for backend in BACKENDS:
        bench_reads(result, backend, roots[backend], args.reads, args.workers)
    return result


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    _ = parser.add_argument("--work", required=True, help="Scratch directory for exports.")
    _ = parser.add_argument(
        "--reads", type=int, default=3000, help="Scenes read per read benchmark."
    )
    _ = parser.add_argument(
        "--workers", type=int, default=4, help="DataLoader workers; 0 skips it."
    )
    _ = parser.add_argument("--json", help="Write results to this JSON file.")
    modes = parser.add_subparsers(dest="mode", required=True)
    synthetic = modes.add_parser("synthetic")
    _ = synthetic.add_argument("--datasets", type=int, default=3)
    _ = synthetic.add_argument("--scenes", type=int, default=3000, help="Scenes per dataset.")
    real = modes.add_parser("real")
    _ = real.add_argument("--datasets", default="highd,ind,argoverse2,eth")
    _ = real.add_argument("--limit", type=int, default=1000, help="Scenes per dataset.")
    _ = real.add_argument("--repeats", type=int, default=2, help="Write repeats; the best is kept.")
    args = parser.parse_args()

    result = run_synthetic(args) if args.mode == "synthetic" else run_real(args)
    if args.json:
        _ = Path(args.json).write_text(json.dumps(result.rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
