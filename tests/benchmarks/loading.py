"""Measure packed loading through the Torch and PyG CPU DataLoaders."""

# ruff: file-ignore[import-outside-top-level, print]
# pyright: reportPrivateUsage=false, reportUnusedCallResult=false

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import threading
import time
from contextlib import suppress
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import psutil

if TYPE_CHECKING:
    from collections.abc import Sequence

    from prejectory.io.base import DatasetReader
    from prejectory.io.records import SceneRecord

ADAPTERS = ("torch-scene", "torch-forecast", "pyg-scene", "pyg-forecast")
MIB = 1024**2
SEED = 12345


def prepare(root: Path, scenes: int) -> None:
    from prejectory.io.backends.packed import _PackedPart
    from tests.benchmarks.conftest import _make_record

    marker = root / "corpus.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != scenes:
            msg = "Use a fresh benchmark directory for a different corpus size."
            raise ValueError(msg)
        return
    rng = np.random.default_rng(SEED)
    for source, horizon in enumerate((91, 61, 31)):
        path = root / str(source)
        for start in range(0, scenes, 512):
            # Each directory is produced with the same packed writer as normal exports.
            part = _PackedPart.create(path / "unsplit", f"part-{start:05d}")
            for local_index in range(start, min(start + 512, scenes)):
                record = _make_record(source * scenes + local_index, rng)
                part.append(
                    replace(
                        record,
                        features=record.features[:, :horizon],
                        valid_mask=record.valid_mask[:, :horizon],
                        prediction_origin=min(record.prediction_origin or 11, horizon // 2),
                        prediction_end=horizon,
                    )
                )
            part.close()
    marker.write_text(json.dumps(scenes), encoding="utf-8")


class PeakRss:
    """Sample summed parent and worker RSS for one isolated loader run."""

    def __init__(self) -> None:
        self.process: psutil.Process = psutil.Process()
        self.peak: int = 0
        self.stop: threading.Event = threading.Event()
        self.thread: threading.Thread = threading.Thread(target=self._sample, daemon=True)

    def rss(self) -> int:
        rss = 0
        for process in [self.process, *self.process.children(recursive=True)]:
            with suppress(psutil.NoSuchProcess):
                rss += process.memory_info().rss
        return rss

    def _sample(self) -> None:
        while not self.stop.is_set():
            self.peak = max(self.peak, self.rss())
            self.stop.wait(0.025)


def as_list[RecordT](records: list[RecordT]) -> list[RecordT]:
    return records


def adapter(name: str, reader: DatasetReader[SceneRecord]) -> tuple[Any, Any]:
    if name.startswith("torch"):
        from prejectory.io.adapters.torch import TorchForecastDataset, TorchSceneDataset

        if name.endswith("forecast"):
            return TorchForecastDataset(reader), as_list
        return TorchSceneDataset(reader), as_list

    from prejectory.io.adapters.pyg import (
        HeteroForecastDataset,
        HeteroSceneDataset,
        collate_forecast_hetero_with_time_padding,
        collate_hetero_with_time_padding,
    )

    if name.endswith("forecast"):
        return HeteroForecastDataset(reader), collate_forecast_hetero_with_time_padding
    return HeteroSceneDataset(reader), collate_hetero_with_time_padding


def run_case(args: argparse.Namespace) -> dict[str, object]:
    import torch
    from torch.utils.data import DataLoader, RandomSampler

    from prejectory.io import MixedDataset
    from prejectory.io.readers import PackedReader

    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(SEED)
    start = time.perf_counter()
    sources = 3 if args.mode == "mixed" else 1
    readers = [PackedReader(args.work / str(source)) for source in range(sources)]
    set_epoch = None
    if args.mode == "mixed":
        mixed = MixedDataset(readers)
        reader = mixed
        sampler = mixed.sampler(weights=[3, 2, 1], epoch_size=args.samples, seed=SEED)
        set_epoch = sampler.set_epoch
    else:
        reader = readers[0]
        sampler = RandomSampler(reader, num_samples=args.samples, generator=rng)
    dataset, collate = adapter(args.adapter, reader)
    if args.coalesced:
        from tests.benchmarks.record_transport import coalesce_records

        collate = coalesce_records
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.worker_count,
        persistent_workers=bool(args.worker_count),
        collate_fn=collate,
    )
    setup_ms = (time.perf_counter() - start) * 1000
    rss = PeakRss()
    idle_rss = rss.rss() / MIB
    rss.thread.start()
    results: list[dict[str, float]] = []
    try:
        for epoch in range(args.epochs + 1):
            if set_epoch is not None:
                set_epoch(epoch)
            start = time.perf_counter()
            previous = start
            waits: list[float] = []
            scenes = 0
            for batch in loader:
                now = time.perf_counter()
                waits.append(now - previous)
                scenes += batch_size(batch)
                previous = time.perf_counter()
            assert scenes == args.samples
            results.append({
                "first_ms": waits[0] * 1000,
                "p50_ms": statistics.median(waits[1:]) * 1000,
                "p95_ms": float(np.percentile(waits[1:], 95)) * 1000,
                "scenes_per_s": scenes / (time.perf_counter() - start),
            })
    finally:
        rss.stop.set()
        rss.thread.join()

    return {
        "adapter": args.adapter,
        "mode": args.mode,
        "workers": args.worker_count,
        "coalesced": args.coalesced,
        "setup_ms": setup_ms,
        "startup_ms": results[0]["first_ms"],
        "idle_rss_mib": idle_rss,
        "peak_rss_mib": rss.peak / MIB,
        "warm": {key: statistics.median(row[key] for row in results[1:]) for key in results[0]},
        "epochs": results,
        "torch": torch.__version__,
    }


def batch_size(batch: Any) -> int:  # ruff: ignore[any-type]
    return len(cast("list[object]", batch)) if isinstance(batch, list) else int(batch.num_graphs)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scenes", type=int, default=4096, help="Records per source")
    parser.add_argument("--samples", type=int, default=1024, help="Records per measured epoch")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3, help="Warm epochs per case")
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--adapters", nargs="+", choices=ADAPTERS, default=ADAPTERS)
    parser.add_argument(
        "--coalesced", action="store_true", help="Coalesce full Torch records in worker IPC"
    )
    parser.add_argument("--adapter", choices=ADAPTERS, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("single", "mixed"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-count", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.adapter and (args.mode is None or args.worker_count is None):
        parser.error("A single case requires --mode and --worker-count.")
    adapters = (args.adapter,) if args.adapter else args.adapters
    worker_counts = (args.worker_count,) if args.adapter else args.workers
    if args.coalesced and (
        any(not name.startswith("torch") for name in adapters) or min(worker_counts) < 1
    ):
        parser.error("Use --coalesced with Torch adapters and at least one worker.")
    if args.adapter:
        print(json.dumps(run_case(args)))
        return
    if args.epochs < 1 or args.batch_size < 1 or not args.batch_size < args.samples <= args.scenes:
        parser.error("Require at least one warm epoch and 0 < batch-size < samples <= scenes.")
    args.work.mkdir(parents=True, exist_ok=True)
    prepare(args.work, args.scenes)
    rows: list[dict[str, Any]] = []
    report: dict[str, object] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "scenes_per_source": args.scenes,
        "samples": args.samples,
        "batch_size": args.batch_size,
        "warm_epochs": args.epochs,
        "cases": rows,
    }
    child = [
        sys.executable,
        "-m",
        "tests.benchmarks.loading",
        f"--work={args.work}",
        f"--samples={args.samples}",
        f"--batch-size={args.batch_size}",
        f"--epochs={args.epochs}",
    ]
    if args.coalesced:
        child.append("--coalesced")
    for name, mode, workers in product(args.adapters, ("single", "mixed"), args.workers):
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [*child, f"--adapter={name}", f"--mode={mode}", f"--worker-count={workers}"],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        row = json.loads(result.stdout)
        rows.append(row)
        print(name, mode, workers, row["warm"], "peak MiB", round(row["peak_rss_mib"]), flush=True)
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
