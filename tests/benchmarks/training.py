"""Benchmark end-to-end single-GPU training on mixed packed forecast scenes."""

# ruff: file-ignore[print]

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, override

import torch
from torch import nn
from torch.nn.functional import pad, smooth_l1_loss
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from prejectory.io import MixedDataset
from prejectory.io.adapters.pyg import (
    HeteroForecastDataset,
    collate_forecast_hetero_with_time_padding,
)
from prejectory.io.adapters.torch import TorchForecastDataset
from prejectory.io.readers import PackedReader
from tests.benchmarks.loading import MIB, SEED, as_list, prepare
from tests.benchmarks.record_transport import coalesce_records

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from prejectory.io.adapters.torch import TorchForecastRecord

HISTORY = 32
FUTURE = 30


class ForecastBatch(NamedTuple):
    history: torch.Tensor
    history_mask: torch.Tensor
    future_xy: torch.Tensor
    future_mask: torch.Tensor
    agent_scene: torch.Tensor
    map_xy: torch.Tensor
    map_scene: torch.Tensor

    def to(self, device: torch.device) -> ForecastBatch:
        """Move the model inputs and targets together."""
        return ForecastBatch._make(tensor.to(device, non_blocking=True) for tensor in self)


def collate_forecasts(records: list[TorchForecastRecord]) -> ForecastBatch:
    """Concatenate ragged scenes and align the model's fixed forecast window."""
    counts = [len(record.agent_ids) for record in records]
    agents = sum(counts)
    history = torch.zeros((agents, HISTORY, records[0].history_features.size(2)))
    history_mask = torch.zeros((agents, HISTORY), dtype=torch.bool)
    future_xy = torch.zeros((agents, FUTURE, 2))
    future_mask = torch.zeros((agents, FUTURE), dtype=torch.bool)
    offset = 0
    for record, count in zip(records, counts, strict=True):
        rows = slice(offset, offset + count)
        observation = min(HISTORY, record.history_features.size(1))
        prediction = min(FUTURE, record.future_features.size(1))
        window = slice(HISTORY - observation, HISTORY)
        history[rows, window] = record.history_features[:, -observation:] if observation else 0
        history_mask[rows, window] = record.history_mask[:, -observation:] if observation else False
        future_xy[rows, :prediction] = record.future_features[:, :prediction, :2]
        future_mask[rows, :prediction] = (
            record.future_mask[:, :prediction] & record.screened_agent_mask[:, None]
        )
        offset += count
    scenes = torch.arange(len(records))
    return ForecastBatch(
        history,
        history_mask,
        future_xy,
        future_mask,
        scenes.repeat_interleave(torch.tensor(counts), output_size=agents),
        torch.cat([record.map_node_positions for record in records]),
        scenes.repeat_interleave(
            torch.tensor([len(record.map_node_positions) for record in records])
        ),
    )


def from_pyg(batch: Batch) -> ForecastBatch:
    """Select the same inputs and alignment from the production PyG batch."""
    agents = batch["agent"]
    history: torch.Tensor = agents.history_features[:, -HISTORY:]
    valid: torch.Tensor = agents.history_mask[:, -HISTORY:]
    future: torch.Tensor = agents.future_features[:, :FUTURE, :2]
    target: torch.Tensor = agents.future_mask[:, :FUTURE] & agents.screened_agent_mask[:, None]
    return ForecastBatch(
        pad(history, (0, 0, HISTORY - history.size(1), 0)),
        pad(valid, (HISTORY - valid.size(1), 0)),
        pad(future, (0, 0, 0, FUTURE - future.size(1))),
        pad(target, (0, FUTURE - target.size(1))),
        agents.batch,
        batch["map"].x,
        batch["map"].batch,
    )


class Forecaster(nn.Module):
    """Temporal trajectory encoder with pooled agent and map context per scene."""

    def __init__(self, width: int, scene_count: int) -> None:
        super().__init__()
        self.scene_count: int = scene_count
        self.temporal: nn.Sequential = nn.Sequential(
            nn.Conv1d(7, width, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1),
            nn.GELU(),
        )
        self.map_encoder: nn.Sequential = nn.Sequential(
            nn.Linear(2, width // 2), nn.GELU(), nn.Linear(width // 2, width)
        )
        self.head: nn.Sequential = nn.Sequential(
            nn.Linear(width * 3, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
            nn.GELU(),
            nn.Linear(width, FUTURE * 2),
        )

    def scene_mean(self, values: torch.Tensor, scenes: torch.Tensor) -> torch.Tensor:
        """Pool ragged tokens by scene, including scenes without maps."""
        values = values.float()
        totals = values.new_zeros(self.scene_count, values.size(1)).index_add_(0, scenes, values)
        weights = values.new_zeros(self.scene_count).index_add_(
            0, scenes, torch.ones_like(values[:, 0])
        )
        return totals / weights.clamp_min(1)[:, None]

    @override
    def forward(self, batch: ForecastBatch) -> torch.Tensor:
        mask = batch.history_mask[:, None]
        temporal = self.temporal((batch.history.transpose(1, 2) / 10) * mask)
        agents = (temporal * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
        context = self.scene_mean(agents, batch.agent_scene)
        maps = self.scene_mean(self.map_encoder(batch.map_xy / 50), batch.map_scene)
        prediction = self.head(
            torch.cat((agents, context[batch.agent_scene], maps[batch.agent_scene]), dim=1)
        )
        return prediction.reshape(-1, FUTURE, 2)


def forecast_loss(prediction: torch.Tensor, batch: ForecastBatch) -> torch.Tensor:
    """Supervise normalized displacement from each agent's last valid observation."""
    frames = torch.arange(HISTORY, device=prediction.device)
    last = (batch.history_mask * frames).argmax(dim=1)
    anchor = batch.history.gather(1, last[:, None, None].expand(-1, 1, 2))
    valid = batch.future_mask & batch.history_mask.any(dim=1, keepdim=True)
    target = (batch.future_xy - anchor) / 10
    error = smooth_l1_loss(prediction.float(), target, reduction="none")
    return (error * valid[:, :, None]).sum() / (2 * valid.sum()).clamp_min(1)


def model_batch(batch: ForecastBatch | list[TorchForecastRecord] | Batch) -> ForecastBatch:
    if isinstance(batch, list):
        return collate_forecasts(batch)
    if isinstance(batch, Batch):
        return from_pyg(batch)
    return batch


def epoch(
    batches: Iterable[ForecastBatch | list[TorchForecastRecord] | Batch],
    model: Forecaster,
    optimizer: torch.optim.AdamW,
    device: torch.device,
    *,
    amp: bool,
) -> dict[str, float]:
    is_cuda = device.type == "cuda"
    events: list[tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = []
    waits: list[float] = []
    prepare_seconds = 0.0
    transfer_seconds = 0.0
    if is_cuda:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    previous = start
    for raw in batches:
        ready = time.perf_counter()
        waits.append(ready - previous)
        batch = model_batch(raw)
        prepared = time.perf_counter()
        prepare_seconds += prepared - ready
        if is_cuda:
            copy_start, compute_start, compute_end = (
                torch.cuda.Event(enable_timing=True) for _ in range(3)
            )
            copy_start.record()
        batch = batch.to(device)
        transfer_seconds += time.perf_counter() - prepared
        if is_cuda:
            compute_start.record()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss = forecast_loss(model(batch), batch)
        loss.backward()
        optimizer.step()
        if is_cuda:
            compute_end.record()
            events.append((copy_start, compute_start, compute_end))
        previous = time.perf_counter()
    if is_cuda:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    steps = len(waits)
    if not torch.isfinite(loss).item():
        msg = "Training produced a non-finite loss."
        raise ValueError(msg)
    return {
        "steps_per_s": steps / seconds,
        "step_ms": 1000 * seconds / steps,
        "wait_ms": 1000 * sum(waits) / steps,
        "prepare_ms": 1000 * prepare_seconds / steps,
        "transfer_host_ms": 1000 * transfer_seconds / steps,
        "transfer_stream_ms": sum(a.elapsed_time(b) for a, b, _ in events) / steps,
        "compute_stream_ms": sum(b.elapsed_time(c) for _, b, c in events) / steps,
        "loss": float(loss.detach()),
    }


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--pipeline", choices=("torch-list", "torch-batch", "pyg", "resident"), required=True
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--coalesced", action="store_true", help="Coalesce full Torch records in worker IPC"
    )
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--scenes", type=int, default=4096, help="Available scenes per source")
    parser.add_argument("--samples", type=int, default=2048, help="Scenes per measured epoch")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument(
        "--epochs", type=int, default=3, help="Measured epochs after one warm-up epoch"
    )
    args = parser.parse_args(argv)
    if min(args.scenes, args.epochs, args.batch_size, args.samples) < 1:
        parser.error("Scene count, samples, batch size, and epochs must be positive.")
    if args.samples % args.batch_size or args.workers < 0 or args.width < 2:
        parser.error("Use whole batches, nonnegative workers, and a width of at least two.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA is unavailable. Use a CUDA-enabled PyTorch environment or pass --device cpu."
        )
    if args.pin_memory and (args.device != "cuda" or args.pipeline != "torch-batch"):
        parser.error("Use --pin-memory with the CUDA torch-batch pipeline.")
    if args.pipeline == "resident" and (args.device != "cuda" or args.workers):
        parser.error("GPU-resident replay uses CUDA and zero loader workers.")
    if args.coalesced and (args.pipeline != "torch-list" or not args.workers):
        parser.error("Use --coalesced with torch-list and at least one worker.")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    args.work.mkdir(parents=True, exist_ok=True)
    prepare(args.work, args.scenes)
    mix = MixedDataset([PackedReader(args.work / str(source)) for source in range(3)])
    order = list(mix.sampler(weights=[3, 2, 1], epoch_size=args.samples, seed=SEED))
    if args.pipeline == "pyg":
        dataset = HeteroForecastDataset(mix)
        collate = collate_forecast_hetero_with_time_padding
    elif args.pipeline == "torch-list":
        dataset = TorchForecastDataset(mix)
        collate = coalesce_records if args.coalesced else as_list
    else:
        dataset = TorchForecastDataset(mix)
        collate = collate_forecasts
    batches = DataLoader(
        dataset,
        collate_fn=collate,
        sampler=order,
        batch_size=args.batch_size,
        num_workers=args.workers,
        persistent_workers=bool(args.workers),
        pin_memory=args.pin_memory,
    )
    if args.pipeline == "resident":
        batches = [batch.to(device) for batch in batches]

    model = Forecaster(args.width, args.batch_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=device.type == "cuda")
    amp = device.type == "cuda"
    _ = epoch(batches, model, optimizer, device, amp=amp)
    if amp:
        torch.cuda.reset_peak_memory_stats(device)
    measurements = [epoch(batches, model, optimizer, device, amp=amp) for _ in range(args.epochs)]
    report = {
        "pipeline": args.pipeline,
        "workers": args.workers,
        "pin_memory": args.pin_memory,
        "coalesced": args.coalesced,
        "device": torch.cuda.get_device_name(device) if amp else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "precision": "bfloat16 autocast" if amp else "float32",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "batch_size": args.batch_size,
        "samples": args.samples,
        "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / MIB if amp else None,
        "median": {
            key: statistics.median(row[key] for row in measurements) for key in measurements[0]
        },
        "epochs": measurements,
    }
    output = json.dumps(report, indent=2)
    print(output, flush=True)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
