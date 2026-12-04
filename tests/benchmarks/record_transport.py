"""Experimental worker transport for complete Torch scene records."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import fields
from typing import TYPE_CHECKING, NamedTuple, cast, override

import torch

from prejectory.io.adapters.torch import TorchForecastRecord, TorchSceneRecord

if TYPE_CHECKING:
    from collections.abc import Callable

type Record = TorchSceneRecord | TorchForecastRecord
type RecordFields = dict[str, int | TensorSlice | None]
type RecordHeader = tuple[type[Record], RecordFields]


class TensorSlice(NamedTuple):
    dtype: torch.dtype
    start: int
    count: int
    shape: torch.Size


def _restore_records(
    headers: list[RecordHeader], buffers: dict[torch.dtype, torch.Tensor]
) -> list[Record]:
    records: list[Record] = []
    for record_type, metadata in headers:
        values = {
            name: buffers[value.dtype].narrow(0, value.start, value.count).view(value.shape)
            if isinstance(value, TensorSlice)
            else value
            for name, value in metadata.items()
        }
        # The headers were produced from the fields of the same record type.
        constructor = cast("_RecordConstructor", record_type)
        records.append(constructor(**values))
    return records


type _RecordConstructor = Callable[..., Record]


class CoalescedRecords[RecordT: Record](list[RecordT]):  # ruff: ignore[subclass-builtin]
    """Rebuild ordinary records on receipt using one CPU buffer per dtype."""

    @override
    def __reduce__(
        self,
    ) -> tuple[
        Callable[..., list[Record]], tuple[list[RecordHeader], dict[torch.dtype, torch.Tensor]]
    ]:
        headers: list[RecordHeader] = []
        pieces: dict[torch.dtype, list[torch.Tensor]] = defaultdict(list)
        offsets: dict[torch.dtype, int] = defaultdict(int)
        for record in self:
            metadata: RecordFields = {}
            for field in fields(record):
                value = getattr(record, field.name)
                if isinstance(value, torch.Tensor):
                    dtype = value.dtype
                    count = value.numel()
                    metadata[field.name] = TensorSlice(dtype, offsets[dtype], count, value.shape)
                    offsets[dtype] += count
                    pieces[dtype].append(value.reshape(-1))
                else:
                    metadata[field.name] = value
            headers.append((type(record), metadata))
        return _restore_records, (
            headers,
            {dtype: torch.cat(parts) for dtype, parts in pieces.items()},
        )


def coalesce_records[RecordT: Record](records: list[RecordT]) -> list[RecordT]:
    """Collate full records for the experimental CPU process transport."""
    return CoalescedRecords(records)
