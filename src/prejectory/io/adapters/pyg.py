"""PyTorch Geometric adapters built on top of generic Torch scene datasets.

Ego metadata is batch-safe: `ego_agent_id` uses -1 when absent and
`has_ego_agent_id` indicates whether the source provided an ID.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy as shallow_copy
from typing import TYPE_CHECKING, override

from prejectory.core.optional import raise_missing_optional_dependency
from prejectory.io.adapters.torch import IterableTorchForecastDataset, IterableTorchSceneDataset
from prejectory.io.base import DatasetReader, IterableDatasetReader
from prejectory.io.records import SceneRecord

try:
    from torch.nn.functional import pad
    from torch.utils.data import Dataset, IterableDataset
    from torch_geometric.data import Batch, HeteroData
    from torch_geometric.data import Dataset as PyGDataset

    from prejectory.io.adapters.torch import (
        TorchForecastDataset,
        TorchForecastRecord,
        TorchSceneDataset,
        TorchSceneRecord,
    )
except ModuleNotFoundError as error:
    raise_missing_optional_dependency(error, feature="The PyG scene dataset adapter", extra="pyg")

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import torch
    from torch_geometric.data.dataset import BaseData

    from prejectory.io.records import PredictionBounds

type HeteroDataTransform = Callable[[HeteroData], HeteroData]


class HeteroSceneDataset[ReaderT: DatasetReader[SceneRecord]](PyGDataset, Dataset[HeteroData]):
    """PyG dataset view over full-horizon Prejectory scene records.

    Each record is a `HeteroData` object with `agent` and `map` node stores and
    a `("map", "connects", "map")` edge store. Agent trajectories are exposed
    as `agent.features` with a matching `agent.valid_mask`.
    """

    def __init__(
        self,
        reader: ReaderT,
        *,
        copy: bool = True,
        transform: HeteroDataTransform | None = None,
    ) -> None:
        super().__init__(transform=transform)
        self.dataset: TorchSceneDataset[ReaderT] = TorchSceneDataset(reader, copy=copy)

    @override
    def get(self, idx: int) -> HeteroData:
        """Return one record converted to `HeteroData`."""
        return _convert_full_to_hetero(self.dataset[idx])

    @override
    def len(self) -> int:
        """Return the number of records visible through the wrapped dataset."""
        return len(self.dataset)


class IterableHeteroSceneDataset[IterableReaderT: IterableDatasetReader[SceneRecord]](
    IterableDataset[HeteroData]
):
    """Iterable PyG dataset view over full-horizon Prejectory scene records."""

    def __init__(
        self,
        reader: IterableReaderT,
        *,
        copy: bool = True,
        transform: HeteroDataTransform | None = None,
    ) -> None:
        super().__init__()
        self._transform: HeteroDataTransform | None = transform
        self.dataset: IterableTorchSceneDataset[IterableReaderT] = IterableTorchSceneDataset(
            reader,
            copy=copy,
        )

    @override
    def __iter__(self) -> Iterator[HeteroData]:
        """Iterate over the wrapped dataset, yielding records converted to `HeteroData`."""
        for record in self.dataset:
            hetero = _convert_full_to_hetero(record)
            if self._transform is not None:
                hetero = self._transform(hetero)
            yield hetero

    def __len__(self) -> int:
        """Return the number of records visible through the wrapped dataset."""
        return len(self.dataset)


class HeteroForecastDataset[ReaderT: DatasetReader[SceneRecord]](PyGDataset, Dataset[HeteroData]):
    """PyG dataset view with explicit history and future agent tensors."""

    def __init__(
        self,
        reader: ReaderT,
        *,
        bounds: PredictionBounds | None = None,
        copy: bool = True,
        transform: HeteroDataTransform | None = None,
    ) -> None:
        super().__init__(transform=transform)
        self.dataset: TorchForecastDataset[ReaderT] = TorchForecastDataset(
            reader,
            bounds=bounds,
            copy=copy,
        )

    @override
    def get(self, idx: int) -> HeteroData:
        return _convert_forecast_to_hetero(self.dataset[idx])

    @override
    def len(self) -> int:
        return len(self.dataset)


class IterableHeteroForecastDataset[IterableReaderT: IterableDatasetReader[SceneRecord]](
    IterableDataset[HeteroData]
):
    """Iterable PyG forecast view over full-horizon scene records."""

    def __init__(
        self,
        reader: IterableReaderT,
        *,
        bounds: PredictionBounds | None = None,
        copy: bool = True,
        transform: HeteroDataTransform | None = None,
    ) -> None:
        super().__init__()
        self._transform: HeteroDataTransform | None = transform
        self.dataset: IterableTorchForecastDataset[IterableReaderT] = IterableTorchForecastDataset(
            reader,
            bounds=bounds,
            copy=copy,
        )

    @override
    def __iter__(self) -> Iterator[HeteroData]:
        for record in self.dataset:
            hetero = _convert_forecast_to_hetero(record)
            if self._transform is not None:
                hetero = self._transform(hetero)
            yield hetero

    def __len__(self) -> int:
        """Report the number of records exposed by the wrapped reader."""
        return len(self.dataset)


def collate_hetero_with_time_padding(records: Sequence[HeteroData]) -> Batch:
    """Batch hetero scenes by padding agent time axes within the current batch."""
    if not records:
        msg = "`records` must contain at least one HeteroData object."
        raise ValueError(msg)

    max_horizon_frames = max(int(record["agent"].features.size(1)) for record in records)
    fields = (("features", max_horizon_frames, False), ("valid_mask", max_horizon_frames, False))
    padded_records: list[BaseData] = [_pad_agent_time_axes(record, fields) for record in records]
    return Batch.from_data_list(padded_records)


def collate_forecast_hetero_with_time_padding(records: Sequence[HeteroData]) -> Batch:
    """Batch forecast scenes with aligned, independently padded time axes."""
    if not records:
        msg = "`records` must contain at least one HeteroData object."
        raise ValueError(msg)
    max_history = max(int(record["agent"].history_features.size(1)) for record in records)
    max_future = max(int(record["agent"].future_features.size(1)) for record in records)
    fields = (
        ("history_features", max_history, True),
        ("history_mask", max_history, True),
        ("future_features", max_future, False),
        ("future_mask", max_future, False),
    )
    padded_records: list[BaseData] = [_pad_agent_time_axes(record, fields) for record in records]
    return Batch.from_data_list(padded_records)


def _convert_full_to_hetero(record: TorchSceneRecord) -> HeteroData:
    return _hetero_with_common_data(
        record, record.features.size(0), features=record.features, valid_mask=record.valid_mask
    )


def _convert_forecast_to_hetero(record: TorchForecastRecord) -> HeteroData:
    return _hetero_with_common_data(
        record,
        record.history_features.size(0),
        history_features=record.history_features,
        history_mask=record.history_mask,
        future_features=record.future_features,
        future_mask=record.future_mask,
    )


def _hetero_with_common_data(
    record: TorchSceneRecord | TorchForecastRecord,
    num_agents: int,
    **trajectories: torch.Tensor,
) -> HeteroData:
    return HeteroData.from_dict({
        "_global_store": {
            "scene_number": int(record.scene_number),
            "dataset_id": -1 if record.dataset_id is None else int(record.dataset_id),
            "position_offset": record.position_offset,
            "prediction_origin": record.prediction_origin,
            "prediction_end": record.prediction_end,
            # Keep ego metadata keys consistent across sources for PyG batching.
            "ego_agent_id": -1 if record.ego_agent_id is None else record.ego_agent_id,
            "has_ego_agent_id": record.ego_agent_id is not None,
        },
        "agent": {
            "agent_id": record.agent_ids,
            "agent_type": record.agent_types,
            "screened_agent_mask": record.screened_agent_mask,
            "num_nodes": num_agents,
            **trajectories,
        },
        "map": {
            "x": record.map_node_positions,
            "node_type": record.map_node_types,
            "num_nodes": record.map_node_positions.size(0),
        },
        ("map", "connects", "map"): {  # pyright: ignore[reportArgumentType]
            "edge_index": record.map_edge_indices.long(),
            "edge_type": record.map_edge_types,
        },
    })


def _pad_agent_time_axes(record: HeteroData, fields: Sequence[tuple[str, int, bool]]) -> HeteroData:
    agent = record["agent"]
    updates: dict[str, torch.Tensor] = {}
    for key, target, left in fields:
        tensor: torch.Tensor = agent[key]
        missing = target - tensor.size(1)
        if missing > 0:
            # torch.pad describes axes from the last dimension toward the first.
            trailing = (0, 0) * (tensor.ndim - 2)
            updates[key] = pad(tensor, trailing + ((missing, 0) if left else (0, missing)))
    if not updates:
        return record
    padded = shallow_copy(record)
    padded["agent"].update(updates)
    return padded
