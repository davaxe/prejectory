# ruff: file-ignore[non-empty-init-module]
"""Optional framework adapters built on top of persisted dataset readers.

## Import guide

``python
from prejectory.io.adapters import HeteroSceneDataset, TorchSceneDataset
``

This package groups higher-level dataset adapters for downstream ML code. The
exports are loaded lazily so optional dependencies such as Torch or
Torch-Geometric are only imported when their adapters are actually requested.

Use [`prejectory.io.readers`][] when you want framework-neutral records. Use this
package when you want those records exposed through Torch or PyG dataset
surfaces.

## Related modules

- [`prejectory.io.readers`][] for framework-neutral persisted dataset readers
- [`prejectory.io`][] for storage contracts and export configuration
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prejectory.io.adapters.pyg import (
        HeteroForecastDataset,
        HeteroSceneDataset,
        collate_forecast_hetero_with_time_padding,
        collate_hetero_with_time_padding,
    )
    from prejectory.io.adapters.torch import (
        TorchForecastDataset,
        TorchForecastRecord,
        TorchSceneDataset,
        TorchSceneRecord,
        to_torch_scene_record,
    )

_TORCH = "prejectory.io.adapters.torch"
_PYG = "prejectory.io.adapters.pyg"
_EXPORTS: dict[str, str] = {
    "HeteroForecastDataset": _PYG,
    "HeteroSceneDataset": _PYG,
    "TorchForecastDataset": _TORCH,
    "TorchForecastRecord": _TORCH,
    "TorchSceneDataset": _TORCH,
    "TorchSceneRecord": _TORCH,
    "collate_forecast_hetero_with_time_padding": _PYG,
    "collate_hetero_with_time_padding": _PYG,
    "to_torch_scene_record": _TORCH,
}
__all__ = [
    "HeteroForecastDataset",
    "HeteroSceneDataset",
    "TorchForecastDataset",
    "TorchForecastRecord",
    "TorchSceneDataset",
    "TorchSceneRecord",
    "collate_forecast_hetero_with_time_padding",
    "collate_hetero_with_time_padding",
    "to_torch_scene_record",
]


def __getattr__(name: str) -> object:
    """Import Torch/PyG adapters only when they are first requested."""
    if name not in _EXPORTS:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose lazy adapter exports during interactive discovery."""
    return sorted(set(globals()) | set(_EXPORTS))
