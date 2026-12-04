"""Byte layout shared by the packed writer and reader.

A packed split directory holds one set of files per writer worker:

- ``part-NNNNN.bin``: scene payloads, each scene stored contiguously
- ``part-NNNNN.index.npy``: one ``int64`` row per scene (see `INDEX_COLUMNS`)
- ``part-NNNNN.offset.npy``: one ``float64`` position offset row per scene

and a ``format.json`` identifying the layout. Inside a scene, arrays follow
`ARRAY_ORDER`, each in little-endian C order and padded to `ALIGNMENT` bytes,
so readers can view them directly from a memory map without decoding.
"""

from __future__ import annotations

from typing import Final

import numpy as np

FORMAT_ID: Final = "prejectory.scene.packed"
FORMAT_VERSION: Final = 1
FORMAT_FILE: Final = "format.json"
ALIGNMENT: Final = 64

PART_GLOB: Final = "part-*.bin"
INDEX_SUFFIX: Final = ".index.npy"
OFFSET_SUFFIX: Final = ".offset.npy"

# Sentinels for optional metadata. Agent IDs may be negative, so the ego ID
# uses the smallest int64; the remaining optional values are non-negative.
NONE_SMALL: Final = -1
NONE_EGO: Final = int(np.iinfo(np.int64).min)

INDEX_COLUMNS: Final = (
    "offset",
    "agents",
    "horizon",
    "features",
    "nodes",
    "edges",
    "float_bytes",
    "scene_number",
    "dataset_id",
    "ego_agent_id",
    "prediction_origin",
    "prediction_end",
)
OFFSET, AGENTS, HORIZON, FEATURES, NODES, EDGES, FLOAT_BYTES = range(7)
SCENE_NUMBER, DATASET_ID, EGO_AGENT_ID, PREDICTION_ORIGIN, PREDICTION_END = range(7, 12)

ARRAY_ORDER: Final = (
    "features",
    "valid_mask",
    "agent_ids",
    "agent_types",
    "screened_agent_mask",
    "map_node_positions",
    "map_node_types",
    "map_edge_indices",
    "map_edge_types",
)

FLOAT_DTYPES: Final = {4: np.dtype("<f4"), 8: np.dtype("<f8")}
BOOL: Final = np.dtype("|b1")
INT32: Final = np.dtype("<i4")
INT64: Final = np.dtype("<i8")


def padded(nbytes: int) -> int:
    """Round a byte count up to the next alignment boundary."""
    return -(-nbytes // ALIGNMENT) * ALIGNMENT


def array_shapes(
    agents: int, horizon: int, features: int, nodes: int, edges: int, float_dtype: np.dtype
) -> tuple[tuple[np.dtype, tuple[int, ...]], ...]:
    """Return ``(dtype, shape)`` for each stored array, in `ARRAY_ORDER`."""
    return (
        (float_dtype, (agents, horizon, features)),
        (BOOL, (agents, horizon)),
        (INT64, (agents,)),
        (INT32, (agents,)),
        (BOOL, (agents,)),
        (float_dtype, (nodes, 2)),
        (INT32, (nodes,)),
        (INT32, (2, edges)),
        (INT32, (edges,)),
    )


def scene_nbytes(index: np.ndarray) -> np.ndarray:
    """Return the padded payload size of each scene described by index rows."""
    rows = np.atleast_2d(index)
    agents, horizon, features = rows[:, AGENTS], rows[:, HORIZON], rows[:, FEATURES]
    nodes, edges, float_bytes = rows[:, NODES], rows[:, EDGES], rows[:, FLOAT_BYTES]

    def pad(nbytes: np.ndarray) -> np.ndarray:
        return -(-nbytes // ALIGNMENT) * ALIGNMENT

    return (
        pad(agents * horizon * features * float_bytes)
        + pad(agents * horizon)
        + pad(agents * 8)
        + pad(agents * 4)
        + pad(agents)
        + pad(nodes * 2 * float_bytes)
        + pad(nodes * 4)
        + pad(edges * 2 * 4)
        + pad(edges * 4)
    )
