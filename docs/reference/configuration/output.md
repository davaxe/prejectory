# `[output]` section

Output settings control what is persisted after preprocessing. In practice, this means choosing the trajectory schema, numeric precision, and any backend-specific output options.

| Key | Type | Description | Default |
|---|---|---|---|
| `trajectory_schema` | `str` or `table` | Output trajectory schema to persist. Use either a built-in trajectory schema name or a structured custom trajectory schema definition. | `"canonical"` |
| `precision` | `"float32"` or `"float64"` | Floating-point precision of persisted data. | `"float32"` |
| `recenter_positions` | `bool` | Offset all agent positions by the scene mean before writing. The offset is stored in the output. | `true` |

## `[output.packed]` section

Packed output stores each scene as one contiguous block. Uncompressed scenes
are read in place from a memory map; compressed scenes are each stored as
their own zstd frame, so a random read still touches one scene.

| Key | Type | Description | Default |
|---|---|---|---|
| `compression_level` | `int` | Zstandard level from 1 to 22 for each scene. Leave unset to store scenes uncompressed. | unset |

!!! note "Compression on Python before 3.14"
    Python 3.14 and later include zstd. On older versions, install the
    `prejectory[zstd]` extra to write or read compressed packed output.

## Minimal example

```toml
[datasets.a43.output]
trajectory_schema = "positions_velocity_yaw"
precision = "float64"
recenter_positions = true

[datasets.a43.output.packed]
compression_level = 3
```

The canonical concept is the trajectory schema, and the TOML key is
`output.trajectory_schema`.

To use a custom trajectory schema instead of a built-in one, define it with a
table. Custom trajectory schemas must include the base fields
`frame`, `id`, `agent_category`, `x`, and `y`:

```toml
[datasets.a43.output]
trajectory_schema = { name = "custom", fields = ["frame", "id", "agent_category", "x", "y", "vx", "vy"] }
precision = "float64"
recenter_positions = true
```
