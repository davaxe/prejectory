# Configuration reference

This reference describes the TOML configuration surface used by `prejectory`. The file is validated before processing starts, with structured schema checks handling field types, nested table shapes, and section-specific requirements so you can catch configuration issues early.

Dataset-specific defaults, capabilities, and dataset-owned configuration behavior are documented in the [dataset reference](../datasets/).

## Expected file shape

Authoring config has three top-level entry points:

- `defaults` for project-wide settings applied to every dataset
- `profiles.<name>` for reusable config fragments
- `datasets.<dataset-name>` for settings that apply only to one dataset key

Minimal shape:

<!-- no-validate -->
```toml
[defaults]

[profiles.<profile-name>]

[datasets.<dataset-name>]
```

Most useful config lives in nested blocks under one of those roots:

```toml
[defaults.runtime]
jobs = 4

[defaults.output]
trajectory_schema = "canonical"
precision = "float32"

[profiles.fast.runtime]
jobs = 8

[datasets.a43]
uses = ["fast"]

[datasets.a43.scenes]
horizon_frames = 80
sample_time = 0.1

[datasets.a43.task]
prediction_origin = 20
prediction_end = 80

[datasets.a43.output]
trajectory_schema = "positions_velocity_yaw"
precision = "float64"
```

In other words:

- `[defaults.runtime]` applies to every dataset resolved with this file.
- `[profiles.fast.runtime]` defines reusable execution settings.
- `[datasets.a43]` can opt into one or more profiles with `uses = [...]`.
- `[datasets.a43.scenes]` affects only the `a43` dataset.

## Available section roots

Inside `defaults`, `profiles.<profile-name>`, or `datasets.<dataset-name>`, the current section
roots are:

| Block | Purpose |
| --- | --- |
| [`runtime`](runtime/) | Worker count and executor chunking. |
| [`scenes`](scenes/) | Scene window length, sampling time, and related settings. |
| [`task`](scenes/#prediction-tasks) | Named task, complete custom bounds, or `"none"`. |
| [`screening`](screening/) | Scene + agent screening and cleanup. |
| [`read`](read/) | Raw input selection, including dataset-native partition reads. |
| [`assign`](assign/) | Output split assignment, ratios, and temporal assignment parameters. |
| [`map`](map/) | Map extraction and interpolation settings. |
| [`output`](output/) | Persisted trajectory schema, precision, offsets, storage backend tuning. |
| [`loader_options`](dataset/) | Dataset-specific loader options that don't fit into the other categories. |

!!! note "Section roots"
    In general, roots can be left unspecified (not present in the file), but if
    added they must be filled with valid keys and values for all of their
    required fields.

## How overrides are applied

The reference pages describe the file format only, but the values are resolved in layers:

1. Dataset descriptor defaults
2. `[defaults]`, including inherited profiles in declared order
3. `[datasets.<dataset-name>]`, including inherited profiles in declared order
4. runtime overrides (very limited set of fields that can be overridden at runtime)

That matters because many fields do not start from a single hard-coded default. Instead, they begin from the dataset's built-in runtime config and are then overridden or merged by the configuration file.

For optional inherited blocks such as `screening`, `scenes.window`, `scenes.resample`, and
`scenes.lane_change`, you can explicitly disable the inherited block with `"clear"` on the parent
table instead of inheriting it:

```toml
[datasets.highd]
screening = "clear"

[datasets.highd.scenes]
resample = "clear"
lane_change = "clear"
```

When you need to know what a specific dataset starts with, or whether it exposes dataset-specific behavior beyond the generic config tables here, check the [dataset reference](../datasets/).

## How to read the section tables

Each section page uses the same columns:

| Column | Meaning |
| --- | --- |
| `Key` | TOML key accepted in that table. |
| `Type` | Accepted TOML shape or value family. |
| `Description` | What the key controls. |
| `Default` | What happens when you omit the key. |

The `Default` column uses a few different notations:

| Default notation | Meaning |
| --- | --- |
| A literal value such as `"float32"`, `0`, or `true` | The code supplies that concrete default directly. |
| `dataset default` | The value comes from the dataset descriptor's built-in loader config. Different datasets may start with different values. |
| `inherited` | The value comes from the already-resolved parent runtime config. This is common for nested blocks that merge into existing defaults. |
| `required` | You must provide the key when that table or mode is used. |
| `required for ...` | The key is only mandatory in specific modes or shapes. |
| `none` | No value is configured unless you add one. |

Some pages also describe validation rules in notes below the table. Those notes are important because a key may be valid only together with a specific strategy or sibling field.

## Common nesting notation

The page titles use TOML path notation:

- `[scenes]` means the table directly under a config entry such as `[defaults.scenes]`, `[datasets.<dataset-name>.scenes]`, or `[profiles.<profile-name>.scenes]`
- `[scenes.resample]` means a nested table inside `scenes` section, i.e., `[datasets.<dataset-name>.scenes.resample]`

## Example

```toml
[defaults.runtime]
jobs = "auto"

[defaults.output]
trajectory_schema = "canonical"
precision = "float32"
recenter_positions = true

[defaults.output.packed]
compression_level = 3

[datasets.a43.scenes]
horizon_frames = 80
sample_time = 0.1

[datasets.a43.task]
prediction_origin = 20
prediction_end = 80

[datasets.a43.map.extraction]
mode = "circle"
radius = 60.0

[datasets.a43.assign]
strategy = "shuffled-time"
ratio = { train = 0.7, val = 0.2, test = 0.1 }
segments = 8

[datasets.waymo.output.packed]
compression_level = 7
```
