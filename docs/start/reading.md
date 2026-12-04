# Reading data

`prejectory` readers expose one common in-memory record model across storage backends. This means
you can switch between `packed` and `pickle` without changing your downstream scene-processing code.

## Reader model

Framework-neutral readers return [`SceneRecord`](../reference/api/io/index.md#prejectory.io.SceneRecord)
objects with:

- scene id and position offset
- full-horizon agent features and masks
- optional map graph arrays

Use [`SceneRecord.forecast`](../reference/api/io/index.md#prejectory.io.SceneRecord.forecast)
when a model needs explicit observation and prediction tensors.

Use the same post-processing logic regardless of backend.

## Open a dataset

`open_dataset()` reads the manifest, selects the backend, checks partitions and record counts,
and returns records together with their metadata. It accepts string and `Path` inputs.

<!-- no-validate -->
```python
from prejectory import open_dataset

dataset = open_dataset("output")  # All available partitions, in manifest order.
print(dataset.manifest.feature_columns)
print(dataset.manifest.split_counts)
record = dataset[0]
print(record.features.shape, record.valid_mask.shape)
forecast = record.forecast()  # Uses the record's prediction task.
```

Omit `split` to read all partitions, or use `split="train"`, `"val"`, `"test"`, or `"unsplit"`.
Missing paths and unknown partitions raise errors; an existing empty partition has length zero.
Both iteration and integer indexing (including negative indices) are supported. The
backend-specific readers below skip manifest validation; their default `split=None` means
`unsplit/`.

Forecast views share their arrays with the original record. To override bounds, use
`record.forecast(PredictionBounds(origin, end))`, with half-open bounds in stored frames.
Task-free records require explicit bounds. NumPy and Torch records both use `valid_mask`;
forecast records use `history_mask` and `future_mask`.

Only open trusted pickle exports: unpickling can execute code.

## Read from packed output

<!-- no-validate -->
```python
from pathlib import Path
from prejectory.io.readers import PackedReader

reader = PackedReader(Path("output"), split="train")
scene = reader[0]
print(scene.features.shape, scene.map_edge_indices.shape)
```

The reader combines all worker part files in the selected split and supports
integer and negative indexing. Part files are memory-mapped, so opening a
reader only loads a small index, and each read touches one scene.

Arrays are read-only: uncompressed scenes are views straight into the mapped
file, and compressed scenes are views into a buffer decompressed for that one
read. Copy an array before modifying it; the Torch and PyG adapters copy by
default. Reading compressed exports on Python before 3.14 needs the
`prejectory[zstd]` extra.

## Read the manifest first

<!-- no-validate -->
```python
from pathlib import Path
from prejectory.io import read_manifest

manifest = read_manifest(Path("output"))
print(manifest.feature_columns)
print(manifest.trajectory_schema_fields)
print(manifest.horizon_frames, manifest.prediction_task)
```

Reading the manifest up front with
[`read_manifest()`](../reference/api/io/index.md#prejectory.io.read_manifest) is the easiest way to verify
schema, horizon, and precision.

!!! tip "Readable manifest"
    The manifest is stored in a human-readable JSON format, so you can also
    open and inspect it manually if needed.

## Read from Pickle output

!!! danger "Only read trusted pickle files"
    Python pickle deserialization can execute arbitrary code. Do not use
    `PickleReader` with files from untrusted or unverifiable sources.

<!-- no-validate -->
```python
from pathlib import Path
from prejectory.io.readers import PickleReader

reader = PickleReader(Path("output"), split="train")

print(len(reader))
scene = reader[0]
print(scene.features.shape, scene.valid_mask.shape)

if scene.prediction_bounds is not None:
    split = scene.forecast()
    print(split.history_features.shape, split.future_features.shape)
```

For unsplit exports, use `split=None` (the default), which reads from `unsplit/`.

`SceneRecord.agent_ids` maps each agent tensor row back to its source identifier.
Built-in datasets also provide `dataset_id`; custom registered datasets may use
`dataset_id = None`, in which case the manifest's `dataset` field is authoritative.

## Combine datasets

[`MixedDataset`](../reference/api/io/index.md#prejectory.io.MixedDataset) puts several
exports behind one index. Call `mix.sampler()` to create a sampler that chooses
which records each epoch visits. Pass weights or counts in dataset source order.

- `weights` divides the whole epoch in proportion to the weights. For example,
  `weights=[3, 1]` gives a 75/25 split, up to rounding, regardless of the datasets' sizes.
  A zero weight skips that source. Set `epoch_size` to control the total number of
  samples, or omit it to use the combined size of the positively weighted sources.
- `counts` sets the exact number of samples for each source. Use it on its own.
  The sum of the counts determines the epoch size.
- With both options omitted, the sampler visits each record once per epoch.

When a source's count exceeds its size, the sampler takes enough full passes to
cover most of the count, then draws a distinct random subset for the remainder.
For example, 250 samples from a source of 100 records takes two full passes and
50 distinct extra records.

<!-- no-validate -->
```python
from torch.utils.data import DataLoader

from prejectory.io import MixedDataset, MixSource
from prejectory.io.adapters import TorchForecastDataset

mix = MixedDataset([
    MixSource("processed/argoverse2", split="train"),
    MixSource("processed/eth", split="train"),
])
sampler = mix.sampler(weights=[3, 1], epoch_size=20_000, seed=0)
loader = DataLoader(
    TorchForecastDataset(mix), sampler=sampler, batch_size=32, num_workers=4,
    collate_fn=list,
)

for epoch in range(10):
    sampler.set_epoch(epoch)
    for batch in loader:
        ...
```

The sampler shuffles all sources together using `seed` and the epoch number.
A source can also be a reader, such as a `PackedReader` for one split.

Prediction bounds travel with each record, so datasets with different task
definitions keep their own bounds when mixed.

## Torch and PyG adapters

On top of the readers, `prejectory` provides optional adapters:

- [`TorchSceneDataset`](../reference/api/io/adapters.md#prejectory.io.adapters.TorchSceneDataset) for full-horizon
  Torch tensor records
- [`HeteroSceneDataset`](../reference/api/io/adapters.md#prejectory.io.adapters.HeteroSceneDataset) for full-horizon
  PyTorch Geometric `HeteroData`
- `TorchForecastDataset` and `HeteroForecastDataset` for task-aware history/future views

Use these when your training stack expects framework-native dataset objects.

Forecast adapters use the bounds stored in each record, including when
`MixedDataset` combines datasets with different task definitions. Explicit
bounds replace record metadata when training all datasets with one common task:

<!-- no-validate -->
```python
from prejectory.io import PredictionBounds
from prejectory.io.adapters import HeteroForecastDataset

dataset = HeteroForecastDataset(reader)
common_task = HeteroForecastDataset(reader, bounds=PredictionBounds(20, 50))
```

## Choosing a reader setup

- Use `open_dataset()` for ordinary local exports with manifest validation.
- Use `MixedDataset` and its `sampler()` method to train on several datasets at once.
- Use [`PackedReader`](../reference/api/io/readers.md#prejectory.io.readers.PackedReader) for fast
  random access to one split without a manifest.
- Use [`PickleReader`](../reference/api/io/readers.md#prejectory.io.readers.PickleReader) for simple local
  workflows and easy inspection.
- Keep reader-side code backend-neutral by depending on the shared
  [`SceneRecord`](../reference/api/io/index.md#prejectory.io.SceneRecord) contract.
