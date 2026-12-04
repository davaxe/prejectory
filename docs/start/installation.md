# Installation

The base `prejectory` package is intentionally small. Install it first, then add optional extras for the CLI, compressed storage on older Python versions, Torch/PyG adapters, or dataset-specific loaders when needed. The `viz` extra is currently reserved for future visualization support.

## Requirements

- Python `>=3.12`
- `pip` or `uv`

Python 3.12 through 3.14 are supported, including all optional extras. Python
3.15 is experimental.

## Install the base package

```bash
pip install prejectory
```

The base package includes:

- the dataset registry and runtime planning API
- the processing pipeline
- built-in scene and schema types
- the `packed` and `pickle` storage backends
- the framework-neutral [`PackedReader`](../reference/api/io/readers.md#prejectory.io.readers.PackedReader)
  and [`PickleReader`](../reference/api/io/readers.md#prejectory.io.readers.PickleReader)
- [`MixedDataset`](../reference/api/io/index.md#prejectory.io.MixedDataset) for combining datasets

It does **not** include the CLI, Torch adapters, PyTorch Geometric adapters, any visualization implementation, or dataset-specific optional dependencies.

## Install optional features

Use extras to enable additional functionality.

```bash
pip install "prejectory[cli]"
pip install "prejectory[torch]"
pip install "prejectory[pyg]"
```

You can combine extras in one command:

```bash
pip install "prejectory[cli,zstd,torch,pyg]"
```

## Available extras

| Extra | Adds |
| --- | --- |
| `cli` | Typer/Rich command-line interface |
| `zstd` | Compressed packed output on Python before 3.14; newer versions include zstd |
| `torch` | Torch dataset adapters such as [`TorchSceneDataset`](../reference/api/io/adapters.md#prejectory.io.adapters.TorchSceneDataset) |
| `pyg` | PyTorch Geometric adapters such as [`HeteroSceneDataset`](../reference/api/io/adapters.md#prejectory.io.adapters.HeteroSceneDataset) |
| `viz` | Reserved placeholder extra for future visualization support. It currently adds no dependencies. |
| `waymo` | Optional dependencies for the Waymo dataset |
| `ad4che` | Optional dependencies for the AD4CHE dataset |

## Recommended installs

| Use case | Command |
| --- | --- |
| Basic processing with pickle output | `pip install prejectory` |
| CLI workflows | `pip install "prejectory[cli]"` |
| Compressed packed output before Python 3.14 | `pip install "prejectory[cli,zstd]"` |
| Torch training pipelines | `pip install "prejectory[torch]"` |
| PyG graph pipelines | `pip install "prejectory[pyg]"` |

## Readers and adapters

| API | Required extra |
| --- | --- |
| [`PickleReader`](../reference/api/io/readers.md#prejectory.io.readers.PickleReader) | none |
| [`PackedReader`](../reference/api/io/readers.md#prejectory.io.readers.PackedReader) | none; `zstd` for compressed exports before Python 3.14 |
| [`TorchSceneDataset`](../reference/api/io/adapters.md#prejectory.io.adapters.TorchSceneDataset) | `torch` |
| [`HeteroSceneDataset`](../reference/api/io/adapters.md#prejectory.io.adapters.HeteroSceneDataset) | `pyg` |

## Dataset-specific dependencies

Most built-in datasets are available with the base install. Some datasets require additional optional dependencies.

| Dataset | Required extra |
| --- | --- |
| `waymo` | `waymo` |
| `ad4che` | `ad4che` |

The dataset registry only exposes datasets whose dependencies are installed. As a result, `prejectory available` reflects the datasets supported by your current environment.

For example:

```bash
pip install "prejectory[cli,waymo]"
prejectory available
```

## Verify the installation

For the base package:

```bash
python -c "import prejectory"
```

For the CLI:

```bash
prejectory available
prejectory inspect a43
```

For Torch adapters:

```bash
python -c "from prejectory.io.adapters import TorchSceneDataset"
```

For full-horizon PyG adapters:

```bash
python -c "from prejectory.io.adapters import HeteroSceneDataset"
```
