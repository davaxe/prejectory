# Read benchmarks

Benchmarks packed (uncompressed and zstd) and pickle reads, Torch/PyG DataLoaders, and
datasets combined with `MixedDataset` and `MixedSampler`, using 128 synthetic scenes. No
external datasets are needed.

```sh
uv sync --group test --extra torch --extra pyg
uv run --no-sync pytest tests/benchmarks --benchmark-only \
  --benchmark-save baseline --benchmark-histogram=.benchmarks/baseline
```

Compare after a change:

```sh
uv run --no-sync pytest tests/benchmarks --benchmark-only \
  --benchmark-save candidate --benchmark-compare \
  --benchmark-histogram=.benchmarks/comparison
```

Generate charts and a CSV from saved runs without rerunning the tests:

```sh
uv run --no-sync pytest-benchmark compare \
  --histogram=.benchmarks/saved --csv=.benchmarks/results
```

Open the generated `.benchmarks/*.svg` charts in a browser for timing distributions
and tooltips, or the CSV in a spreadsheet. Charts are grouped by workload.

Timings cover a 128-scene pass with warm OS caches; setup and worker startup
are excluded. Divide by 128 for per-scene latency. Results are saved in
`.benchmarks/`. Use `-k` to select cases or `--benchmark-disable` to check
correctness without timing.

## CPU DataLoader benchmark at scale

Run the standalone loader benchmark to compare single-source and weighted
three-source reads through the Torch and PyG scene and forecast adapters.
It uses the packed writer to generate 4,096 scenes per source with 8–96 agents,
31–91 frames, seven features, validity masks, and up to 2,048 map nodes. It
reuses the corpus between runs.

```sh
uv sync --group test --extra torch --extra pyg
uv run --no-sync python -m tests.benchmarks.loading \
  --work .cache/loader-corpus --output baseline.json
```

Each configuration runs in a fresh process, with batches of 32 and either zero
or two persistent workers. One startup epoch precedes three measured epochs of
1,024 samples each. The report includes first-batch latency, median and p95
batch wait, scenes per second, and sampled peak RSS across the loader process
and its workers. Summed RSS can count shared pages more than once. The harness
uses `psutil` for RSS and leaves the operating system's file cache in place.

To compare ordinary Torch record transfer with the experimental transport
that groups complete records into one buffer per dtype, run the same command
twice with `--adapters torch-scene torch-forecast --workers 2` and add
`--coalesced` to the second run.

## Single-GPU training benchmark

`tests.benchmarks.training` runs forward, masked trajectory loss, backward, and
AdamW on packed scenes sampled from three sources. The same seeded batches feed
each pipeline. The default 192-wide model encodes trajectories with temporal
convolutions and uses pooled agent and map context to predict future positions.

Use a CUDA-enabled Python environment with this project, the `pyg` extra,
`pytest`, and `psutil` installed. The measured Windows environment used the
CUDA 12.8 build of PyTorch 2.11.0 from the
[PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).

```sh
python -m tests.benchmarks.training --work .benchmarks/training-corpus --pipeline torch-list
python -m tests.benchmarks.training --work .benchmarks/training-corpus --pipeline torch-batch --workers 1 --pin-memory
python -m tests.benchmarks.training --work .benchmarks/training-corpus --pipeline pyg --workers 2
python -m tests.benchmarks.training --work .benchmarks/training-corpus --pipeline resident
```

`torch-list` passes full records through the loader and assembles model inputs
in the training process. `torch-batch` assembles the same inputs during
collation. `pyg` uses the project's forecast collator, then selects the same
model inputs. `resident` copies the sampled batches to the GPU before timing
to measure the same model with inputs already on the device.

One warm-up epoch precedes three measured epochs. Each epoch uses 2,048
scenes and batches of 32. The script prints JSON with end-to-end throughput,
host-side batch wait and preparation, CUDA stream timings, and peak allocated
CUDA memory. Use `--output` to save a copy or `--width 384` for the wider model.
See the [RTX 4080 SUPER measurements](training-results.md).

Use `--pipeline torch-list --workers 1` with and without `--coalesced` to
compare full-record worker transfer while keeping model inputs and the
training loop identical.

## Backend comparison at scale

`compare_backends.py` writes the same scenes with every backend and compares
write time, disk size, and reads over several datasets combined with
`MixedDataset`: open time, sequential and shuffled reads with a warm and a cold
page cache, and a `MixedSampler`-ordered Torch DataLoader with workers. It
runs outside pytest because a single pass takes minutes.

```sh
# Generated scenes, three datasets of 3000
uv run --no-sync python tests/benchmarks/compare_backends.py --work .cache/backend-bench \
  synthetic --datasets 3 --scenes 3000
# Raw datasets under $TRAJ_DATA, processed once and kept in memory
uv run --no-sync python tests/benchmarks/compare_backends.py --work .cache/backend-bench \
  real --datasets highd,ind,argoverse2,eth --limit 1500
```

Real-mode write times subtract the time spent encoding scenes to records, so
they isolate the storage backend. Cold reads evict the export from the page
cache with `posix_fadvise`; no root access is needed.
