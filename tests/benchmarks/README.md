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
