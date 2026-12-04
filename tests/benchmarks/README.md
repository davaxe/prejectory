# Read benchmarks

Benchmarks Packed, Pickle, MDS, and Zarr reads, Torch/PyG DataLoaders, and combined MDS
streams using 128 synthetic scenes. No external datasets are needed.

```sh
uv sync --group test --extra mds --extra zarr --extra torch --extra pyg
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

## Backend comparison at scale

`compare_backends.py` writes the same scenes with every backend and compares
write time, disk size, and reads over several datasets mixed together: open
time, sequential and shuffled reads with a warm and a cold page cache, MDS's
shuffled stream iteration, and a shuffled Torch DataLoader with workers. It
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
