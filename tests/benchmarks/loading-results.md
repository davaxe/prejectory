# Packed DataLoader performance

Measured on Windows 11 with a Ryzen 7 7800X3D and 32 GiB RAM.
Python 3.12.10, Torch 2.15.0+cpu, PyG 2.8.1. CPU loading only.
The 12,288-scene corpus occupies 1.56 GB. See [the benchmark instructions](README.md)
for reproduction and the definition of summed peak RSS.

## Initial baseline

Median of three warm epochs. Batch p95 excludes the first batch of each
epoch. Startup is the first batch of the untimed warmup epoch and includes
worker startup where applicable.

| Adapter | Sources | Workers | Scenes/s | Batch p95 (ms) | Startup (ms) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| torch-scene | single | 0 | 11726 | 5.72 | 38.1 | 717 |
| torch-scene | single | 2 | 2378 | 22.51 | 4733.2 | 1389 |
| torch-scene | mixed | 0 | 11386 | 6.48 | 46.5 | 765 |
| torch-scene | mixed | 2 | 3334 | 19.86 | 4441.5 | 1353 |
| torch-forecast | single | 0 | 10700 | 6.64 | 8.2 | 729 |
| torch-forecast | single | 2 | 2741 | 22.45 | 4571.0 | 1384 |
| torch-forecast | mixed | 0 | 10439 | 6.14 | 10.1 | 758 |
| torch-forecast | mixed | 2 | 2923 | 21.40 | 4479.0 | 1361 |
| pyg-scene | single | 0 | 4392 | 10.55 | 13.9 | 854 |
| pyg-scene | single | 2 | 4830 | 14.41 | 8228.9 | 1650 |
| pyg-scene | mixed | 0 | 4200 | 10.44 | 15.9 | 875 |
| pyg-scene | mixed | 2 | 4733 | 13.63 | 8054.1 | 1639 |
| pyg-forecast | single | 0 | 3406 | 12.21 | 18.1 | 841 |
| pyg-forecast | single | 2 | 2854 | 25.58 | 8235.6 | 1666 |
| pyg-forecast | mixed | 0 | 3268 | 11.92 | 19.0 | 883 |
| pyg-forecast | mixed | 2 | 2694 | 29.72 | 8540.9 | 1653 |

## Paired comparison

Reran the baseline from commit `2c60718` against the optimized code from
commit `8dde670`. Each case used the same corpus, seed, batch size, 1,024
samples per epoch, and three measured epochs after warmup. Each version ran
in a fresh process, alternating which ran first between configurations.

| Adapter | Sources | Workers | Scenes/s baseline → final | Change | Batch p95 ms baseline → final | First batch ms baseline → final | Peak RSS MiB baseline → final |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| torch-scene | single | 0 | 12955 → 13655 | +5.4% | 4.19 → 3.96 | 8 → 7 | 711 → 712 |
| torch-scene | single | 2 | 2378 → 2458 | +3.4% | 18.90 → 16.76 | 4465 → 4453 | 1383 → 1386 |
| torch-scene | mixed | 0 | 11284 → 12838 | +13.8% | 5.10 → 5.29 | 10 → 9 | 733 → 742 |
| torch-scene | mixed | 2 | 2437 → 2317 | -5.0% | 18.64 → 25.99 | 4478 → 4483 | 1356 → 1352 |
| torch-forecast | single | 0 | 11407 → 11582 | +1.5% | 5.21 → 5.57 | 8 → 8 | 716 → 714 |
| torch-forecast | single | 2 | 2123 → 2191 | +3.2% | 26.54 → 18.78 | 4469 → 4464 | 1391 → 1392 |
| torch-forecast | mixed | 0 | 10393 → 11085 | +6.7% | 5.93 → 5.42 | 10 → 10 | 759 → 754 |
| torch-forecast | mixed | 2 | 2187 → 2234 | +2.1% | 18.82 → 18.01 | 4491 → 4466 | 1361 → 1354 |
| pyg-scene | single | 0 | 4246 → 5111 | +20.4% | 10.58 → 9.46 | 14 → 13 | 835 → 837 |
| pyg-scene | single | 2 | 3750 → 4298 | +14.6% | 18.93 → 16.92 | 8016 → 8032 | 1650 → 1658 |
| pyg-scene | mixed | 0 | 4198 → 4798 | +14.3% | 10.77 → 9.83 | 17 → 15 | 873 → 874 |
| pyg-scene | mixed | 2 | 3507 → 4003 | +14.2% | 20.82 → 17.44 | 9358 → 8023 | 1642 → 1625 |
| pyg-forecast | single | 0 | 3147 → 3896 | +23.8% | 13.60 → 11.43 | 20 → 17 | 846 → 844 |
| pyg-forecast | single | 2 | 3018 → 3234 | +7.2% | 22.59 → 21.27 | 8621 → 9167 | 1673 → 1671 |
| pyg-forecast | mixed | 0 | 3330 → 3846 | +15.5% | 12.45 → 11.11 | 19 → 18 | 877 → 873 |
| pyg-forecast | mixed | 2 | 3039 → 3318 | +9.2% | 23.33 → 20.27 | 8029 → 8027 | 1652 → 1636 |

The two-worker mixed Torch scene case was slower in the paired matrix. Three
additional pairs with seven warm epochs each gave 2,442 → 2,408,
2,395 → 2,256, and 2,413 → 2,480 scenes/s. The median paired change was −1.4%,
with gains and losses across pairs. This case has no confirmed speedup.

## Isolated measurements

- Direct packed reads improved from 18.66 to 17.03 µs per scene in an interleaved
  randomized 4,096-scene pass. Removing duplicate index arrays saved about
  440 KiB of array storage for that source.
- Interleaved PyG measurements on the same ordered indices showed 11–14%
  higher zero-worker throughput after changing graph construction and padding.
- Small-scene ID validation improved zero-worker Torch throughput by 7–9%
  in interleaved full-scene and forecast measurements.
- For three sources with 1.7 million available records, a weighted
  million-sample epoch built in 21.37 ms versus 27.11 ms at the same 15.26 MiB
  peak traced allocation. For one pass, the peak fell from 25.94 to 20.60 MiB.
  For 3.2 million samples with repeats, the peak fell from 48.83 to 37.39 MiB.

## Remaining bottlenecks

- Worker startup on this Windows machine took roughly 4.5 seconds for Torch
  and 8–9 seconds for PyG. Once running, a profile of the mixed two-worker
  Torch scene loader showed 40,960 tensor storage rebuilds for 4,096 scenes.
  Batch deserialization took 1.58 seconds of 1.76 seconds in queue reads.
- PyG still allocates padded trajectories and packs graph tensors into each
  batch. Mixed forecast batches can contain several observation and prediction
  lengths, so they spend more time on padding and collation.
- The throughput and memory results cover CPU loading of uncompressed packed
  exports. Compressed packed and pickle paths were checked for correctness.
  Device transfer, model execution, and cold-cache storage were outside the
  timed comparison.
