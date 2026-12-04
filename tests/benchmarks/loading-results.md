# Packed DataLoader performance

Machine used for these measurements: Ryzen 7 7800X3D, 32 GiB RAM, Windows 11.
Python 3.12.10, Torch 2.15.0+cpu, PyG 2.8.1. CPU loading only.
The 12,288-scene corpus occupies 1.56 GB. See [the benchmark instructions](README.md)
for reproduction and the definition of summed peak RSS.

## Baseline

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
