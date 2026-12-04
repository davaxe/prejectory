# Forecast training on the RTX 4080 SUPER

The fastest pipeline for the 552K-parameter model assembled the seven model
tensors in one persistent Torch worker and pinned the batch. It trained at
197–201 steps/s across two runs, compared with 127–140 steps/s for the Torch
list loader with zero workers. For the 2.17M-parameter model, the zero-worker
list loader reached 106 steps/s against 113 steps/s with GPU-resident batches.

## Setup

- Windows 11, NVIDIA GeForce RTX 4080 SUPER, Python 3.12.10, PyTorch
  2.11.0+cu128, and PyG 2.8.1. The model trained with bfloat16 autocast and
  fused AdamW.
- Three packed sources of 4,096 synthetic scenes each used 8–96 agents,
  31–91 frames, and up to 2,048 map nodes per scene. The seeded sampler drew
  the same 2,048 scenes in a 3:2:1 mixture for each case. Each epoch replayed
  those scenes in batches of 32 to control the input shapes and disk cache.
- A temporal convolutional model used the last 32 observation frames and
  pooled map and agent context to predict up to 30 future positions. Each
  training step included masked loss, backward, and an optimizer update.
  The Torch and PyG pipelines produced identical model inputs in four
  checked batches.
- Each configuration ran in a separate process. One warm-up epoch covered
  loader startup and CUDA initialization. The table shows medians across the
  next three epochs. CUDA synchronization happened at epoch boundaries.

## 552K parameters

| Pipeline | Workers | Pinned | ms/step | Steps/s | Host batch wait (ms) | Copy stream interval (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Torch list | 0 | No | 7.89 | 126.7 | 2.11 | 0.29 |
| Torch list | 2 | No | 14.38 | 69.5 | 8.34 | 0.27 |
| Torch tensor batch | 0 | No | 7.06 | 141.7 | 3.28 | 0.27 |
| Torch tensor batch | 0 | Yes | 6.94 | 144.1 | 3.34 | 0.13 |
| Torch tensor batch | 1 | Yes | 5.07 | 197.1 | 0.62 | 0.14 |
| Torch tensor batch | 2 | No | 7.25 | 137.9 | 0.50 | 0.39 |
| Torch tensor batch | 2 | Yes | 6.53 | 153.2 | 0.21 | 0.14 |
| PyG forecast | 0 | No | 11.12 | 89.9 | 6.83 | 0.26 |
| PyG forecast | 1 | No | 14.65 | 68.3 | 8.48 | 0.34 |
| PyG forecast | 2 | No | 8.85 | 113.0 | 2.01 | 0.30 |
| GPU-resident replay | — | — | 4.16 | 240.6 | 0.00 | 0.00 |

The zero-worker list rerun took 7.15 ms/step. The one-worker and two-worker
pinned batch reruns took 4.97 and 6.52 ms/step. Collecting model tensors in the
worker reduced the two-worker Torch step from 14.38 to 7.25 ms with pageable
memory. Pinning then brought it to 6.53 ms. The one-worker pinned run was
faster despite recording more host wait, illustrating why total step time is
the main comparison.

## 2.17M parameters

| Pipeline | Workers | Pinned | ms/step | Steps/s | Host batch wait (ms) | Copy stream interval (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Torch list | 0 | No | 9.42 | 106.1 | 1.95 | 0.24 |
| Torch tensor batch | 1 | Yes | 10.93 | 91.5 | 0.29 | 0.15 |
| Torch tensor batch | 2 | Yes | 11.76 | 85.0 | 0.22 | 0.14 |
| PyG forecast | 0 | No | 11.65 | 85.9 | 6.92 | 0.29 |
| PyG forecast | 1 | No | 14.42 | 69.3 | 8.53 | 0.29 |
| PyG forecast | 2 | No | 14.23 | 70.3 | 2.11 | 0.30 |
| GPU-resident replay | — | — | 8.88 | 112.7 | 0.00 | 0.00 |

The zero-worker Torch step was within 0.55 ms of GPU-resident replay. More
aggressive loading work has limited room to improve this configuration.
PyG was fastest with two workers for the smaller model and zero workers for
the wider model. Both used the same forecast model as the Torch cases.

The Torch tensor batch sends only the inputs used by this model. It retains
the trajectory and validity masks plus per-scene agent and map membership.
Models that use PyG graph edges or other metadata need batches that carry
those fields. Host wait, host preparation, and CUDA intervals can overlap.
CUDA intervals can include gaps while the host submits work. The replay
case preloads the benchmark batches and serves as a reference for the model.
Peak allocated CUDA memory was 237/454 MiB for the streaming runs and
388/604 MiB for replay, for the two model widths respectively.

See the [benchmark commands](README.md#single-gpu-training-benchmark).

## Full-record worker transfer

A follow-up tested transport that retains every Torch record field and groups
the tensors into one CPU buffer per dtype during worker serialization. The
receiver gets the same record classes with tensor views into those buffers.
Exact field comparisons passed for 32 full-scene and 32 forecast records.
Each batch went from 304 nonempty tensor storages to five. This is a benchmark
prototype. Views can keep the entire buffer alive when a consumer retains an
individual tensor, and forecast views can have different strides.

The loader-only tests used the same PyTorch build, 2,048 scenes per epoch,
and batches of 32. The main process consumed complete records. The warm
measurements show how quickly the reader and loader can deliver data.

| Torch workload | 0 workers, scenes/s | 2 workers, ordinary scenes/s | 2 workers, grouped scenes/s |
| --- | ---: | ---: | ---: |
| Single-source scene | 16,391 | 3,295 | 9,552 |
| Single-source forecast | 13,797 | 3,136 | 7,087 |
| Mixed scene | 13,954 | 3,027 | 11,455 |
| Mixed forecast | 12,191 | 3,106 | 8,841 |

Grouping improved two-worker throughput by 2.3–3.8× across the four cases.
Zero workers still delivered 32 scenes every 2.0–2.6 ms on average, with
p95 batch waits of 4.5–5.4 ms. Sampled process-tree RSS was 1.17–1.34 GiB
with zero workers and 2.57–2.61 GiB with two workers across these runs.

The training comparison kept full-record delivery and assembled the model
inputs in the training process for every row.

| Torch record transport | 552K model, ms/step | 2.17M model, ms/step |
| --- | ---: | ---: |
| 0 workers | 7.06 | 9.55 |
| 1 worker, ordinary | 14.73 | 16.01 |
| 1 worker, grouped | 8.95 | 10.57 |
| 2 workers, grouped | 9.49 | 15.00 |

The improvement in worker transport carried over to training compared with
ordinary one-worker transfer. Zero workers remained fastest for both models
when the training process received complete records. The earlier speedup
from one pinned worker used a collator that prepared only the inputs needed
by the benchmark model.

## Batch size

The 552K-parameter model trained on the same 2,048 mixed scenes in the same
order at all three batch sizes. The one-worker Torch case used grouped
full-record transfer. CUDA memory is peak allocated memory.

| Scenes per batch | Torch 0 workers, ms/step | Torch 0 workers, scenes/s | Torch 1 worker, scenes/s | PyG 0 workers, ms/step | PyG 0 workers, scenes/s | Peak CUDA memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 7.46 | 4,292 | 3,432 | 11.32 | 2,827 | 237 MiB |
| 64 | 10.94 | 5,849 | 4,125 | 18.08 | 3,540 | 392 MiB |
| 128 | 21.85 | 5,859 | 4,129 | 34.09 | 3,754 | 718 MiB |

With zero workers, batch 64 raised Torch training throughput by 36%.
Batch 128 delivered essentially the same throughput as 64 with 326 MiB
more allocated CUDA memory. The loader-only mixed forecast pass delivered
12,191, 11,458, and 11,390 scenes/s at the three sizes. Its p95 batch waits
were 5.39, 9.00, and 13.85 ms.

PyG gained 25% in training throughput from 32 to 64 and another 6%
from 64 to 128. Average host wait for a PyG batch rose from 6.97 ms at
batch 32 to 12.90 ms at 64 and 26.18 ms at 128.

The three batch sizes use 64, 32, and 16 optimizer updates per epoch
respectively. The comparison measures training throughput on the fixed
scene workload.

### Additional workers at larger batch sizes

The follow-up used the same model, sampled scenes, and epoch lengths. The
Torch two-worker cases used grouped full-record transfer unless specified.

| Pipeline | Batch size | 0 workers, scenes/s | 2 workers, scenes/s | 0 → 2 worker average batch wait |
| --- | ---: | ---: | ---: | ---: |
| Torch forecast | 64 | 5,849 | 3,538 | 3.94 → 6.73 ms |
| Torch forecast | 128 | 5,859 | 3,066 | 7.73 → 14.91 ms |
| PyG forecast | 64 | 3,540 | 3,443 | 12.90 → 4.58 ms |
| PyG forecast | 128 | 3,754 | 3,761 | 26.18 → 14.59 ms |

Two workers reduced batch wait for PyG at both sizes, with a similar
end-to-end training rate. With ordinary Torch per-scene tensor transfer,
two workers at batch 128 reached 1,211 scenes/s, with an average batch wait
of 78.88 ms. Grouping the tensors recovered much of that worker throughput.
Four PyG workers at batch 128 reduced average wait further to 9.87 ms and
processed 3,498 scenes/s.
