# SIND

SIND is a drone dataset for signalized intersections in China. It combines multi-agent urban motion with traffic-light information, which makes it particularly useful for studying interaction under explicit traffic control.

<div class="summary-grid">
  <div class="summary-item"><span>Domain</span><strong>Urban</strong></div>
  <div class="summary-item"><span>Release year</span><strong>2022</strong></div>
  <div class="summary-item"><span>Primary agents</span><strong>Mixed</strong></div>
  <div class="summary-item"><span>Capture platform</span><strong>Drone + camera</strong></div>
  <div class="summary-item"><span>Map context</span><strong>HD</strong></div>
  <div class="summary-item"><span># Records</span><strong>processed scene records planned</strong></div>
</div>

## Default prediction task

The `benchmark` prediction task is selected automatically. In the project config, select it explicitly with `task = "benchmark"` or disable prediction bounds with `task = "none"`.

| Setting | Default |
| ------- | ------- |
| Configured horizon | 70 frames (benchmark origin 20) @ 10.0 Hz |
| Effective horizon | 70 frames (benchmark origin 20) @ 10.0 Hz |
| Source unit | Recording |
| Source bounds | 4715-16023 frames (observed) |
| Resampling | None |
| Sliding windows | Enabled, strict, step 25 |
| Screening | Prune agents with fewer than 2 observations |
| Maps | Full map |

## Dataset compatibility

Expected raw data layout for this loader.

| Field | Value |
| ----- | ----- |
| Expected release/layout | SinD city and recording directory layout |
| Loader expectation | The loader uses the city and recording directories directly and does not parse a separate release marker. |

## Normalization

### Agent categories

| Dataset type | Prejectory type |
| ------------ | -------------- |
| `motorcycle` | `MOTORCYCLE` |
| `car` | `CAR` |
| `truck` | `TRUCK` |
| `tricycle` | `TRICYCLE` |
| `bus` | `BUS` |
| `bicycle` | `BICYCLE` |
| `pedestrian` | `PEDESTRIAN` |
| `animal` | `ANIMAL` |

### Map types

| Dataset type | Prejectory type |
| ------------ | -------------- |
| `road_border` | `ROAD_BORDER` |
| `fence` | `ROAD_BORDER` |
| `wall` | `ROAD_BORDER` |
| `curbstone` | `CURB` |
| `stop_line` | `STOP` |
| `regulatory_element` | `REGULATORY` |
| `virtual` | `VIRTUAL` |
| `pedestrian_marking` | `PEDESTRIAN_MARKING` |
| `bike_marking` | `BIKE_MARKING` |
| `guard_rail` | `GUARD_RAIL` |
| `line_thin` with `subtype=dashed` | `LINE_THIN_DASHED` |
| `line_thin` without `subtype=dashed` | `LINE_THIN` |
| `line_thick` with `subtype=dashed` | `LINE_THICK_DASHED` |
| `line_thick` without `subtype=dashed` | `LINE_THICK` |

## Split support

Use the CLI for current native split and assignment support.

```bash
prejectory inspect sind
```

## References

- Dataset paper: [SIND: A Drone Dataset at Signalized Intersection in China](https://arxiv.org/abs/2209.02297)

## Expected structure

```text
sind/
├── Chanchun/
│   ├── changchun_pudong_507_009/
│   ├── changchun_pudong_507_010/
│   ├── ...
│   └── Chanchun_Pudom.osm
├── Chongqing/
│   ├── 6_22_NR_1/
│   ├── 6_22_NR_2/
│   ├── ...
│   └── NR_ll2.osm
├── Tianjin/
│   ├── 7_28_1/
│   ├── 8_2_1/
│   ├── ...
│   └── map_relink_law_save.osm
└── Xi'an/
    ├── xian_412_m1/
    ├── xian_412_m2/
    ├── ...
    └── Xi'an_Shanglin.osm


```
