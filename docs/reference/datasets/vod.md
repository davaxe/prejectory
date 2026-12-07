# VoD

The View-of-Delft prediction dataset is an urban mixed-traffic benchmark with a comparatively strong vulnerable-road-user presence. It is useful when you want an autonomous-driving prediction dataset that is less vehicle-dominated than many mainstream benchmarks.

<div class="summary-grid">
  <div class="summary-item"><span>Domain</span><strong>Urban</strong></div>
  <div class="summary-item"><span>Release year</span><strong>2024</strong></div>
  <div class="summary-item"><span>Primary agents</span><strong>Mixed</strong></div>
  <div class="summary-item"><span>Capture platform</span><strong>Vehicle</strong></div>
  <div class="summary-item"><span>Map context</span><strong>HD</strong></div>
  <div class="summary-item"><span># Records</span><strong>processed scene records planned</strong></div>
</div>

## Default prediction task

The `benchmark` prediction task is selected automatically. In the project config, select it explicitly with `task = "benchmark"` or disable prediction bounds with `task = "none"`.

| Setting | Default |
| ------- | ------- |
| Configured horizon | 35 frames (benchmark origin 5) @ 10.0 Hz |
| Effective horizon | 35 frames (benchmark origin 5) @ 10.0 Hz |
| Source unit | Recording |
| Source bounds | 36-784 frames (observed) |
| Resampling | None |
| Sliding windows | Enabled, strict, step 5 |
| Screening | Drop parked and undefined actors, remove duplicate `vehicle.ego` instances, and prune agents with fewer than 2 observations |
| Maps | Trajectory buffer (radius=25) |

## Dataset compatibility

Expected raw data layout for this loader.

| Field | Value |
| ----- | ----- |
| Expected release/layout | View of Delft v1.0 trainval and test layout |
| Loader expectation | The loader expects the `v1.0-trainval` and `v1.0-test` directory names. |

## Normalization

### Agent categories

| Dataset type | Prejectory type |
| ------------ | -------------- |
| `vehicle.car` | `CAR` |
| `vehicle.ego.car` | `CAR` |
| `vehicle.van` | `VAN` |
| `vehicle.construction` | `VAN` |
| `vehicle.bus.bendy` | `BUS` |
| `vehicle.bus.rigid` | `BUS` |
| `vehicle.truck` | `TRUCK` |
| `vehicle.trailer` | `TRAILER` |
| `vehicle.motorcycle` | `MOTORCYCLE` |
| `vehicle.bicycle` | `BICYCLE` |
| `vehicle.emergency.ambulance` | `CAR` |
| `vehicle.emergency.police` | `CAR` |
| `human.pedestrian.adult` | `PEDESTRIAN` |
| `human.pedestrian.child` | `PEDESTRIAN` |
| `human.pedestrian.construction_worker` | `PEDESTRIAN` |
| `human.pedestrian.police_officer` | `PEDESTRIAN` |
| `human.pedestrian.stroller` | `PEDESTRIAN` |
| `human.pedestrian.wheelchair` | `PEDESTRIAN` |
| `human.pedestrian` | `PEDESTRIAN` |
| `static_object.bicycle_rack` | `STATIC_OBJECT` |
| `movable_object.barrier` | `MOVEABLE_OBJECT` |
| `movable_object.debris` | `MOVEABLE_OBJECT` |
| `movable_object.pushable_pullable` | `MOVEABLE_OBJECT` |
| `movable_object.trafficcone` | `MOVEABLE_OBJECT` |
| `animal` | `ANIMAL` |

### Map types

| Dataset type | Prejectory type |
| ------------ | -------------- |
| `NIL` | `VIRTUAL` |
| `SINGLE_SOLID_WHITE` | `LINE_THIN` |
| `SINGLE_SOLID_YELLOW` | `LINE_THIN` |
| `SINGLE_ZIGZAG_WHITE` | `REGULATORY` |
| `DOUBLE_SOLID_WHITE` | `LINE_THIN_DOUBLE` |
| `DOUBLE_DASHED_WHITE` | `LINE_THIN_DOUBLE_DASHED` |
| Lane polygon outline | `LINE_THIN` |

## Split support

Use the CLI for current native split and assignment support.

```bash
prejectory inspect vod
```

## References

- Dataset paper: [Multi-class Trajectory Prediction in Urban Traffic using the View-of-Delft Prediction Dataset](https://pure.tudelft.nl/ws/portalfiles/portal/190220102/Multi-Class_Trajectory_Prediction_in_Urban_Traffic_Using_the_View-of-Delft_Prediction_Dataset.pdf)

## Expected structure

```text
vod/
├── maps/
│   └── expansion/
│       └── delft.json
├── v1.0-trainval/
└── v1.0-test/
```
