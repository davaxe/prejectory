# nuScenes

nuScenes is a multimodal autonomous-driving benchmark that combines tracked actors, sensor data, and city-scale map context. It is one of the most widely used general-purpose datasets for self-driving perception and forecasting research.

<div class="summary-grid">
  <div class="summary-item"><span>Domain</span><strong>Mixed urban</strong></div>
  <div class="summary-item"><span>Release year</span><strong>2020</strong></div>
  <div class="summary-item"><span>Primary agents</span><strong>Mixed</strong></div>
  <div class="summary-item"><span>Capture platform</span><strong>Vehicle</strong></div>
  <div class="summary-item"><span>Map context</span><strong>HD</strong></div>
  <div class="summary-item"><span># Records</span><strong>processed scene records planned</strong></div>
</div>

## Default prediction task

The `benchmark` prediction task is selected automatically. In the project config, select it explicitly with `task = "benchmark"` or disable prediction bounds with `task = "none"`.

| Setting | Default |
| ------- | ------- |
| Configured horizon | 16 frames (benchmark origin 4) @ 2.0 Hz |
| Effective horizon | 76 frames (benchmark origin 16) @ 10.0 Hz |
| Source unit | Scene |
| Source bounds | 32-41 frames (observed) |
| Resampling | 5:1 (linear) |
| Sliding windows | Enabled, strict, step 1 |
| Screening | Drop parked and undefined actors, ignore categories matching `object`, and prune agents with fewer than 2 observations |
| Maps | Trajectory buffer (radius=25) |

## Dataset compatibility

Expected raw data layout for this loader.

| Field | Value |
| ----- | ----- |
| Expected release/layout | nuScenes v1.0 metadata with map expansion v1.3 |
| Loader expectation | The loader expects `v1.0-trainval_meta`, `v1.0-test_meta`, and `nuScenes-map-expansion-v1.3`. |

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
| Lane polygon outline | Not emitted |

## Split support

Use the CLI for current native split and assignment support.

```bash
prejectory inspect nuscenes
```

## References

- Dataset paper: [nuScenes: A Multimodal Dataset for Autonomous Driving](https://arxiv.org/abs/1903.11027)

## Expected structure

```text
nuscenes/
├── nuScenes-map-expansion-v1.3/
│   └── expansion/
│       ├── boston-seaport.json
│       ├── singapore-onenorth.json
│       └── ...
└── v1.0-trainval_meta/
```
