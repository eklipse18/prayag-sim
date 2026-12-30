# Prayag RocketPy extension demo - raw results

> **Data status:** SYNTHETIC PLACEHOLDERS - engine maps, hot-fire CSVs, vehicle mass properties and landing-gear geometry are not qualified Prayag data.

## 1. Engine map and feasibility

### Engine map points (300 N placeholder)

| Throttle | Vacuum thrust (N) | Sea-level net thrust (N) | Mass flow (kg/s) | Isp vac (s) | T/W at 8 kg |
|---:|---:|---:|---:|---:|---:|
| 0.20 | 70.19 | 19.52 | 0.03112 | 230.0 | 0.25 |
| 0.50 | 199.98 | 149.32 | 0.08866 | 230.0 | 1.90 |
| 1.00 | 350.68 | 300.02 | 0.15547 | 230.0 | 3.82 |

### Feasibility checks

| Case | Landing mass (kg) | Weight (N) | T_min (N) | T_max (N) | Feasible |
|---|---:|---:|---:|---:|---|
| validated_250N | 10.00 | 98.07 | 50.04 | 249.98 | yes |
| hop_300N | 8.00 | 78.45 | 19.52 | 300.02 | yes |
| sounding_2500N | 95.00 | 931.63 | 338.43 | 2500.38 | yes |
| sounding_2500N_25kg_check | 25.00 | 245.17 | 338.43 | 2500.38 | no |

## 2. Scripted propulsion (existing Phase 1 demo)

| Mode | t_final (s) | Max altitude AGL (m) | Final AGL (m) | Max thrust error (N) | Closure (%) |
|---|---:|---:|---:|---:|---:|
| 3 DOF | 5.500 | 111.033 | 111.033 | 0.000e+00 | 0.000000 |
| 6 DOF | 5.500 | 111.033 | 111.033 | 2.842e-14 | 0.000000 |

3-DOF sizing benchmark: median 0.0095 s, max 0.0096 s (target < 0.2 s).

## 3. Closed-loop control, TVC and RCS

| Metric | Value |
|---|---:|
| Controller rate / ticks | 50 Hz / 60 |
| Max tick-grid error (s) | 1.421e-16 |
| Max commanded / achieved throttle | 1.250 / 0.688 |
| Throttle saturation ticks | 14 |
| Max commanded / achieved gimbal (rad) | 0.070 / 0.068 |
| Max achieved / applied RCS (N m) | 1.000 / 0.500 |
| Active max / final angular rate (rad/s) | 2.4780 / 2.3248 |
| Axial baseline max angular rate (rad/s) | 0.000e+00 |
| RCS hold final omega, with / without RCS (rad/s) | 0.0005 / 0.5385 |
| RCS hold final tilt, with / without RCS (deg) | 0.01 / 57.28 |

## 4. Nominal powered landing

| Metric | Value |
|---|---:|
| Outcome / success | touchdown / True |
| Touchdown time (s) | 9.398655 |
| Final simulation time (s) | 12.000000 |
| Sink rate (m/s) | 1.0038 |
| Lateral speed (m/s) | 0.00139 |
| Tilt (deg) | 0.00000 |
| Miss distance (m) | 0.00675 |
| Support-polygon margin (m) | 0.14142 |
| Stable / tip-over | True / False |
| First contact leg / contact legs | 0 / (0, 1, 2, 3) |
| Engine on at contact | True |
| Propellant remaining (kg) | 1.425700 |
| Post-contact controller ticks | 0 |

### Criteria

| Criterion | Limit | Metric | Margin | Passed |
|---|---:|---:|---:|---|
| sink_rate | 2.000 m/s | 1.0038 m/s | 0.9962 | True |
| lateral_speed | 0.500 m/s | 0.0014 m/s | 0.4986 | True |
| tilt_deg | 8.000 deg | 0.0000 deg | 8.0000 | True |
| miss_distance | 0.500 m | 0.0068 m | 0.4932 | True |

### Cut-off and frozen phase

| Time point | Time (s) | Net thrust (N) | Engine on | Throttle | Mass flow (kg/s) | Propellant (kg) | z (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| One ULP before contact | 9.398655 | 87.6184 | 1 | 0.3506 | 0.06001 | 1.425700 | 500.997919 |
| At contact | 9.398655 | 0.0000 | 0 | 0.0000 | 0.00000 | 1.425700 | 500.997919 |
| Final time | 12.000000 | 0.0000 | 0 | 0.0000 | 0.00000 | 1.425700 | 500.997919 |

## 5. Negative, boundary and mass-property cases

| Case | Outcome | First leg | Sink (m/s) | Tilt (deg) | Miss (m) | Margin (m) | Stable | Criteria | Success |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| freefall_10m_analytic | touchdown | 0 | 14.00 | 0.00 | 0.00 | 0.141 | True | False | False |
| offpad_2p5m | touchdown | 0 | 1.04 | 0.00 | 2.50 | 0.141 | True | False | False |
| tilt_10deg_three_leg | touchdown | 0 | 6.26 | 10.00 | 0.00 | 0.110 | True | False | False |
| body_impact_short_legs | body_impact | None | 6.10 | 0.00 | 0.00 | 0.141 | True | False | False |
| static_tipover_boundary | touchdown | 0 | 1.98 | 0.00 | 0.00 | 0.000 | False | True | False |

### Landing-gear mass composition (static check)

| Quantity | Massless gear | 0.8 kg gear |
|---|---:|---:|
| Rocket dry mass (kg) | 7.500000 | 8.300000 |
| Dry CoM (m) | 0.250000 | 0.206627 |
| Dry I11 (kg m2) | 0.387500 | 0.549886 |
| Initial total mass (kg) | 9.500000 | 10.300000 |
| Initial CoM body z (m) | 0.313158 | 0.273301 |

## 6. Verification

Not embedded by the demo script; see docs/demo/prayag-extensions-demo-report.md and docs/validation/.

## Demo checks

- Engine map and feasibility checks passed: True
- Scripted propulsion checks passed: True
- Control/TVC/RCS checks passed: True
- Nominal landing checks passed: True
- Landing variant and gear-mass checks passed: True
