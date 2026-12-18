# Engine model validation — 300 N throttleable engine (placeholder)

- Fitted map: `data/hotfire/fitted/engine_300N_throttleable_map.json`
- Map SHA-256: `6a680d532aca924bb26614935dad0b38d489a896b7775d4c68e124901e930905`
- Sweep CSV: `data/hotfire/engine_300N_throttleable_sweep_SYNTHETIC.csv` (SHA-256 `fea45fd0993183a872a91c258201052f5490a10bbae345ba0333261be45353d3`)
- Steps CSV: `data/hotfire/engine_300N_throttleable_steps_SYNTHETIC.csv` (SHA-256 `b3a5ae03ea5532f26780ebca7e79928cf04e2445aeb52dc334f7e460776e5cab`)
- Residual RMS threshold: 3.00%
- Validation status: PASS

> **Provenance:** SYNTHETIC PLACEHOLDER DATA - validation against synthetic sweep/step CSVs, not real hot-fire measurements.

## Sweep steady-state residuals

| Throttle | Samples | Measured ambient thrust (N) | Fitted ambient thrust (N) | Mean residual (N) | RMS residual (N) | RMS residual (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.200 | 100 | 19.524 | 19.524 | -0.0000 | 0.2910 | 1.490 |
| 0.500 | 100 | 149.317 | 149.317 | -0.0000 | 0.2693 | 0.180 |
| 1.000 | 100 | 300.016 | 300.016 | 0.0000 | 0.2987 | 0.100 |

Maximum sweep RMS residual: 1.490%.

## Step-test steady-state checks

| Throttle | Samples | Measured ambient thrust (N) | Fitted ambient thrust (N) | Relative error (%) |
|---:|---:|---:|---:|---:|
| 1.000 | 101 | 299.934 | 300.016 | -0.027 |
| 0.600 | 101 | 179.476 | 179.457 | +0.011 |

## Step-response diagnostics (Phase 2 only)

| Command time (s) | Transition | Delta net thrust (N) | Estimated delay (s) | Estimated tau (s) | 10–90% rise (s) |
|---:|---|---:|---:|---:|---:|
| 0.500 | off → 1.00 | 300.02 | 0.0844 | 0.0599 | 0.1316 |
| 2.000 | 1.00 → 0.50 | -150.70 | -0.0012 | 0.0600 | 0.1331 |
| 3.000 | 0.50 → 0.20 | -129.79 | -0.0012 | 0.0601 | 0.1305 |
| 4.000 | 0.20 → off | -19.52 | 0.0465 | n/a (clamped) | 0.0155 |
| 5.000 | off → 0.60 | 179.46 | 0.0900 | 0.0602 | 0.1323 |
| 6.500 | 0.60 → off | -179.46 | 0.0460 | n/a (clamped) | 0.0677 |

Fixed ignition/shutdown delays remain the Phase-1 model; the fitted time constants are recorded for the Phase-2 actuator model and are not applied to flight thrust.
