# Engine model validation — 250 N validated engine (placeholder)

- Fitted map: `data/hotfire/fitted/engine_250N_validated_map.json`
- Map SHA-256: `a908aacc3513d513f4e66dd0bccd5f4a875cd8498c91d38951d37a6ce456d701`
- Sweep CSV: `data/hotfire/engine_250N_validated_sweep_SYNTHETIC.csv` (SHA-256 `12732d895d0b00ac6e39dc05fb408e8dde8c2ec047d9aa14f6eb12c7d59c54cd`)
- Steps CSV: `data/hotfire/engine_250N_validated_steps_SYNTHETIC.csv` (SHA-256 `d18ba5ac6c3482b8b0fbb5cb6d10e3631112dbeaf5f9ebf4c4506affe82e881b`)
- Residual RMS threshold: 3.00%
- Validation status: PASS

> **Provenance:** SYNTHETIC PLACEHOLDER DATA - validation against synthetic sweep/step CSVs, not real hot-fire measurements.

## Sweep steady-state residuals

| Throttle | Samples | Measured ambient thrust (N) | Fitted ambient thrust (N) | Mean residual (N) | RMS residual (N) | RMS residual (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.200 | 100 | 50.040 | 50.040 | 0.0000 | 0.2452 | 0.490 |
| 0.500 | 100 | 125.014 | 125.014 | 0.0000 | 0.2164 | 0.173 |
| 1.000 | 100 | 249.984 | 249.984 | 0.0000 | 0.2424 | 0.097 |

Maximum sweep RMS residual: 0.490%.

## Step-test steady-state checks

| Throttle | Samples | Measured ambient thrust (N) | Fitted ambient thrust (N) | Relative error (%) |
|---:|---:|---:|---:|---:|
| 1.000 | 101 | 249.957 | 249.984 | -0.011 |
| 0.600 | 101 | 150.008 | 150.008 | -0.000 |

## Step-response diagnostics (Phase 2 only)

| Command time (s) | Transition | Delta net thrust (N) | Estimated delay (s) | Estimated tau (s) | 10–90% rise (s) |
|---:|---|---:|---:|---:|---:|
| 0.500 | off → 1.00 | 249.98 | 0.0840 | 0.0600 | 0.1322 |
| 2.000 | 1.00 → 0.50 | -124.97 | -0.0012 | 0.0601 | 0.1319 |
| 3.000 | 0.50 → 0.20 | -74.97 | -0.0012 | 0.0593 | 0.1318 |
| 4.000 | 0.20 → off | -50.04 | 0.0455 | n/a (clamped) | 0.0377 |
| 5.000 | off → 0.60 | 150.01 | 0.0895 | 0.0599 | 0.1319 |
| 6.500 | 0.60 → off | -150.01 | 0.0459 | n/a (clamped) | 0.0687 |

Fixed ignition/shutdown delays remain the Phase-1 model; the fitted time constants are recorded for the Phase-2 actuator model and are not applied to flight thrust.
