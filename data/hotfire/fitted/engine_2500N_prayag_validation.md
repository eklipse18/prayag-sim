# Engine model validation — 2.5 kN Prayag landing engine (placeholder)

- Fitted map: `data/hotfire/fitted/engine_2500N_prayag_map.json`
- Map SHA-256: `4415d2e54a9292d2c0b508a923bb51d8e5e9388a69432693556ce73b52701897`
- Sweep CSV: `data/hotfire/engine_2500N_prayag_sweep_SYNTHETIC.csv` (SHA-256 `bd4a92bf285ce7b9e84d0a13876667df63853b984b4e4822cced6581f2a8a54b`)
- Steps CSV: `data/hotfire/engine_2500N_prayag_steps_SYNTHETIC.csv` (SHA-256 `9fce5c0d093bb22c5ebad432387b4ed0f80edad6d693e70aabb6c06d0955782f`)
- Residual RMS threshold: 3.00%
- Validation status: PASS

> **Provenance:** SYNTHETIC PLACEHOLDER DATA - validation against synthetic sweep/step CSVs, not real hot-fire measurements.

## Sweep steady-state residuals

| Throttle | Samples | Measured ambient thrust (N) | Fitted ambient thrust (N) | Mean residual (N) | RMS residual (N) | RMS residual (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.200 | 100 | 338.432 | 338.432 | -0.0000 | 1.9940 | 0.589 |
| 0.500 | 100 | 1148.747 | 1148.747 | 0.0000 | 2.1901 | 0.191 |
| 1.000 | 100 | 2500.383 | 2500.383 | 0.0000 | 2.1603 | 0.086 |

Maximum sweep RMS residual: 0.589%.

## Step-test steady-state checks

| Throttle | Samples | Measured ambient thrust (N) | Fitted ambient thrust (N) | Relative error (%) |
|---:|---:|---:|---:|---:|
| 1.000 | 101 | 2499.649 | 2500.383 | -0.029 |
| 0.600 | 101 | 1418.961 | 1419.074 | -0.008 |

## Step-response diagnostics (Phase 2 only)

| Command time (s) | Transition | Delta net thrust (N) | Estimated delay (s) | Estimated tau (s) | 10–90% rise (s) |
|---:|---|---:|---:|---:|---:|
| 0.500 | off → 1.00 | 2500.38 | 0.0998 | 0.0600 | 0.1319 |
| 2.000 | 1.00 → 0.50 | -1351.64 | -0.0012 | 0.0598 | 0.1317 |
| 3.000 | 0.50 → 0.20 | -810.32 | -0.0012 | 0.0604 | 0.1328 |
| 4.000 | 0.20 → off | -338.43 | 0.0561 | n/a (clamped) | 0.0457 |
| 5.000 | off → 0.60 | 1419.07 | 0.1020 | 0.0602 | 0.1327 |
| 6.500 | 0.60 → off | -1419.07 | 0.0560 | n/a (clamped) | 0.0873 |

Fixed ignition/shutdown delays remain the Phase-1 model; the fitted time constants are recorded for the Phase-2 actuator model and are not applied to flight thrust.
