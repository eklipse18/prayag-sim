# Engine model fit report — 250 N validated engine (placeholder)

- Output map: `data/hotfire/fitted/engine_250N_validated_map.json`
- Source CSV: `data/hotfire/engine_250N_validated_sweep_SYNTHETIC.csv`
- Source SHA-256: `12732d895d0b00ac6e39dc05fb408e8dde8c2ec047d9aa14f6eb12c7d59c54cd`
- Exit area: 0.0004 m²
- Reference pressure: 101325.0 Pa
- Throttle range: [0.2, 1.0]
- Ignition delay: 0.08 s
- Shutdown delay: 0.05 s
- Steady-window fraction: 0.5
- Residual RMS pass threshold: 3.00% of reading
- Fit status: PASS

> **Provenance:** SYNTHETIC PLACEHOLDER DATA — not real hot-fire measurements. Derived from placeholder engine config and synthetic sweep CSV; replace with real hot-fire data.

## Steady-state points and residuals

| Throttle | Dwells | Samples | Measured net thrust (N) | Fitted net thrust (N) | RMS residual (N) | RMS residual (%) | mdot (kg/s) | mdot source | Isp vacuum (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0.200 | 1 | 100 | 50.040 | 50.040 | 0.2452 | 0.490 | 0.041029 | measured_from_tank_slope | 225.10 |
| 0.500 | 1 | 100 | 125.014 | 125.014 | 0.2164 | 0.173 | 0.075019 | measured_from_tank_slope | 225.02 |
| 1.000 | 1 | 100 | 249.984 | 249.984 | 0.2424 | 0.097 | 0.131670 | measured_from_tank_slope | 224.99 |

Maximum point RMS residual: 0.490% (0.2452 N).

## Interpolation and bounds

Piecewise-linear interpolation between fitted throttle points.
Requests outside the allowed throttle range raise `ValueError`; no
silent extrapolation is performed. Ambient correction is
`F = max(F_vac(u) - p_amb * A_e, 0)`.

## Plots

- `data/hotfire/fitted/engine_250N_validated_thrust_vs_throttle.png`
- `data/hotfire/fitted/engine_250N_validated_mdot_isp_vs_throttle.png`
- `data/hotfire/fitted/engine_250N_validated_measured_vs_fitted_trace.png`
