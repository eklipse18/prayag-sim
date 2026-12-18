# Engine model fit report — 2.5 kN Prayag landing engine (placeholder)

- Output map: `data/hotfire/fitted/engine_2500N_prayag_map.json`
- Source CSV: `data/hotfire/engine_2500N_prayag_sweep_SYNTHETIC.csv`
- Source SHA-256: `bd4a92bf285ce7b9e84d0a13876667df63853b984b4e4822cced6581f2a8a54b`
- Exit area: 0.002 m²
- Reference pressure: 101325.0 Pa
- Throttle range: [0.2, 1.0]
- Ignition delay: 0.1 s
- Shutdown delay: 0.06 s
- Steady-window fraction: 0.5
- Residual RMS pass threshold: 3.00% of reading
- Fit status: PASS

> **Provenance:** SYNTHETIC PLACEHOLDER DATA — not real hot-fire measurements. Derived from placeholder engine config and synthetic sweep CSV; replace with real hot-fire data.

## Steady-state points and residuals

| Throttle | Dwells | Samples | Measured net thrust (N) | Fitted net thrust (N) | RMS residual (N) | RMS residual (%) | mdot (kg/s) | mdot source | Isp vacuum (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0.200 | 1 | 100 | 338.432 | 338.432 | 1.9940 | 0.589 | 0.211995 | measured | 260.27 |
| 0.500 | 1 | 100 | 1148.747 | 1148.747 | 2.1901 | 0.191 | 0.529986 | measured | 260.01 |
| 1.000 | 1 | 100 | 2500.383 | 2500.383 | 2.1603 | 0.086 | 1.059975 | measured | 260.04 |

Maximum point RMS residual: 0.589% (1.9940 N).

## Interpolation and bounds

Piecewise-linear interpolation between fitted throttle points.
Requests outside the allowed throttle range raise `ValueError`; no
silent extrapolation is performed. Ambient correction is
`F = max(F_vac(u) - p_amb * A_e, 0)`.

## Plots

- `data/hotfire/fitted/engine_2500N_prayag_thrust_vs_throttle.png`
- `data/hotfire/fitted/engine_2500N_prayag_mdot_isp_vs_throttle.png`
- `data/hotfire/fitted/engine_2500N_prayag_measured_vs_fitted_trace.png`
