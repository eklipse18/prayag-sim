# Engine model fit report — 300 N throttleable engine (placeholder)

- Output map: `data/hotfire/fitted/engine_300N_throttleable_map.json`
- Source CSV: `data/hotfire/engine_300N_throttleable_sweep_SYNTHETIC.csv`
- Source SHA-256: `fea45fd0993183a872a91c258201052f5490a10bbae345ba0333261be45353d3`
- Exit area: 0.0005 m²
- Reference pressure: 101325.0 Pa
- Throttle range: [0.2, 1.0]
- Ignition delay: 0.08 s
- Shutdown delay: 0.05 s
- Steady-window fraction: 0.5
- Residual RMS pass threshold: 3.00% of reading
- Fit status: PASS

> **Provenance:** SYNTHETIC PLACEHOLDER DATA — not real hot-fire measurements. Derived from placeholder engine config and synthetic sweep CSV; mass flow estimated from nominal Isp (no measured mdot or tank-mass channel). Replace with real hot-fire data.

## Steady-state points and residuals

| Throttle | Dwells | Samples | Measured net thrust (N) | Fitted net thrust (N) | RMS residual (N) | RMS residual (%) | mdot (kg/s) | mdot source | Isp vacuum (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0.200 | 1 | 100 | 19.524 | 19.524 | 0.2910 | 1.490 | 0.031118 | estimated_from_isp | 230.00 |
| 0.500 | 1 | 100 | 149.317 | 149.317 | 0.2693 | 0.180 | 0.088662 | estimated_from_isp | 230.00 |
| 1.000 | 1 | 100 | 300.016 | 300.016 | 0.2987 | 0.100 | 0.155475 | estimated_from_isp | 230.00 |

Maximum point RMS residual: 1.490% (0.2910 N).

## Interpolation and bounds

Piecewise-linear interpolation between fitted throttle points.
Requests outside the allowed throttle range raise `ValueError`; no
silent extrapolation is performed. Ambient correction is
`F = max(F_vac(u) - p_amb * A_e, 0)`.

## Plots

- `data/hotfire/fitted/engine_300N_throttleable_thrust_vs_throttle.png`
- `data/hotfire/fitted/engine_300N_throttleable_mdot_isp_vs_throttle.png`
- `data/hotfire/fitted/engine_300N_throttleable_measured_vs_fitted_trace.png`
