# Hover-feasibility report (placeholder configs)

> **Provenance:** SYNTHETIC PLACEHOLDER CONFIGURATIONS — engine maps and
> vehicle masses are placeholders, not qualified Prayag hardware data.

Criterion: feasible steady hover/descent requires
`T_min(20 % floor) <= m_landing g <= T_max` at sea-level ambient pressure.
`T_min >= m g` is explicitly flagged: the vehicle cannot throttle below
its own weight without hoverslam or ballast.

## Configured vehicles

| Vehicle | Engine | Landing mass (kg) | Weight (N) | T_min (N) | T_max (N) | Feasible | Flag / message |
|---|---|---:|---:|---:|---:|---|---|
| 250 N validated engine test vehicle (placeholder) | 250 N validated engine (placeholder) | 10.00 | 98.07 | 50.04 | 249.98 | yes | OK: Feasible: weight 98.1 N lies within throttle range [50.0, 250.0] N at 101325 Pa. |
| 100 m hop demonstrator (placeholder) | 300 N throttleable engine (placeholder) | 8.00 | 78.45 | 19.52 | 300.02 | yes | OK: Feasible: weight 78.5 N lies within throttle range [19.5, 300.0] N at 101325 Pa. |
| 40 km sounding vehicle (placeholder) | 2.5 kN Prayag landing engine (placeholder) | 95.00 | 931.63 | 338.43 | 2500.38 | yes | OK: Feasible: weight 931.6 N lies within throttle range [338.4, 2500.4] N at 101325 Pa. |

## 2.5 kN / 20 % floor oversized-engine check

| Case | Landing mass (kg) | Weight (N) | T_min (N) | T_max (N) | Feasible | Flag / message |
|---|---:|---:|---:|---:|---|---|
| 40 km sounding vehicle (placeholder) (25 kg landing-mass check) | 25.00 | 245.17 | 338.43 | 2500.38 | no | FLAGGED: Infeasible: minimum throttle thrust 338.4 N exceeds landing weight 245.2 N; vehicle cannot throttle below its own weight (minimum hoverable mass is 34.5 kg). |

Note: 2.5 kN map values and landing masses are synthetic placeholders;
the `T_min >= m g` flag logic is the deliverable checked here.
