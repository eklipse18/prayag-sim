# Phase 1 throttle-core demo output

- Vehicle config: `/home/vivaan/workingfolder/projects/prayag_aerospace/prayag-sim/data/vehicles/vehicle_300N_hop_100m.json` (placeholder config)
- Schedule: 100 % burn -> coast -> 55 % restart -> shutdown; profile boundaries [0.08, 1.55, 3.08, 4.05] s

| Mode | Final time (s) | Max altitude AGL (m) | Final AGL (m) | Ends in air | Max thrust error (N) | Propellant closure |
|---|---:|---:|---:|---|---:|---:|
| 3 DOF | 5.500 | 111.03 | 111.03 | True | 0.000e+00 | 0.000000% |
| 6 DOF | 5.500 | 111.03 | 111.03 | True | 2.842e-14 | 0.000000% |

3-DOF sizing benchmark (5 runs): median 0.0091 s, max 0.0092 s (target < 0.2 s).

Summary JSON: `/home/vivaan/workingfolder/projects/prayag_aerospace/prayag-sim/data/hotfire/fitted/demo_throttle_core_summary.json`
Trajectory plot: `/home/vivaan/workingfolder/projects/prayag_aerospace/prayag-sim/data/hotfire/fitted/demo_throttle_core_trajectory.png`
