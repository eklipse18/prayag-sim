# Vehicle mass-property configurations

These JSON files use the `prayag.vehicle_config/1` schema. Each configuration
references a fitted engine map under `../hotfire/fitted/` and supplies
placeholder rocket and motor mass properties needed to build a
`ThrottleableMotor` and `Rocket`.

> **Status:** synthetic placeholder values. They are not qualified vehicle
> designs. In particular, the fixed propellant CoM and linearly scaled
> propellant inertia are Phase-1 lumped-model assumptions, not tank-level
> mass properties.

`scripts/check_feasibility.py` loads these configurations and reports the
throttle-range hover check. `scripts/demo_throttle_core.py` builds and flies
the 300 N hop placeholder configuration.