"""Landing report printing for a simulated flight.

The :class:`LandingPrints` helper is attached to every :class:`Flight` as
``flight.prints.landing``.  It formats the values stored on
``flight.landing`` without recalculating physics.
"""

from __future__ import annotations


class LandingPrints:
    """Print landing metrics, criteria and outcome for a flight.

    Parameters
    ----------
    flight : Flight
        Simulated flight whose ``landing`` result should be reported.
    """

    def __init__(self, flight):
        self.flight = flight

    @staticmethod
    def _format_optional(value, spec=".3f", suffix=""):
        if value is None:
            return "N/A"
        return f"{value:{spec}}{suffix}"

    def landing_summary(self):
        """Print the landing outcome, contact metrics and criteria status."""
        landing = getattr(self.flight, "landing", None)
        print("\nLanding Summary\n")
        if landing is None:
            print("No landing result is available for this flight.")
            return

        print(f"Outcome: {landing.outcome}")
        print(f"Success: {landing.success}")
        print(
            "Touchdown time: "
            f"{self._format_optional(landing.touchdown_time, suffix=' s')}"
        )
        if landing.touchdown_time is not None:
            x_pos, y_pos, z_pos = landing.touchdown_position
            vx_pos, vy_pos, vz_pos = landing.touchdown_velocity
            print(
                f"Touchdown position - x: {x_pos:.3f} m | "
                f"y: {y_pos:.3f} m | z: {z_pos:.3f} m"
            )
            print(
                f"Touchdown velocity - vx: {vx_pos:.3f} m/s | "
                f"vy: {vy_pos:.3f} m/s | vz: {vz_pos:.3f} m/s"
            )
        if landing.body_impact_time is not None:
            print(f"Body impact time: {landing.body_impact_time:.3f} s")
            state = landing.body_impact_state
            print(
                f"Body impact position - x: {state[0]:.3f} m | "
                f"y: {state[1]:.3f} m | z: {state[2]:.3f} m"
            )
            print(
                f"Body impact velocity - vx: {state[3]:.3f} m/s | "
                f"vy: {state[4]:.3f} m/s | vz: {state[5]:.3f} m/s"
            )

        if landing.outcome != "no_touchdown":
            print(
                f"Pad centre - x: {landing.pad.x:.3f} m | "
                f"y: {landing.pad.y:.3f} m | "
                f"height: {landing.pad.height:.3f} m"
            )
            print(
                f"Miss distance: "
                f"{self._format_optional(landing.miss_distance, suffix=' m')}"
            )
            print(
                f"Sink rate: {self._format_optional(landing.sink_rate, suffix=' m/s')}"
            )
            print(
                "Lateral speed: "
                f"{self._format_optional(landing.lateral_speed, suffix=' m/s')}"
            )
            print(
                f"Tilt angle: {self._format_optional(landing.tilt_deg, suffix=' deg')}"
            )
            print(
                "Support polygon margin: "
                f"{self._format_optional(landing.support_polygon_margin, suffix=' m')}"
            )
            print(f"Tip over: {landing.tip_over}")
            print(f"First contact leg: {landing.first_contact_leg}")
            print(f"Contact legs: {list(landing.contact_leg_indices)}")
            if landing.foot_heights is not None:
                heights = ", ".join(
                    f"{float(height):.4f}" for height in landing.foot_heights
                )
                print(f"Foot clearances at contact (m): [{heights}]")
            if landing.foot_impact_velocities is not None:
                speeds = ", ".join(
                    f"{float(speed):.3f}" for speed in landing.foot_impact_velocities
                )
                print(f"Foot impact speeds (m/s): [{speeds}]")
            print(f"Engine on at contact: {landing.engine_on_at_touchdown}")
            print(
                "Propellant remaining: "
                f"{self._format_optional(landing.propellant_remaining, suffix=' kg')}"
            )

        print("\nLanding Criteria Checks\n")
        for name, passed in landing.criteria_results.items():
            limit = getattr(landing.criteria, f"max_{name}")
            margin = landing.criteria_margins[name]
            print(
                f"{name}: pass={passed} | limit={limit:.3f} | "
                f"margin={self._format_optional(margin)}"
            )

    def all(self):
        """Print all available landing information."""
        self.landing_summary()


_LandingPrints = LandingPrints
