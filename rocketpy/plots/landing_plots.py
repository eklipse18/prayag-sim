"""Plots for touchdown and final-approach analysis.

The :class:`LandingPlots` helper is attached to every :class:`Flight` as
``flight.plots.landing`` and can also be instantiated directly from a flight.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from ..simulation.landing import (
    _com_z_body,
    convex_hull_2d,
    foot_geometry,
    rotation_matrix,
)
from .plot_helpers import show_or_save_plot


class LandingPlots:
    """Landing-focused plots for a :class:`rocketpy.Flight`.

    Parameters
    ----------
    flight : Flight
        Simulated flight.  The flight may or may not carry landing gear; plots
        that require a touchdown or a specific output raise a clear error when
        the underlying data is unavailable.
    """

    def __init__(self, flight):
        self.flight = flight

    def _contact_time(self):
        landing = getattr(self.flight, "landing", None)
        if landing is None:
            return None
        if landing.touchdown_time is not None:
            return float(landing.touchdown_time)
        if landing.body_impact_time is not None:
            return float(landing.body_impact_time)
        return None

    def _ground_altitude(self):
        landing = getattr(self.flight, "landing", None)
        pad = getattr(landing, "pad", None)
        height = 0.0 if pad is None else float(pad.height)
        return float(self.flight.env.elevation) + height

    def _flight_times(self, *, window=None, end_time=None):
        if end_time is None:
            end_time = self._contact_time()
        if end_time is None:
            end_time = float(self.flight.t_final)
        start_time = float(self.flight.time[0])
        if window is not None:
            window = float(window)
            if not math.isfinite(window) or window <= 0.0:
                raise ValueError("window must be a finite positive number.")
            start_time = max(start_time, end_time - window)
        if end_time <= start_time:
            return np.asarray([end_time], dtype=float)
        return np.linspace(start_time, end_time, 400)

    @staticmethod
    def _mark_contact(times, contact_time):
        if contact_time is not None and times[0] <= contact_time <= times[-1]:
            plt.axvline(
                contact_time,
                color="red",
                linestyle="--",
                linewidth=1.0,
                label="Contact",
            )

    def final_approach(self, *, filename=None, window=None):
        """Plot altitude above the landing surface and approach velocities.

        Parameters
        ----------
        filename : str | None, optional
            Path to save the figure to.  If None, the plot is shown.
        window : float | None, optional
            Length in seconds of the final approach window ending at contact
            (or at ``t_final`` when no contact occurred).  Default None uses
            the full flight.

        Returns
        -------
        None
        """
        times = self._flight_times(window=window)
        ground = self._ground_altitude()
        altitude = np.asarray(self.flight.z(times), dtype=float) - ground
        vz = np.asarray(self.flight.vz(times), dtype=float)
        vx = np.asarray(self.flight.vx(times), dtype=float)
        vy = np.asarray(self.flight.vy(times), dtype=float)
        lateral_speed = np.hypot(vx, vy)
        contact_time = self._contact_time()

        plt.figure(figsize=(10, 7))
        ax1 = plt.subplot(211)
        ax1.plot(times, altitude, color="C0", label="Altitude above surface")
        ax1.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
        self._mark_contact(times, contact_time)
        ax1.set_ylabel("Altitude above surface (m)")
        ax1.set_title("Final Approach")
        ax1.grid(True)
        ax1.legend()

        ax2 = plt.subplot(212, sharex=ax1)
        ax2.plot(times, vz, color="C1", label="Vertical velocity $v_z$")
        ax2.plot(
            times,
            lateral_speed,
            color="C2",
            label="Lateral speed $\\sqrt{v_x^2 + v_y^2}$",
        )
        ax2.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
        self._mark_contact(times, contact_time)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Velocity (m/s)")
        ax2.grid(True)
        ax2.legend()

        plt.tight_layout()
        show_or_save_plot(filename)

    def throttle(self, *, filename=None):
        """Plot achieved (and, if present, commanded) throttle versus time.

        Returns
        -------
        None
        """
        if not getattr(self.flight, "_is_throttleable", False):
            raise ValueError(
                "Throttle plots require a flight using a ThrottleableMotor."
            )
        if self.flight.propulsion_source is None:
            raise ValueError("No propulsion source is available for plotting.")
        times = np.asarray(self.flight._profile_output_times, dtype=float)
        achieved = np.asarray(
            [self.flight.propulsion_source.throttle_at(time) for time in times],
            dtype=float,
        )
        plt.figure(figsize=(10, 5))
        plt.plot(times, achieved, color="C0", label="Achieved throttle")
        if self.flight.controls is not None:
            control_times = np.asarray(self.flight._control_output_times, dtype=float)
            commanded = np.asarray(
                [
                    self.flight.controls.command_at(time)["throttle"]
                    for time in control_times
                ],
                dtype=float,
            )
            plt.plot(
                control_times,
                commanded,
                color="C1",
                linestyle="--",
                label="Commanded throttle",
            )
        self._mark_contact(times, self._contact_time())
        plt.xlabel("Time (s)")
        plt.ylabel("Throttle (-)")
        plt.title("Throttle History")
        plt.grid(True)
        plt.legend()
        show_or_save_plot(filename)

    def gimbal(self, *, filename=None):
        """Plot achieved (and commanded) gimbal deflections versus time.

        Returns
        -------
        None
        """
        if self.flight.controls is None:
            raise ValueError(
                "Gimbal plots require a flight using an attached Controller."
            )
        times = np.asarray(self.flight._control_output_times, dtype=float)
        achieved_x = np.asarray(
            [self.flight.controls.achieved_at(time)["gimbal_x"] for time in times],
            dtype=float,
        )
        achieved_y = np.asarray(
            [self.flight.controls.achieved_at(time)["gimbal_y"] for time in times],
            dtype=float,
        )
        commanded_x = np.asarray(
            [self.flight.controls.command_at(time)["gimbal_x"] for time in times],
            dtype=float,
        )
        commanded_y = np.asarray(
            [self.flight.controls.command_at(time)["gimbal_y"] for time in times],
            dtype=float,
        )
        plt.figure(figsize=(10, 5))
        plt.plot(times, achieved_x, color="C0", label="Achieved gimbal x")
        plt.plot(times, achieved_y, color="C1", label="Achieved gimbal y")
        plt.plot(
            times,
            commanded_x,
            color="C0",
            linestyle="--",
            alpha=0.6,
            label="Commanded gimbal x",
        )
        plt.plot(
            times,
            commanded_y,
            color="C1",
            linestyle="--",
            alpha=0.6,
            label="Commanded gimbal y",
        )
        self._mark_contact(times, self._contact_time())
        plt.xlabel("Time (s)")
        plt.ylabel("Gimbal deflection (rad)")
        plt.title("Gimbal History")
        plt.grid(True)
        plt.legend()
        show_or_save_plot(filename)

    def support_polygon(self, *, filename=None):
        """Plot the projected foot support polygon at contact.

        The center of mass horizontal projection is shown at the origin and
        the pad center is marked at its relative horizontal location.

        Returns
        -------
        None
        """
        landing = getattr(self.flight, "landing", None)
        if landing is None or landing.outcome == "no_touchdown":
            raise ValueError("No landing contact is available for this flight.")
        state = landing.touchdown_state
        if state is None:
            state = landing.body_impact_state
        if state is None:
            raise ValueError("No contact state is available for this flight.")
        gear = getattr(self.flight, "_landing_gear", None)
        if gear is None:
            gear = getattr(self.flight.rocket, "landing_gear", None)
        if gear is None:
            raise ValueError("The flight has no LandingGear geometry.")
        rotation = rotation_matrix(state[6:10])
        source = self.flight.propulsion_source
        com_z = _com_z_body(self.flight.rocket, source, landing.event.time)
        rotated, _ = foot_geometry(gear, state, rotation, com_z)
        points = rotated[:, :2]
        hull = convex_hull_2d(points)

        plt.figure(figsize=(7, 7))
        ax = plt.gca()
        if len(hull) >= 3:
            closed = np.vstack([hull, hull[0]])
            ax.plot(closed[:, 0], closed[:, 1], color="C0", label="Support polygon")
        ax.scatter(points[:, 0], points[:, 1], color="C1", label="Foot points")
        for index, (x_val, y_val) in enumerate(points):
            ax.annotate(
                str(index), (x_val, y_val), xytext=(4, 4), textcoords="offset points"
            )
        ax.scatter(
            [0.0], [0.0], marker="+", s=120, color="black", label="CoM projection"
        )
        pad_dx = float(landing.pad.x) - float(state[0])
        pad_dy = float(landing.pad.y) - float(state[1])
        ax.scatter(
            [pad_dx],
            [pad_dy],
            marker="*",
            s=140,
            color="red",
            label="Pad centre",
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("Body projection x relative to CoM (m)")
        ax.set_ylabel("Body projection y relative to CoM (m)")
        ax.set_title("Landing Support Polygon")
        ax.grid(True)
        ax.legend()
        show_or_save_plot(filename)

    def all(self):
        """Generate all landing plots that apply to this flight."""
        self.final_approach()
        if getattr(self.flight, "_is_throttleable", False):
            self.throttle()
        if self.flight.controls is not None:
            self.gimbal()
        landing = getattr(self.flight, "landing", None)
        if landing is not None and landing.outcome != "no_touchdown":
            self.support_polygon()


_LandingPlots = LandingPlots
