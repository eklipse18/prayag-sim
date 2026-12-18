"""Throttle-dependent engine performance model.

The engine model maps a throttle command ``u`` (fraction of rated thrust,
between ``min_throttle`` and ``max_throttle``) to steady-state vacuum thrust,
mass flow rate and vacuum specific impulse.  Ambient pressure corrections use
the nozzle exit area.

This module is intentionally independent from RocketPy's legacy ``Motor``
classes.  A :class:`~rocketpy.motors.throttleable_motor.ThrottleableMotor` owns
an :class:`EngineModel` and consumes it through a time-addressable
:class:`~rocketpy.motors.throttle_profile.ThrottleProfile`.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

G0 = 9.80665


def _as_float_array(values, name):
    """Return a one-dimensional, finite float array."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence.")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


class EngineModel:
    """Steady-state throttle map for a single restartable engine.

    Parameters
    ----------
    throttle_points : sequence of float
        Ascending throttle commands at which the maps were measured or
        estimated.  Values are fractions of rated thrust (``1.0`` = 100 %).
    vacuum_thrust : sequence of float
        Vacuum thrust in newtons at each throttle point.
    mass_flow_rate : sequence of float
        Propellant mass flow rate in kg/s at each throttle point.
    exit_area : float
        Nozzle exit area in m², used for ambient-pressure correction.
    min_throttle, max_throttle : float
        Allowed throttle command range.  Requests outside this range (or
        outside the tabulated points) raise ``ValueError``.
    ignition_delay_s, shutdown_delay_s : float, optional
        Fixed delays between an ignition/cut-off command and the engine
        producing/stopping thrust.  Defaults to 0.
    reference_pressure : float, optional
        Ambient pressure in Pa at which the thrust map was measured.  Kept
        for provenance; ``vacuum_thrust`` is already pressure-corrected.
    name : str, optional
        Human-readable engine name.
    metadata : dict, optional
        Extra provenance data stored with the model and serialized as-is.
    """

    def __init__(
        self,
        throttle_points,
        vacuum_thrust,
        mass_flow_rate,
        exit_area,
        min_throttle,
        max_throttle,
        ignition_delay_s=0.0,
        shutdown_delay_s=0.0,
        reference_pressure=None,
        name="Engine",
        metadata=None,
    ):
        throttle = _as_float_array(throttle_points, "throttle_points")
        thrust = _as_float_array(vacuum_thrust, "vacuum_thrust")
        mdot = _as_float_array(mass_flow_rate, "mass_flow_rate")
        if not (throttle.size == thrust.size == mdot.size):
            raise ValueError(
                "throttle_points, vacuum_thrust and mass_flow_rate must have "
                "the same length."
            )
        if throttle.size < 2:
            raise ValueError("At least two throttle points are required.")
        if np.any(np.diff(throttle) <= 0):
            raise ValueError("throttle_points must be strictly increasing.")
        if np.any(thrust < 0):
            raise ValueError("vacuum_thrust must be non-negative.")
        if np.any(mdot <= 0):
            raise ValueError("mass_flow_rate must be positive.")

        min_throttle = float(min_throttle)
        max_throttle = float(max_throttle)
        if not (0.0 < min_throttle < max_throttle <= 1.0):
            raise ValueError(
                "Throttle bounds must satisfy 0 < min_throttle < max_throttle <= 1."
            )
        if min_throttle < throttle[0] - 1e-12 or max_throttle > throttle[-1] + 1e-12:
            raise ValueError(
                "Allowed throttle range must lie inside the fitted throttle points."
            )
        if float(exit_area) < 0:
            raise ValueError("exit_area must be non-negative.")
        if float(ignition_delay_s) < 0 or float(shutdown_delay_s) < 0:
            raise ValueError("Ignition and shutdown delays must be non-negative.")

        self.name = str(name)
        self.throttle_points = throttle
        self.vacuum_thrust_values = thrust
        self.mass_flow_values = mdot
        self.exit_area = float(exit_area)
        self.min_throttle = min_throttle
        self.max_throttle = max_throttle
        self.ignition_delay_s = float(ignition_delay_s)
        self.shutdown_delay_s = float(shutdown_delay_s)
        self.reference_pressure = (
            None if reference_pressure is None else float(reference_pressure)
        )
        self.metadata = dict(metadata or {})

    @property
    def isp_vacuum_values(self):
        """Vacuum specific impulse at each throttle point, in seconds."""
        return self.vacuum_thrust_values / (G0 * self.mass_flow_values)

    @property
    def min_vacuum_thrust(self):
        """Vacuum thrust at the minimum allowed throttle, in newtons."""
        return float(self.vacuum_thrust(self.min_throttle))

    @property
    def max_vacuum_thrust(self):
        """Vacuum thrust at the maximum allowed throttle, in newtons."""
        return float(self.vacuum_thrust(self.max_throttle))

    def _validate_throttle(self, throttle):
        """Validate that ``throttle`` is a scalar inside the fitted range."""
        u = float(throttle)
        if not np.isfinite(u):
            raise ValueError(f"Throttle must be finite, got {throttle!r}.")
        if u < self.min_throttle - 1e-12 or u > self.max_throttle + 1e-12:
            raise ValueError(
                f"Throttle {u:g} is outside the allowed range "
                f"[{self.min_throttle:g}, {self.max_throttle:g}]."
            )
        return min(max(u, self.min_throttle), self.max_throttle)

    def vacuum_thrust(self, throttle):
        """Vacuum thrust in N at ``throttle``."""
        u = self._validate_throttle(throttle)
        return float(np.interp(u, self.throttle_points, self.vacuum_thrust_values))

    def mass_flow_rate(self, throttle):
        """Propellant mass flow rate in kg/s at ``throttle``."""
        u = self._validate_throttle(throttle)
        return float(np.interp(u, self.throttle_points, self.mass_flow_values))

    def isp_vacuum(self, throttle):
        """Vacuum specific impulse in s at ``throttle``."""
        u = self._validate_throttle(throttle)
        f_vac = self.vacuum_thrust(u)
        mdot = self.mass_flow_rate(u)
        return f_vac / (G0 * mdot)

    def thrust(self, throttle, ambient_pressure=0.0):
        """Net thrust in N at ``throttle`` and local ambient pressure.

        The exit-pressure correction is ``F = max(F_vac - p_amb * A_e, 0)``.
        Flow separation is not modelled; a negative corrected thrust is
        clamped to zero.
        """
        f_vac = self.vacuum_thrust(throttle)
        pressure = float(ambient_pressure)
        if pressure < 0:
            raise ValueError("ambient_pressure must be non-negative.")
        return max(f_vac - pressure * self.exit_area, 0.0)

    def to_dict(self):
        """Return a JSON-serializable representation of the model."""
        return {
            "schema": "prayag.engine_model/1",
            "name": self.name,
            "throttle_points": self.throttle_points.tolist(),
            "vacuum_thrust_N": self.vacuum_thrust_values.tolist(),
            "mass_flow_rate_kg_s": self.mass_flow_values.tolist(),
            "exit_area_m2": self.exit_area,
            "min_throttle": self.min_throttle,
            "max_throttle": self.max_throttle,
            "ignition_delay_s": self.ignition_delay_s,
            "shutdown_delay_s": self.shutdown_delay_s,
            "reference_pressure_Pa": self.reference_pressure,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data):
        """Build an :class:`EngineModel` from :meth:`to_dict` output."""
        return cls(
            throttle_points=data["throttle_points"],
            vacuum_thrust=data["vacuum_thrust_N"],
            mass_flow_rate=data["mass_flow_rate_kg_s"],
            exit_area=data["exit_area_m2"],
            min_throttle=data["min_throttle"],
            max_throttle=data["max_throttle"],
            ignition_delay_s=data.get("ignition_delay_s", 0.0),
            shutdown_delay_s=data.get("shutdown_delay_s", 0.0),
            reference_pressure=data.get("reference_pressure_Pa"),
            name=data.get("name", "Engine"),
            metadata=data.get("metadata"),
        )

    def to_json(self, path):
        """Write the model to a JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)
            file.write("\n")
        return path

    @classmethod
    def from_json(cls, path):
        """Load an :class:`EngineModel` from a JSON file."""
        with open(path, "r", encoding="utf-8") as file:
            return cls.from_dict(json.load(file))

    @classmethod
    def from_hotfire(
        cls,
        csv_path,
        exit_area,
        min_throttle,
        max_throttle,
        ignition_delay_s=0.0,
        shutdown_delay_s=0.0,
        reference_pressure=None,
        isp_vacuum=None,
        steady_fraction=0.5,
        steady_window_s=None,
        min_window_samples=3,
        name="Engine",
    ):
        """Fit an engine model from a steady-throttle hot-fire sweep CSV.

        The CSV must contain ``time_s``, ``command_on``, ``throttle_cmd`` and
        ``thrust_N``.  Mass flow may come from ``mdot_kg_s`` or from
        ``propellant_mass_kg`` (negative tank slope), otherwise an
        ``isp_vacuum`` map/callable is required and the derived flow is
        flagged as estimated.

        Returns
        -------
        (EngineModel, dict)
            The fitted model and a fit report dictionary.
        """
        model, report = fit_engine_model_from_csv(
            csv_path,
            exit_area=exit_area,
            min_throttle=min_throttle,
            max_throttle=max_throttle,
            ignition_delay_s=ignition_delay_s,
            shutdown_delay_s=shutdown_delay_s,
            reference_pressure=reference_pressure,
            isp_vacuum=isp_vacuum,
            steady_fraction=steady_fraction,
            steady_window_s=steady_window_s,
            min_window_samples=min_window_samples,
            engine_class=cls,
            name=name,
        )
        return model, report


def _parse_bool(value):
    """Parse common CSV boolean spellings."""
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"Cannot parse boolean value {value!r}.")


def _read_hotfire_csv(csv_path):
    """Read a hot-fire CSV into a dictionary of column arrays."""
    path = Path(csv_path)
    with open(path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"Hot-fire CSV {path} is empty.")
        columns = {name.strip(): [] for name in reader.fieldnames}
        for row in reader:
            for key, value in row.items():
                columns[key.strip()].append(value)
    required = {"time_s", "command_on", "throttle_cmd", "thrust_N"}
    missing = required - columns.keys()
    if missing:
        raise ValueError(
            f"Hot-fire CSV {path} is missing required columns: "
            f"{', '.join(sorted(missing))}."
        )
    data = {
        "time_s": np.asarray([float(v) for v in columns["time_s"]], dtype=float),
        "command_on": np.asarray(
            [_parse_bool(v) for v in columns["command_on"]], dtype=bool
        ),
        "throttle_cmd": np.asarray(
            [float(v) for v in columns["throttle_cmd"]], dtype=float
        ),
        "thrust_N": np.asarray([float(v) for v in columns["thrust_N"]], dtype=float),
    }
    for optional in (
        "mdot_kg_s",
        "propellant_mass_kg",
        "ambient_pressure_Pa",
        "chamber_pressure_Pa",
        "tank_pressure_Pa",
    ):
        if optional in columns and columns[optional]:
            data[optional] = np.asarray(
                [float(v) for v in columns[optional]], dtype=float
            )
    if data["time_s"].size == 0:
        raise ValueError(f"Hot-fire CSV {path} has no data rows.")
    if np.any(np.diff(data["time_s"]) <= 0):
        raise ValueError("Hot-fire time_s must be strictly increasing.")
    for key in ("time_s", "thrust_N", "throttle_cmd"):
        if not np.all(np.isfinite(data[key])):
            raise ValueError(f"Hot-fire column {key} contains non-finite values.")
    return data, path


def _segment_on_dwells(data):
    """Yield contiguous on-dwells at a constant throttle command."""
    n = len(data["time_s"])
    start = None
    throttle = None
    for i in range(n):
        on = bool(data["command_on"][i])
        u = float(data["throttle_cmd"][i])
        same = start is not None and on and abs(u - throttle) <= 1e-9
        if same:
            continue
        if start is not None:
            yield start, i, throttle
        if on and u > 0:
            start, throttle = i, u
        else:
            start, throttle = None, None
    if start is not None:
        yield start, n, throttle


def _isp_to_flow(isp_vacuum, throttle):
    """Evaluate a supplied Isp map/callable at ``throttle``."""
    if callable(isp_vacuum):
        return float(isp_vacuum(throttle))
    if isinstance(isp_vacuum, dict):
        return float(isp_vacuum[throttle])
    points = np.asarray(isp_vacuum, dtype=float)
    if points.ndim == 2:
        return float(np.interp(throttle, points[:, 0], points[:, 1]))
    raise ValueError(
        "isp_vacuum must be a callable, a {throttle: isp} dict, or an "
        "(n, 2) array of throttle and Isp points."
    )


def fit_engine_model_from_csv(
    csv_path,
    exit_area,
    min_throttle,
    max_throttle,
    ignition_delay_s=0.0,
    shutdown_delay_s=0.0,
    reference_pressure=None,
    isp_vacuum=None,
    steady_fraction=0.5,
    steady_window_s=None,
    min_window_samples=3,
    engine_class=EngineModel,
    name="Engine",
):
    """Fit a piecewise-linear throttle map from hot-fire sweep data.

    Only steady windows at the end of each constant-throttle dwell are used.
    Repeated dwells at the same throttle are averaged.  The report records
    per-point sample counts, spread and whether mass flow was measured or
    estimated.
    """
    data, path = _read_hotfire_csv(csv_path)
    if "ambient_pressure_Pa" in data:
        ambient_values = data["ambient_pressure_Pa"]
        if not np.all(np.isfinite(ambient_values)) or np.any(ambient_values < 0):
            raise ValueError("ambient_pressure_Pa must be finite and non-negative.")
        derived_pressure = float(np.mean(ambient_values))
    else:
        derived_pressure = None
    p_test = (
        float(reference_pressure)
        if reference_pressure is not None
        else derived_pressure
    )
    if p_test is None:
        raise ValueError(
            "Test ambient pressure is required: provide reference_pressure or "
            "an ambient_pressure_Pa column."
        )
    if p_test < 0:
        raise ValueError("reference_pressure must be non-negative.")
    if not (0 < steady_fraction <= 1):
        raise ValueError("steady_fraction must be in (0, 1].")

    observations = []
    segments = []
    for start, stop, throttle in _segment_on_dwells(data):
        t = data["time_s"][start:stop]
        duration = t[-1] - t[0] if t.size > 1 else 0.0
        if steady_window_s is not None:
            window = float(steady_window_s)
        else:
            window = duration * steady_fraction
        if window <= 0:
            continue
        window_start = t[-1] - window
        mask = t >= window_start - 1e-12
        count = int(np.sum(mask))
        if count < min_window_samples:
            segments.append(
                {
                    "start_time_s": float(t[0]),
                    "end_time_s": float(t[-1]),
                    "throttle": float(throttle),
                    "used": False,
                    "reason": f"only {count} steady-window samples",
                }
            )
            continue
        thrust_window = data["thrust_N"][start:stop][mask]
        mean_thrust = float(np.mean(thrust_window))
        std_thrust = float(np.std(thrust_window, ddof=1)) if count > 1 else 0.0
        f_vac = mean_thrust + p_test * float(exit_area)
        mdot = None
        mdot_source = None
        if "mdot_kg_s" in data:
            mdot_window = data["mdot_kg_s"][start:stop][mask]
            mdot = float(np.mean(mdot_window))
            mdot_source = "measured"
        elif "propellant_mass_kg" in data:
            mass_window = data["propellant_mass_kg"][start:stop][mask]
            if count >= 2 and np.ptp(t[mask]) > 0:
                slope = np.polyfit(t[mask], mass_window, 1)[0]
                mdot = float(-slope)
                mdot_source = "measured_from_tank_slope"
        if mdot is None:
            if isp_vacuum is None:
                raise ValueError(
                    "No measured mass flow available. Provide mdot_kg_s, "
                    "propellant_mass_kg, or isp_vacuum to estimate mdot."
                )
            isp = _isp_to_flow(isp_vacuum, throttle)
            if not np.isfinite(isp) or isp <= 0:
                raise ValueError(f"Invalid Isp value {isp!r} at throttle {throttle}.")
            mdot = f_vac / (G0 * isp)
            mdot_source = "estimated_from_isp"
        if not np.isfinite(mdot) or mdot <= 0:
            raise ValueError(
                f"Mass flow fit at throttle {throttle} is not positive: {mdot!r}."
            )
        observation = {
            "throttle": float(throttle),
            "time_s": float(np.mean(t[mask])),
            "thrust_ambient_mean_N": mean_thrust,
            "thrust_ambient_std_N": std_thrust,
            "vacuum_thrust_N": f_vac,
            "mass_flow_rate_kg_s": mdot,
            "mdot_source": mdot_source,
            "samples": count,
            "window_s": [float(t[mask][0]), float(t[mask][-1])],
        }
        observations.append(observation)
        segments.append(
            {
                "start_time_s": float(t[0]),
                "end_time_s": float(t[-1]),
                "throttle": float(throttle),
                "used": True,
                "steady_samples": count,
            }
        )

    if not observations:
        raise ValueError("No usable steady-state throttle dwells were found.")

    # Average repeated dwells at the same commanded throttle.
    grouped = {}
    for obs in observations:
        key = round(obs["throttle"], 9)
        grouped.setdefault(key, []).append(obs)
    points = []
    for key in sorted(grouped):
        group = grouped[key]
        points.append(
            {
                "throttle": float(np.mean([o["throttle"] for o in group])),
                "vacuum_thrust_N": float(
                    np.mean([o["vacuum_thrust_N"] for o in group])
                ),
                "mass_flow_rate_kg_s": float(
                    np.mean([o["mass_flow_rate_kg_s"] for o in group])
                ),
                "mdot_source": sorted({o["mdot_source"] for o in group}),
                "dwells": len(group),
                "samples": int(sum(o["samples"] for o in group)),
                "thrust_ambient_std_N": float(
                    np.sqrt(np.mean([o["thrust_ambient_std_N"] ** 2 for o in group]))
                ),
                "dwells_detail": group,
            }
        )
    if len(points) < 2:
        raise ValueError(
            "At least two distinct steady throttle points are required to fit "
            "an engine model."
        )
    for point in points:
        if (
            point["throttle"] < min_throttle - 1e-9
            or point["throttle"] > max_throttle + 1e-9
        ):
            raise ValueError(
                f"Measured throttle {point['throttle']} lies outside the allowed "
                f"range [{min_throttle}, {max_throttle}]."
            )
        point["vacuum_thrust_std_N"] = float(
            np.sqrt(
                np.mean(
                    [o["thrust_ambient_std_N"] ** 2 for o in point["dwells_detail"]]
                )
            )
        )

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source_files = [
        {
            "path": str(path),
            "sha256": digest,
            "role": "hotfire_throttle_sweep",
        }
    ]
    metadata = {
        "fit_method": "steady_window_piecewise_linear",
        "steady_fraction": steady_fraction,
        "steady_window_s": steady_window_s,
        "min_window_samples": min_window_samples,
        "source_files": source_files,
    }
    if isp_vacuum is not None:
        metadata["isp_vacuum_source"] = repr(isp_vacuum)
    model = engine_class(
        throttle_points=[p["throttle"] for p in points],
        vacuum_thrust=[p["vacuum_thrust_N"] for p in points],
        mass_flow_rate=[p["mass_flow_rate_kg_s"] for p in points],
        exit_area=exit_area,
        min_throttle=min_throttle,
        max_throttle=max_throttle,
        ignition_delay_s=ignition_delay_s,
        shutdown_delay_s=shutdown_delay_s,
        reference_pressure=p_test,
        name=name,
        metadata=metadata,
    )
    points_out = [
        {
            "throttle": p["throttle"],
            "vacuum_thrust_N": p["vacuum_thrust_N"],
            "vacuum_thrust_std_N": p["vacuum_thrust_std_N"],
            "mass_flow_rate_kg_s": p["mass_flow_rate_kg_s"],
            "mdot_source": p["mdot_source"],
            "isp_vacuum_s": p["vacuum_thrust_N"] / (G0 * p["mass_flow_rate_kg_s"]),
            "dwells": p["dwells"],
            "samples": p["samples"],
        }
        for p in points
    ]
    report = {
        "engine": name,
        "exit_area_m2": float(exit_area),
        "reference_pressure_Pa": p_test,
        "min_throttle": float(min_throttle),
        "max_throttle": float(max_throttle),
        "ignition_delay_s": float(ignition_delay_s),
        "shutdown_delay_s": float(shutdown_delay_s),
        "steady_fraction": float(steady_fraction),
        "steady_window_s": (
            None if steady_window_s is None else float(steady_window_s)
        ),
        "min_window_samples": int(min_window_samples),
        "source_csv": str(path),
        "source_sha256": digest,
        "points": points_out,
        "ignored_segments": [s for s in segments if not s["used"]],
        "map": model.to_dict(),
    }
    return model, report
