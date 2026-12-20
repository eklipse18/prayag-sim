"""Discrete actuator model with limits, slew rate, first-order lag, and quantization."""

from __future__ import annotations

import math


def _as_finite(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number, got {value!r}.") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return number


class Actuator:
    """Rate-, lag- and limit-limited scalar actuator advanced at control ticks.

    Each call to :meth:`step` applies, in order:

    1. saturation of the commanded target to ``limits``;
    2. quantization of the saturated target to the nearest multiple of
       ``quantization`` (then saturation again);
    3. an exact zero-order-hold first-order lag,
       ``x <- x + (target - x) * (1 - exp(-dt / tau))`` when ``tau > 0``
       (``tau == 0`` snaps to the target);
    4. a hard slew-rate clamp on the output change,
       ``|x_new - x_old| <= max_rate * dt``;
    5. a final saturation to ``limits``.

    Parameters
    ----------
    limits : tuple of float or None, optional
        ``(minimum, maximum)`` output bounds.  ``None`` means unbounded.
        Default is ``(0.0, 1.0)``.
    max_rate : float or None, optional
        Maximum absolute output rate of change in units per second.  ``None``
        disables rate limiting.  Default is ``None``.
    tau : float, optional
        First-order lag time constant in seconds.  ``0`` disables the lag.
        Default is ``0.0``.
    quantization : float or None, optional
        Optional quantization step applied to the target.  Default is ``None``.
    initial_value : float or None, optional
        Initial achieved value (and initial command).  Defaults to the lower
        limit when finite, otherwise ``0.0``.
    name : str, optional
        Human-readable actuator name.
    """

    def __init__(
        self,
        limits=(0.0, 1.0),
        max_rate=None,
        tau=0.0,
        quantization=None,
        initial_value=None,
        name="Actuator",
    ):
        if limits is None:
            self.limits = None
        else:
            try:
                low, high = limits
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "limits must be a (minimum, maximum) pair or None."
                ) from error
            low = _as_finite(low, "limits minimum")
            high = _as_finite(high, "limits maximum")
            if low > high:
                raise ValueError(
                    f"limits minimum ({low}) must not exceed maximum ({high})."
                )
            self.limits = (low, high)

        if max_rate is not None:
            max_rate = _as_finite(max_rate, "max_rate")
            if max_rate <= 0:
                raise ValueError("max_rate must be positive.")
        self.max_rate = max_rate

        tau = _as_finite(tau, "tau")
        if tau < 0:
            raise ValueError("tau must be non-negative.")
        self.tau = tau

        if quantization is not None:
            quantization = _as_finite(quantization, "quantization")
            if quantization <= 0:
                raise ValueError("quantization must be positive.")
        self.quantization = quantization

        self.name = str(name)

        if initial_value is None:
            if self.limits is not None and self.limits[0] > 0:
                initial_value = self.limits[0]
            else:
                initial_value = 0.0
        initial_value = _as_finite(initial_value, "initial_value")
        initial_value = self._prepare(initial_value)
        self.initial_value = initial_value
        self._value = initial_value
        self._command = initial_value

    def _saturate(self, value):
        if self.limits is None:
            return value
        low, high = self.limits
        return min(max(value, low), high)

    def _quantize(self, value):
        if self.quantization is None:
            return value
        step = self.quantization
        units = math.floor(abs(value) / step + 0.5)
        quantized = math.copysign(units * step, value)
        return self._saturate(quantized)

    def _prepare(self, value):
        """Saturate then quantize a commanded/reset target."""
        return self._quantize(self._saturate(value))

    @property
    def value(self):
        """Current achieved actuator output."""
        return self._value

    @property
    def command(self):
        """Last commanded target value."""
        return self._command

    def step(self, command, dt=None):
        """Advance the actuator by ``dt`` seconds toward ``command``.

        Parameters
        ----------
        command : float
            Commanded target value.
        dt : float, optional
            Time since the previous step in seconds.  Defaults to ``0.0``.

        Returns
        -------
        float
            Achieved actuator output after the step.
        """
        command = _as_finite(command, "command")
        if dt is None:
            dt = 0.0
        dt = _as_finite(dt, "dt")
        if dt < 0:
            raise ValueError("dt must be non-negative.")

        previous = self._value
        target = self._prepare(command)

        if self.tau == 0:
            value = target
        elif dt == 0:
            value = previous
        else:
            alpha = -math.expm1(-dt / self.tau)
            value = previous + (target - previous) * alpha

        if self.max_rate is not None:
            max_delta = self.max_rate * dt
            delta = value - previous
            if delta > max_delta:
                value = previous + max_delta
            elif delta < -max_delta:
                value = previous - max_delta

        self._value = self._saturate(value)
        self._command = command
        return self._value

    def reset(self, value=None):
        """Reset the achieved value and command to ``value``.

        Parameters
        ----------
        value : float, optional
            New state.  Defaults to the actuator's ``initial_value``.

        Returns
        -------
        float
            The reset actuator output.
        """
        if value is None:
            value = self.initial_value
        else:
            value = self._prepare(_as_finite(value, "value"))
        self._value = value
        self._command = value
        return self._value

    def copy(self):
        """Return a fresh actuator with the same configuration and initial state."""
        return Actuator(
            limits=self.limits,
            max_rate=self.max_rate,
            tau=self.tau,
            quantization=self.quantization,
            initial_value=self.initial_value,
            name=self.name,
        )

    def __repr__(self):
        return (
            f"<Actuator(name={self.name!r}, limits={self.limits}, "
            f"max_rate={self.max_rate}, tau={self.tau}, "
            f"quantization={self.quantization})>"
        )
