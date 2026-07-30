from __future__ import annotations

import numpy as np

from . import BaseController


# Defaults reproduce your best tuned PID.
# The additional preview/feedforward terms begin at zero.
DEFAULT_PARAMS = np.array([
    +0.159579805,
    +0.156163466,
    -0.034060198,
    +1.000000000,
    +0.514961519,
    -0.714003210,
    +0.205415272,
    +0.040818651,
    -0.002265391,
    +0.361588009,
    +0.005788637,
    +0.019757083,
    -0.048902126,
    +0.015916615,
    -0.168787478,
], dtype=np.float64)


class Controller(BaseController):
    """
    Online preview/feedforward controller with closed-loop PID feedback.
    """

    def __init__(self, params=None):
        if params is None:
            params = DEFAULT_PARAMS

        self.params = np.asarray(params, dtype=np.float64)

        if self.params.shape != DEFAULT_PARAMS.shape:
            raise ValueError(
                f"Expected {DEFAULT_PARAMS.size} parameters, "
                f"received {self.params.size}."
            )

        self.error_integral = 0.0
        self.previous_error = 0.0
        self.previous_action = 0.0

    @staticmethod
    def sample_future(values, index: int, fallback: float) -> float:
        """
        Safely access future_plan near the end of a segment.
        """

        if len(values) == 0:
            return float(fallback)

        index = min(max(index, 0), len(values) - 1)
        return float(values[index])

    def update(
        self,
        target_lataccel,
        current_lataccel,
        state,
        future_plan,
    ):
        (
            kp,
            ki,
            kd,
            integral_retention,
            target_ff,
            roll_ff,
            preview_02_gain,
            preview_05_gain,
            preview_10_gain,
            preview_mean_gain,
            roll_preview_gain,
            speed_target_gain,
            speed_error_gain,
            accel_target_gain,
            previous_action_gain,
        ) = self.params

        target = float(target_lataccel)
        current = float(current_lataccel)

        error = target - current

        self.error_integral = (
            integral_retention * self.error_integral
            + error
        )

        error_derivative = error - self.previous_error
        self.previous_error = error

        # future_plan index 0 is 0.1 seconds ahead at 10 Hz.
        target_02 = self.sample_future(
            future_plan.lataccel,
            1,
            target,
        )
        target_05 = self.sample_future(
            future_plan.lataccel,
            4,
            target,
        )
        target_10 = self.sample_future(
            future_plan.lataccel,
            9,
            target,
        )

        available_preview = min(5, len(future_plan.lataccel))

        if available_preview > 0:
            target_mean = float(
                np.mean(future_plan.lataccel[:available_preview])
            )
        else:
            target_mean = target

        roll = float(state.roll_lataccel)
        roll_05 = self.sample_future(
            future_plan.roll_lataccel,
            4,
            roll,
        )

        speed = float(state.v_ego)
        longitudinal_acceleration = float(state.a_ego)

        # Dimensionless scaling around a representative highway speed.
        speed_normalized = np.clip(
            (speed - 25.0) / 15.0,
            -1.5,
            1.5,
        )

        action = (
            kp * error
            + ki * self.error_integral
            + kd * error_derivative

            + target_ff * target
            + roll_ff * roll

            + preview_02_gain * (target_02 - target)
            + preview_05_gain * (target_05 - target)
            + preview_10_gain * (target_10 - target)
            + preview_mean_gain * (target_mean - target)

            + roll_preview_gain * (roll_05 - roll)

            + speed_target_gain * target * speed_normalized
            + speed_error_gain * error * speed_normalized
            + accel_target_gain * longitudinal_acceleration * target

            + previous_action_gain * self.previous_action
        )

        # Store the command that the simulator will actually receive.
        self.previous_action = float(np.clip(action, -2.0, 2.0))

        return float(action)