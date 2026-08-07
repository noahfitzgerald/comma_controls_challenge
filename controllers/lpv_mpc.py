from __future__ import annotations

from pathlib import Path

import numpy as np

from . import BaseController


# TinyPhysics calls the controller for steps 20--99, but ignores the returned
# command until step 100. These calls are used to build measured-output history
# and a model-based estimate of the unavailable logged steering history.
IGNORED_CONTROLLER_CALLS = 80

HORIZON = 10
DT = 0.1

# Keep optimization inside the independently excited identification envelope.
STEER_MIN = -1.45
STEER_MAX = 1.45
MAX_ACTION_CHANGE = 0.08

# These reproduce the challenge's relative tracking and output-jerk weights.
TRACK_WEIGHT = 50.0
JERK_WEIGHT = 1.0

# Small actuator penalties regularize solutions without replacing output jerk.
ACTION_RATE_WEIGHT = 260.0
ACTION_WEIGHT = 0.01
HESSIAN_REGULARIZATION = 1e-7
PROJECTED_GRADIENT_ITERATIONS = 80

# Offset-free MPC disturbance observer. The innovation is the measured output
# minus the prior one-step model prediction. A deliberately low gain corrects
# persistent model bias without chasing TinyPhysics sampling noise.
DISTURBANCE_ALPHA = 0.025
MAX_DISTURBANCE = 0.12


EXPECTED_FEATURE_NAMES = (
    "y_lag1",
    "dy_lag1",
    "dy_lag2",
    "dy_lag3",
    "dy_lag4",
    "u_now",
    "u_lag1",
    "u_lag2",
    "u_lag3",
    "u_lag4",
    "u_lag5",
    "du_now",
    "du_lag1",
    "du_lag2",
    "du_lag3",
    "du_lag4",
    "roll_now",
    "delta_roll",
    "speed_normalized",
    "accel_normalized",
    "u_now_x_speed",
    "u_lag1_x_speed",
    "u_lag2_x_speed",
    "u_lag3_x_speed",
    "u_lag4_x_speed",
    "u_lag5_x_speed",
    "du_now_x_speed",
    "du_lag1_x_speed",
    "du_lag2_x_speed",
    "du_lag3_x_speed",
    "du_lag4_x_speed",
    "roll_x_speed",
    "y_x_speed",
    "u_now_x_accel",
)


_MODEL_CACHE: tuple[np.ndarray, float] | None = None


def load_model() -> tuple[np.ndarray, float]:
    global _MODEL_CACHE

    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    model_path = (
        Path(__file__).resolve().parents[1]
        / "excitation_lpv_arx_model.npz"
    )

    with np.load(model_path, allow_pickle=False) as archive:
        feature_names = tuple(
            str(value)
            for value in archive["feature_names"].tolist()
        )

        coefficients = np.asarray(
            archive["coefficients"],
            dtype=np.float64,
        )

        intercept = float(archive["intercept"])

    if feature_names != EXPECTED_FEATURE_NAMES:
        raise ValueError(
            "The LPV-ARX model feature order does not match the controller."
        )

    if coefficients.shape != (len(EXPECTED_FEATURE_NAMES),):
        raise ValueError(
            f"Expected {len(EXPECTED_FEATURE_NAMES)} coefficients, "
            f"got {coefficients.shape}."
        )

    if not np.all(np.isfinite(coefficients)) or not np.isfinite(intercept):
        raise ValueError("The LPV-ARX model contains non-finite values.")

    _MODEL_CACHE = coefficients, intercept
    return _MODEL_CACHE


class Controller(BaseController):
    """
    Standalone finite-horizon MPC using independently identified LPV-ARX
    dynamics. It does not import, blend with, or fall back to another scoring
    controller.
    """

    def __init__(self) -> None:
        self.coefficients, self.intercept = load_model()

        self.call_count = 0

        # Most recent sample first.
        self.y_history: list[float] = []
        self.action_history: list[float] = []

        self.previous_roll = 0.0
        self.has_previous_roll = False

        self.previous_plan: np.ndarray | None = None

        self.disturbance_estimate = 0.0
        self.pending_prediction: float | None = None

        self.difference_matrix = np.eye(
            HORIZON,
            dtype=np.float64,
        )

        self.difference_matrix[
            np.arange(1, HORIZON),
            np.arange(0, HORIZON - 1),
        ] = -1.0

        self.cumulative_sum_matrix = np.tril(
            np.ones((HORIZON, HORIZON), dtype=np.float64)
        )

    @staticmethod
    def normalize_speed(speed: float) -> float:
        return float(np.clip(
            (speed - 25.0) / 15.0,
            -1.5,
            1.5,
        ))

    @staticmethod
    def normalize_acceleration(acceleration: float) -> float:
        return float(np.clip(
            acceleration / 3.0,
            -2.0,
            2.0,
        ))

    @staticmethod
    def sample_future(values, index: int, fallback: float) -> float:
        if len(values) == 0:
            return float(fallback)

        index = min(max(index, 0), len(values) - 1)
        return float(values[index])

    def build_horizon_values(
        self,
        current: float,
        future_values,
    ) -> np.ndarray:
        values = np.empty(HORIZON, dtype=np.float64)
        values[0] = float(current)

        fallback = float(current)

        for index in range(1, HORIZON):
            values[index] = self.sample_future(
                future_values,
                index - 1,
                fallback,
            )

            fallback = values[index]

        return values

    def build_feature_vector(
        self,
        y_history: list[float],
        action: float,
        action_history: list[float],
        roll: float,
        previous_roll: float,
        speed: float,
        acceleration: float,
    ) -> np.ndarray:
        y1, y2, y3, y4, y5 = y_history
        u1, u2, u3, u4, u5 = action_history

        dy1 = y1 - y2
        dy2 = y2 - y3
        dy3 = y3 - y4
        dy4 = y4 - y5

        du0 = action - u1
        du1 = u1 - u2
        du2 = u2 - u3
        du3 = u3 - u4
        du4 = u4 - u5

        speed_normalized = self.normalize_speed(speed)
        acceleration_normalized = self.normalize_acceleration(
            acceleration
        )

        delta_roll = roll - previous_roll

        return np.asarray([
            y1,
            dy1,
            dy2,
            dy3,
            dy4,
            action,
            u1,
            u2,
            u3,
            u4,
            u5,
            du0,
            du1,
            du2,
            du3,
            du4,
            roll,
            delta_roll,
            speed_normalized,
            acceleration_normalized,
            action * speed_normalized,
            u1 * speed_normalized,
            u2 * speed_normalized,
            u3 * speed_normalized,
            u4 * speed_normalized,
            u5 * speed_normalized,
            du0 * speed_normalized,
            du1 * speed_normalized,
            du2 * speed_normalized,
            du3 * speed_normalized,
            du4 * speed_normalized,
            roll * speed_normalized,
            y1 * speed_normalized,
            action * acceleration_normalized,
        ], dtype=np.float64)

    def predict_next_lataccel(
        self,
        y_history: list[float],
        action: float,
        action_history: list[float],
        roll: float,
        previous_roll: float,
        speed: float,
        acceleration: float,
    ) -> float:
        features = self.build_feature_vector(
            y_history=y_history,
            action=action,
            action_history=action_history,
            roll=roll,
            previous_roll=previous_roll,
            speed=speed,
            acceleration=acceleration,
        )

        predicted_delta = float(
            self.intercept
            + features @ self.coefficients
            + self.disturbance_estimate
        )

        # Do not clip here: the affine map is used to construct the exact
        # quadratic prediction model. Steering and steering-rate constraints
        # keep optimization within the identified operating envelope.
        return y_history[0] + predicted_delta

    def rollout_prediction(
        self,
        actions: np.ndarray,
        y_history: list[float],
        action_history: list[float],
        rolls: np.ndarray,
        speeds: np.ndarray,
        accelerations: np.ndarray,
        previous_roll: float,
    ) -> np.ndarray:
        local_y_history = list(y_history)
        local_action_history = list(action_history)
        local_previous_roll = float(previous_roll)

        predictions = np.empty(HORIZON, dtype=np.float64)

        for index in range(HORIZON):
            prediction = self.predict_next_lataccel(
                y_history=local_y_history,
                action=float(actions[index]),
                action_history=local_action_history,
                roll=float(rolls[index]),
                previous_roll=local_previous_roll,
                speed=float(speeds[index]),
                acceleration=float(accelerations[index]),
            )

            predictions[index] = prediction

            local_y_history = [
                prediction,
                local_y_history[0],
                local_y_history[1],
                local_y_history[2],
                local_y_history[3],
            ]

            local_action_history = [
                float(actions[index]),
                local_action_history[0],
                local_action_history[1],
                local_action_history[2],
                local_action_history[3],
            ]

            local_previous_roll = float(rolls[index])

        return predictions

    def build_prediction_model(
        self,
        rolls: np.ndarray,
        speeds: np.ndarray,
        accelerations: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        zero_actions = np.zeros(HORIZON, dtype=np.float64)

        offset = self.rollout_prediction(
            actions=zero_actions,
            y_history=self.y_history,
            action_history=self.action_history,
            rolls=rolls,
            speeds=speeds,
            accelerations=accelerations,
            previous_roll=self.previous_roll,
        )

        action_map = np.empty(
            (HORIZON, HORIZON),
            dtype=np.float64,
        )

        for action_index in range(HORIZON):
            basis_actions = np.zeros(HORIZON, dtype=np.float64)
            basis_actions[action_index] = 1.0

            basis_prediction = self.rollout_prediction(
                actions=basis_actions,
                y_history=self.y_history,
                action_history=self.action_history,
                rolls=rolls,
                speeds=speeds,
                accelerations=accelerations,
                previous_roll=self.previous_roll,
            )

            action_map[:, action_index] = (
                basis_prediction - offset
            )

        return offset, action_map

    def project_action_changes(
        self,
        action_changes: np.ndarray,
        previous_action: float,
    ) -> np.ndarray:
        projected = np.empty(HORIZON, dtype=np.float64)
        last_action = float(previous_action)

        for index in range(HORIZON):
            change = float(np.clip(
                action_changes[index],
                -MAX_ACTION_CHANGE,
                MAX_ACTION_CHANGE,
            ))

            action = float(np.clip(
                last_action + change,
                STEER_MIN,
                STEER_MAX,
            ))

            projected[index] = action - last_action
            last_action = action

        return projected

    @staticmethod
    def quadratic_value(
        hessian: np.ndarray,
        linear_term: np.ndarray,
        values: np.ndarray,
    ) -> float:
        return float(
            0.5 * values @ hessian @ values
            + linear_term @ values
        )

    def solve_action_sequence(
        self,
        target: np.ndarray,
        current_lataccel: float,
        previous_action: float,
        prediction_offset: np.ndarray,
        action_map: np.ndarray,
    ) -> np.ndarray:
        output_difference = self.difference_matrix
        action_difference = self.difference_matrix

        output_initial = np.zeros(HORIZON, dtype=np.float64)
        output_initial[0] = float(current_lataccel)

        action_initial = np.zeros(HORIZON, dtype=np.float64)
        action_initial[0] = float(previous_action)

        mapped_output_difference = output_difference @ action_map

        action_hessian = (
            TRACK_WEIGHT * (action_map.T @ action_map)
            + (JERK_WEIGHT / (DT * DT))
            * (
                mapped_output_difference.T
                @ mapped_output_difference
            )
            + ACTION_RATE_WEIGHT
            * (action_difference.T @ action_difference)
            + ACTION_WEIGHT * np.eye(HORIZON, dtype=np.float64)
        )

        action_linear_term = (
            TRACK_WEIGHT
            * (action_map.T @ (prediction_offset - target))
            + (JERK_WEIGHT / (DT * DT))
            * (
                mapped_output_difference.T
                @ (
                    output_difference @ prediction_offset
                    - output_initial
                )
            )
            - ACTION_RATE_WEIGHT
            * (action_difference.T @ action_initial)
        )

        previous_actions = np.full(
            HORIZON,
            float(previous_action),
            dtype=np.float64,
        )

        cumulative = self.cumulative_sum_matrix

        change_hessian = (
            cumulative.T @ action_hessian @ cumulative
            + HESSIAN_REGULARIZATION
            * np.eye(HORIZON, dtype=np.float64)
        )

        change_linear_term = cumulative.T @ (
            action_hessian @ previous_actions
            + action_linear_term
        )

        candidates: list[np.ndarray] = []

        try:
            unconstrained = -np.linalg.solve(
                change_hessian,
                change_linear_term,
            )

            candidates.append(self.project_action_changes(
                unconstrained,
                previous_action,
            ))
        except np.linalg.LinAlgError:
            pass

        if self.previous_plan is not None:
            shifted_actions = np.concatenate([
                self.previous_plan[1:],
                self.previous_plan[-1:],
            ])

            shifted_changes = np.diff(np.concatenate([
                np.asarray([previous_action], dtype=np.float64),
                shifted_actions,
            ]))

            candidates.append(self.project_action_changes(
                shifted_changes,
                previous_action,
            ))

        candidates.append(np.zeros(HORIZON, dtype=np.float64))

        action_changes = min(
            candidates,
            key=lambda candidate: self.quadratic_value(
                change_hessian,
                change_linear_term,
                candidate,
            ),
        ).copy()

        largest_eigenvalue = float(np.max(
            np.linalg.eigvalsh(change_hessian)
        ))

        step_size = 0.95 / max(largest_eigenvalue, 1e-8)

        for _ in range(PROJECTED_GRADIENT_ITERATIONS):
            gradient = (
                change_hessian @ action_changes
                + change_linear_term
            )

            updated = self.project_action_changes(
                action_changes - step_size * gradient,
                previous_action,
            )

            if np.max(np.abs(updated - action_changes)) < 1e-7:
                action_changes = updated
                break

            action_changes = updated

        actions = (
            previous_actions
            + cumulative @ action_changes
        )

        actions = np.clip(actions, STEER_MIN, STEER_MAX)

        if not np.all(np.isfinite(actions)):
            raise FloatingPointError(
                "MPC produced a non-finite action sequence."
            )

        return actions

    def steady_state_action(
        self,
        target: float,
        roll: float,
        previous_roll: float,
        speed: float,
        acceleration: float,
        fallback: float,
    ) -> float:
        speed_normalized = self.normalize_speed(speed)
        acceleration_normalized = self.normalize_acceleration(
            acceleration
        )

        coefficients = self.coefficients

        y_coefficient = (
            coefficients[0]
            + speed_normalized * coefficients[32]
        )

        action_coefficient = (
            np.sum(coefficients[5:11])
            + speed_normalized * np.sum(coefficients[20:26])
            + acceleration_normalized * coefficients[33]
        )

        bias = (
            self.intercept
            + self.disturbance_estimate
            + coefficients[16] * roll
            + coefficients[17] * (roll - previous_roll)
            + coefficients[18] * speed_normalized
            + coefficients[19] * acceleration_normalized
            + coefficients[31] * roll * speed_normalized
        )

        if abs(action_coefficient) < 0.015:
            return float(fallback)

        action = -(
            y_coefficient * target + bias
        ) / action_coefficient

        return float(np.clip(action, STEER_MIN, STEER_MAX))

    def update(
        self,
        target_lataccel,
        current_lataccel,
        state,
        future_plan,
    ) -> float:
        self.call_count += 1

        target = float(target_lataccel)
        current = float(current_lataccel)

        roll = float(state.roll_lataccel)
        speed = float(state.v_ego)
        acceleration = float(state.a_ego)

        if self.pending_prediction is not None:
            innovation = float(np.clip(
                current - self.pending_prediction,
                -MAX_DISTURBANCE,
                MAX_DISTURBANCE,
            ))

            self.disturbance_estimate = float(np.clip(
                self.disturbance_estimate
                + DISTURBANCE_ALPHA * innovation,
                -MAX_DISTURBANCE,
                MAX_DISTURBANCE,
            ))

        self.y_history.insert(0, current)
        del self.y_history[5:]

        previous_roll = (
            self.previous_roll
            if self.has_previous_roll
            else roll
        )

        previous_action = (
            self.action_history[0]
            if self.action_history
            else 0.0
        )

        if self.call_count <= IGNORED_CONTROLLER_CALLS:
            self.disturbance_estimate = 0.0
            self.pending_prediction = None

            estimated_action = self.steady_state_action(
                target=target,
                roll=roll,
                previous_roll=previous_roll,
                speed=speed,
                acceleration=acceleration,
                fallback=previous_action,
            )

            estimated_action = float(np.clip(
                estimated_action,
                previous_action - MAX_ACTION_CHANGE,
                previous_action + MAX_ACTION_CHANGE,
            ))

            estimated_action = float(np.clip(
                estimated_action,
                STEER_MIN,
                STEER_MAX,
            ))

            self.action_history.insert(0, estimated_action)
            del self.action_history[5:]

            self.previous_roll = roll
            self.has_previous_roll = True

            return estimated_action

        if len(self.y_history) < 5 or len(self.action_history) < 5:
            action = self.steady_state_action(
                target=target,
                roll=roll,
                previous_roll=previous_roll,
                speed=speed,
                acceleration=acceleration,
                fallback=previous_action,
            )

            action = float(np.clip(
                action,
                previous_action - MAX_ACTION_CHANGE,
                previous_action + MAX_ACTION_CHANGE,
            ))

            self.previous_plan = None
        else:
            targets = self.build_horizon_values(
                target,
                future_plan.lataccel,
            )

            rolls = self.build_horizon_values(
                roll,
                future_plan.roll_lataccel,
            )

            speeds = self.build_horizon_values(
                speed,
                future_plan.v_ego,
            )

            accelerations = self.build_horizon_values(
                acceleration,
                future_plan.a_ego,
            )

            try:
                prediction_offset, action_map = (
                    self.build_prediction_model(
                        rolls=rolls,
                        speeds=speeds,
                        accelerations=accelerations,
                    )
                )

                actions = self.solve_action_sequence(
                    target=targets,
                    current_lataccel=current,
                    previous_action=previous_action,
                    prediction_offset=prediction_offset,
                    action_map=action_map,
                )

                self.previous_plan = actions
                action = float(actions[0])

            except (
                FloatingPointError,
                ValueError,
                np.linalg.LinAlgError,
            ):
                action = self.steady_state_action(
                    target=target,
                    roll=roll,
                    previous_roll=previous_roll,
                    speed=speed,
                    acceleration=acceleration,
                    fallback=previous_action,
                )

                action = float(np.clip(
                    action,
                    previous_action - MAX_ACTION_CHANGE,
                    previous_action + MAX_ACTION_CHANGE,
                ))

                self.previous_plan = None

        action = float(np.clip(action, STEER_MIN, STEER_MAX))

        self.pending_prediction = self.predict_next_lataccel(
            y_history=self.y_history,
            action=action,
            action_history=self.action_history,
            roll=roll,
            previous_roll=previous_roll,
            speed=speed,
            acceleration=acceleration,
        )

        self.action_history.insert(0, action)
        del self.action_history[5:]

        self.previous_roll = roll
        self.has_previous_roll = True

        return action
