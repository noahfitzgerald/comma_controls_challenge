from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FEATURE_NAMES = [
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
]


def make_column_indices(columns: list[str]) -> dict[str, int]:
    return {
        name: index
        for index, name in enumerate(columns)
    }


def build_features(
    rows: np.ndarray,
    column: dict[str, int],
) -> np.ndarray:
    """
    Construct the LPV-ARX feature matrix.

    Speed interaction terms make this linear-parameter-varying rather
    than one fixed ARX model for every operating condition.
    """

    rows = np.asarray(rows, dtype=np.float64)

    y1 = rows[:, column["y_lag1"]]
    y2 = rows[:, column["y_lag2"]]
    y3 = rows[:, column["y_lag3"]]
    y4 = rows[:, column["y_lag4"]]
    y5 = rows[:, column["y_lag5"]]

    dy1 = y1 - y2
    dy2 = y2 - y3
    dy3 = y3 - y4
    dy4 = y4 - y5

    u0 = rows[:, column["u_now"]]
    u1 = rows[:, column["u_lag1"]]
    u2 = rows[:, column["u_lag2"]]
    u3 = rows[:, column["u_lag3"]]
    u4 = rows[:, column["u_lag4"]]
    u5 = rows[:, column["u_lag5"]]

    du0 = u0 - u1
    du1 = u1 - u2
    du2 = u2 - u3
    du3 = u3 - u4
    du4 = u4 - u5

    roll_now = rows[:, column["roll_now"]]
    roll_previous = rows[:, column["roll_lag1"]]
    delta_roll = roll_now - roll_previous

    speed_normalized = np.clip(
        (rows[:, column["v_now"]] - 25.0) / 15.0,
        -1.5,
        1.5,
    )

    accel_normalized = np.clip(
        rows[:, column["a_now"]] / 3.0,
        -2.0,
        2.0,
    )

    return np.column_stack([
        y1,
        dy1,
        dy2,
        dy3,
        dy4,

        u0,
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

        roll_now,
        delta_roll,
        speed_normalized,
        accel_normalized,

        u0 * speed_normalized,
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

        roll_now * speed_normalized,
        y1 * speed_normalized,
        u0 * accel_normalized,
    ])


def build_feature_vector(
    row: np.ndarray,
    column: dict[str, int],
    y_history: list[float],
) -> np.ndarray:
    """
    Build one feature vector using recursively predicted y values.

    Exogenous inputs and steering values still come from the recorded
    validation transition.
    """

    y1, y2, y3, y4, y5 = y_history

    dy1 = y1 - y2
    dy2 = y2 - y3
    dy3 = y3 - y4
    dy4 = y4 - y5

    u0 = float(row[column["u_now"]])
    u1 = float(row[column["u_lag1"]])
    u2 = float(row[column["u_lag2"]])
    u3 = float(row[column["u_lag3"]])
    u4 = float(row[column["u_lag4"]])
    u5 = float(row[column["u_lag5"]])

    du0 = u0 - u1
    du1 = u1 - u2
    du2 = u2 - u3
    du3 = u3 - u4
    du4 = u4 - u5

    roll_now = float(row[column["roll_now"]])
    roll_previous = float(row[column["roll_lag1"]])
    delta_roll = roll_now - roll_previous

    speed_normalized = float(np.clip(
        (float(row[column["v_now"]]) - 25.0) / 15.0,
        -1.5,
        1.5,
    ))

    accel_normalized = float(np.clip(
        float(row[column["a_now"]]) / 3.0,
        -2.0,
        2.0,
    ))

    return np.asarray([
        y1,
        dy1,
        dy2,
        dy3,
        dy4,

        u0,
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

        roll_now,
        delta_roll,
        speed_normalized,
        accel_normalized,

        u0 * speed_normalized,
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

        roll_now * speed_normalized,
        y1 * speed_normalized,
        u0 * accel_normalized,
    ], dtype=np.float64)


def split_routes(
    trajectory_ids: np.ndarray,
    validation_routes: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    unique_routes = np.unique(trajectory_ids)

    if validation_routes >= len(unique_routes):
        raise ValueError(
            "Validation route count must be smaller than total routes."
        )

    rng = np.random.default_rng(seed)
    shuffled_routes = rng.permutation(unique_routes)

    validation_trajectory_ids = shuffled_routes[:validation_routes]
    training_trajectory_ids = shuffled_routes[validation_routes:]

    return training_trajectory_ids, validation_trajectory_ids


def fit_model(
    data: np.ndarray,
    training_mask: np.ndarray,
    column: dict[str, int],
    ridge: float,
    chunk_size: int,
) -> dict[str, np.ndarray | float]:
    feature_count = len(FEATURE_NAMES)

    sum_x = np.zeros(feature_count, dtype=np.float64)
    sum_x_squared = np.zeros(feature_count, dtype=np.float64)

    sum_target = 0.0
    training_rows = 0

    print("Pass 1/2: calculating feature statistics...")

    for start in range(0, len(data), chunk_size):
        end = min(start + chunk_size, len(data))

        local_mask = training_mask[start:end]

        if not np.any(local_mask):
            continue

        rows = data[start:end][local_mask]
        features = build_features(rows, column)

        target_delta = (
            rows[:, column["y_out"]]
            - rows[:, column["y_lag1"]]
        ).astype(np.float64)

        sum_x += np.sum(features, axis=0)
        sum_x_squared += np.sum(features * features, axis=0)

        sum_target += float(np.sum(target_delta))
        training_rows += len(rows)

    if training_rows == 0:
        raise RuntimeError("No training rows were selected.")

    feature_mean = sum_x / training_rows

    feature_variance = (
        sum_x_squared / training_rows
        - feature_mean * feature_mean
    )

    feature_standard_deviation = np.sqrt(
        np.maximum(feature_variance, 1e-12)
    )

    feature_standard_deviation[
        feature_standard_deviation < 1e-6
    ] = 1.0

    target_mean = sum_target / training_rows

    xtx = np.zeros(
        (feature_count, feature_count),
        dtype=np.float64,
    )

    xty = np.zeros(feature_count, dtype=np.float64)

    print("Pass 2/2: accumulating ridge-regression system...")

    for start in range(0, len(data), chunk_size):
        end = min(start + chunk_size, len(data))

        local_mask = training_mask[start:end]

        if not np.any(local_mask):
            continue

        rows = data[start:end][local_mask]
        features = build_features(rows, column)

        standardized_features = (
            features - feature_mean
        ) / feature_standard_deviation

        target_delta = (
            rows[:, column["y_out"]]
            - rows[:, column["y_lag1"]]
        ).astype(np.float64)

        centered_target = target_delta - target_mean

        xtx += (
            standardized_features.T
            @ standardized_features
        )

        xty += (
            standardized_features.T
            @ centered_target
        )

    regularized_xtx = (
        xtx
        + ridge * np.eye(feature_count, dtype=np.float64)
    )

    standardized_coefficients = np.linalg.solve(
        regularized_xtx,
        xty,
    )

    # Convert back to raw feature coordinates so the eventual controller
    # does not need to standardize features every timestep.
    raw_coefficients = (
        standardized_coefficients
        / feature_standard_deviation
    )

    raw_intercept = float(
        target_mean
        - feature_mean @ raw_coefficients
    )

    return {
        "raw_coefficients": raw_coefficients,
        "raw_intercept": raw_intercept,
        "feature_mean": feature_mean,
        "feature_standard_deviation": (
            feature_standard_deviation
        ),
        "standardized_coefficients": (
            standardized_coefficients
        ),
        "target_mean": float(target_mean),
        "training_rows": float(training_rows),
    }


def evaluate_one_step(
    data: np.ndarray,
    validation_mask: np.ndarray,
    column: dict[str, int],
    coefficients: np.ndarray,
    intercept: float,
    chunk_size: int,
) -> dict[str, float]:
    model_squared_error = 0.0
    persistence_squared_error = 0.0

    model_absolute_errors = []
    persistence_absolute_errors = []

    sample_count = 0

    for start in range(0, len(data), chunk_size):
        end = min(start + chunk_size, len(data))

        local_mask = validation_mask[start:end]

        if not np.any(local_mask):
            continue

        rows = data[start:end][local_mask]
        features = build_features(rows, column)

        predicted_delta = (
            intercept + features @ coefficients
        )

        # TinyPhysics itself limits each output change to ±0.5.
        predicted_delta = np.clip(
            predicted_delta,
            -0.5,
            0.5,
        )

        previous_y = rows[:, column["y_lag1"]]
        actual_y = rows[:, column["y_out"]]

        model_prediction = previous_y + predicted_delta
        persistence_prediction = previous_y

        model_error = model_prediction - actual_y
        persistence_error = (
            persistence_prediction - actual_y
        )

        model_squared_error += float(
            model_error @ model_error
        )

        persistence_squared_error += float(
            persistence_error @ persistence_error
        )

        model_absolute_errors.append(
            np.abs(model_error).astype(np.float32)
        )

        persistence_absolute_errors.append(
            np.abs(persistence_error).astype(np.float32)
        )

        sample_count += len(rows)

    model_absolute_errors_array = np.concatenate(
        model_absolute_errors
    )

    persistence_absolute_errors_array = np.concatenate(
        persistence_absolute_errors
    )

    model_rmse = float(np.sqrt(
        model_squared_error / sample_count
    ))

    persistence_rmse = float(np.sqrt(
        persistence_squared_error / sample_count
    ))

    return {
        "samples": sample_count,
        "model_rmse": model_rmse,
        "persistence_rmse": persistence_rmse,
        "rmse_improvement_percent": float(
            100.0 * (
                1.0
                - model_rmse / persistence_rmse
            )
        ),
        "model_mae": float(np.mean(
            model_absolute_errors_array
        )),
        "persistence_mae": float(np.mean(
            persistence_absolute_errors_array
        )),
        "model_p95_absolute_error": float(
            np.percentile(
                model_absolute_errors_array,
                95,
            )
        ),
        "persistence_p95_absolute_error": float(
            np.percentile(
                persistence_absolute_errors_array,
                95,
            )
        ),
    }


def evaluate_open_loop(
    validation_data: np.ndarray,
    column: dict[str, int],
    coefficients: np.ndarray,
    intercept: float,
    horizon: int,
    stride: int,
) -> dict[str, list[float] | int]:
    trajectory_ids = validation_data[
        :, column["trajectory_id"]
    ].astype(np.int32)

    steps = validation_data[
        :, column["step"]
    ].astype(np.int32)

    sort_order = np.lexsort((steps, trajectory_ids))

    sorted_data = validation_data[sort_order]
    sorted_trajectory_ids = trajectory_ids[sort_order]

    route_boundaries = (
        np.flatnonzero(
            np.diff(sorted_trajectory_ids) != 0
        ) + 1
    )

    route_starts = np.concatenate([
        np.asarray([0]),
        route_boundaries,
    ])

    route_ends = np.concatenate([
        route_boundaries,
        np.asarray([len(sorted_data)]),
    ])

    model_squared_error = np.zeros(
        horizon,
        dtype=np.float64,
    )

    persistence_squared_error = np.zeros(
        horizon,
        dtype=np.float64,
    )

    counts = np.zeros(horizon, dtype=np.int64)

    total_windows = 0

    print(
        f"Evaluating {horizon}-step recursive predictions..."
    )

    for route_start, route_end in zip(
        route_starts,
        route_ends,
    ):
        route_rows = sorted_data[route_start:route_end]

        if len(route_rows) < horizon:
            continue

        final_start = len(route_rows) - horizon

        for window_start in range(
            0,
            final_start + 1,
            stride,
        ):
            first_row = route_rows[window_start]

            y_history = [
                float(first_row[column["y_lag1"]]),
                float(first_row[column["y_lag2"]]),
                float(first_row[column["y_lag3"]]),
                float(first_row[column["y_lag4"]]),
                float(first_row[column["y_lag5"]]),
            ]

            persistence_prediction = y_history[0]
            total_windows += 1

            for horizon_index in range(horizon):
                row = route_rows[
                    window_start + horizon_index
                ]

                feature_vector = build_feature_vector(
                    row=row,
                    column=column,
                    y_history=y_history,
                )

                predicted_delta = float(
                    intercept
                    + feature_vector @ coefficients
                )

                predicted_delta = float(np.clip(
                    predicted_delta,
                    -0.5,
                    0.5,
                ))

                predicted_y = (
                    y_history[0] + predicted_delta
                )

                actual_y = float(
                    row[column["y_out"]]
                )

                model_error = predicted_y - actual_y

                persistence_error = (
                    persistence_prediction - actual_y
                )

                model_squared_error[horizon_index] += (
                    model_error * model_error
                )

                persistence_squared_error[
                    horizon_index
                ] += (
                    persistence_error
                    * persistence_error
                )

                counts[horizon_index] += 1

                y_history = [
                    predicted_y,
                    y_history[0],
                    y_history[1],
                    y_history[2],
                    y_history[3],
                ]

    model_rmse = np.sqrt(
        model_squared_error / counts
    )

    persistence_rmse = np.sqrt(
        persistence_squared_error / counts
    )

    improvement_percent = 100.0 * (
        1.0 - model_rmse / persistence_rmse
    )

    return {
        "windows": total_windows,
        "model_rmse": model_rmse.tolist(),
        "persistence_rmse": (
            persistence_rmse.tolist()
        ),
        "improvement_percent": (
            improvement_percent.tolist()
        ),
    }


def print_one_step_results(results: dict[str, float]) -> None:
    print("\nOne-step validation")
    print("-------------------")
    print(f"Samples:             {results['samples']:,}")
    print(
        f"Persistence RMSE:    "
        f"{results['persistence_rmse']:.6f}"
    )
    print(
        f"LPV-ARX RMSE:        "
        f"{results['model_rmse']:.6f}"
    )
    print(
        f"RMSE improvement:    "
        f"{results['rmse_improvement_percent']:.2f}%"
    )
    print(
        f"Persistence MAE:     "
        f"{results['persistence_mae']:.6f}"
    )
    print(
        f"LPV-ARX MAE:         "
        f"{results['model_mae']:.6f}"
    )
    print(
        f"Persistence P95 AE:  "
        f"{results['persistence_p95_absolute_error']:.6f}"
    )
    print(
        f"LPV-ARX P95 AE:      "
        f"{results['model_p95_absolute_error']:.6f}"
    )


def print_open_loop_results(
    results: dict[str, list[float] | int],
) -> None:
    print("\nRecursive open-loop validation")
    print("------------------------------")
    print(f"Windows: {results['windows']:,}\n")

    print(
        "Horizon   LPV-ARX RMSE   "
        "Persistence RMSE   Improvement"
    )

    print(
        "-------   ------------   "
        "----------------   -----------"
    )

    model_values = results["model_rmse"]
    persistence_values = results[
        "persistence_rmse"
    ]
    improvement_values = results[
        "improvement_percent"
    ]

    assert isinstance(model_values, list)
    assert isinstance(persistence_values, list)
    assert isinstance(improvement_values, list)

    for index, (
        model_rmse,
        persistence_rmse,
        improvement,
    ) in enumerate(zip(
        model_values,
        persistence_values,
        improvement_values,
    )):
        print(
            f"{index + 1:>7}   "
            f"{model_rmse:>12.6f}   "
            f"{persistence_rmse:>16.6f}   "
            f"{improvement:>10.2f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="excitation_dynamics_5000.npz",
    )

    parser.add_argument(
        "--output",
        default="excitation_lpv_arx_model.npz",
    )

    parser.add_argument(
        "--summary",
        default="excitation_lpv_arx_summary.json",
    )

    parser.add_argument(
        "--validation-routes",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
    )

    parser.add_argument(
        "--ridge",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=200_000,
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--rollout-stride",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    input_path = Path(args.data)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    print(f"Loading {input_path}...")

    with np.load(input_path, allow_pickle=False) as archive:
        data = np.asarray(
            archive["data"],
            dtype=np.float32,
        )

        columns = [
            str(value)
            for value in archive["columns"].tolist()
        ]

    if data.ndim != 2:
        raise ValueError(
            f"Expected a 2-D data array, got {data.shape}."
        )

    column = make_column_indices(columns)

    required_columns = {
        "route_id",
        "step",
        "y_out",
        "y_lag1",
        "y_lag2",
        "y_lag3",
        "y_lag4",
        "y_lag5",
        "u_now",
        "u_lag1",
        "u_lag2",
        "u_lag3",
        "u_lag4",
        "u_lag5",
        "roll_now",
        "roll_lag1",
        "v_now",
        "a_now",
        "trajectory_id"
    }

    missing_columns = required_columns.difference(
        column
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    trajectory_ids = data[
        :, column["route_id"]
    ].astype(np.int32)

    (
        training_trajectory_ids,
        validation_trajectory_ids,
    ) = split_routes(
        trajectory_ids=trajectory_ids,
        validation_routes=args.validation_routes,
        seed=args.seed,
    )

    training_mask = np.isin(
        trajectory_ids,
        training_trajectory_ids,
    )

    validation_mask = np.isin(
        trajectory_ids,
        validation_trajectory_ids,
    )

    print(f"Rows:              {len(data):,}")
    print(
        f"Training routes:   "
        f"{len(training_trajectory_ids):,}"
    )
    print(
        f"Validation routes: "
        f"{len(validation_trajectory_ids):,}"
    )
    print(
        f"Training rows:     "
        f"{int(np.sum(training_mask)):,}"
    )
    print(
        f"Validation rows:   "
        f"{int(np.sum(validation_mask)):,}"
    )
    print(f"Features:          {len(FEATURE_NAMES)}")
    print(f"Ridge penalty:     {args.ridge:g}")

    model = fit_model(
        data=data,
        training_mask=training_mask,
        column=column,
        ridge=args.ridge,
        chunk_size=args.chunk_size,
    )

    coefficients = np.asarray(
        model["raw_coefficients"],
        dtype=np.float64,
    )

    intercept = float(model["raw_intercept"])

    one_step_results = evaluate_one_step(
        data=data,
        validation_mask=validation_mask,
        column=column,
        coefficients=coefficients,
        intercept=intercept,
        chunk_size=args.chunk_size,
    )

    print_one_step_results(one_step_results)

    validation_data = data[validation_mask]

    open_loop_results = evaluate_open_loop(
        validation_data=validation_data,
        column=column,
        coefficients=coefficients,
        intercept=intercept,
        horizon=args.horizon,
        stride=args.rollout_stride,
    )

    print_open_loop_results(open_loop_results)

    model_better_at_all_horizons = bool(
        np.all(
            np.asarray(
                open_loop_results[
                    "improvement_percent"
                ]
            ) > 0.0
        )
    )

    one_step_gate_passed = bool(
        one_step_results[
            "rmse_improvement_percent"
        ] >= 20.0
    )

    overall_gate_passed = bool(
        one_step_gate_passed
        and model_better_at_all_horizons
    )

    print("\nModel gate")
    print("----------")
    print(
        f"One-step improvement >= 20%: "
        f"{one_step_gate_passed}"
    )
    print(
        f"Better at every rollout horizon: "
        f"{model_better_at_all_horizons}"
    )
    print(
        f"Proceed to MPC: "
        f"{overall_gate_passed}"
    )

    output_path = Path(args.output)

    np.savez(
        output_path,
        feature_names=np.asarray(FEATURE_NAMES),
        coefficients=coefficients,
        intercept=np.asarray(intercept),
        feature_mean=np.asarray(
            model["feature_mean"]
        ),
        feature_standard_deviation=np.asarray(
            model["feature_standard_deviation"]
        ),
        standardized_coefficients=np.asarray(
            model["standardized_coefficients"]
        ),
        target_mean=np.asarray(
            model["target_mean"]
        ),
        training_trajectory_ids=training_trajectory_ids,
        validation_trajectory_ids=validation_trajectory_ids,
        ridge=np.asarray(args.ridge),
    )

    summary = {
        "data_file": str(input_path),
        "model_file": str(output_path),
        "training_routes": int(
            len(training_trajectory_ids)
        ),
        "validation_routes": int(
            len(validation_trajectory_ids)
        ),
        "training_rows": int(
            np.sum(training_mask)
        ),
        "validation_rows": int(
            np.sum(validation_mask)
        ),
        "features": FEATURE_NAMES,
        "ridge": args.ridge,
        "one_step": one_step_results,
        "open_loop": open_loop_results,
        "model_gate": {
            "one_step_improvement_at_least_20_percent": (
                one_step_gate_passed
            ),
            "better_at_all_rollout_horizons": (
                model_better_at_all_horizons
            ),
            "proceed_to_mpc": overall_gate_passed,
        },
    }

    Path(args.summary).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved model to {output_path}")
    print(f"Saved summary to {args.summary}")


if __name__ == "__main__":
    main()