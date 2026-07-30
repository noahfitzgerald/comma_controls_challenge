from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cma
import numpy as np

from controllers.preview_ff import Controller, DEFAULT_PARAMS
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator


# We are keeping integral retention fixed at 1.0 during this first search.
ACTIVE_INDICES = np.array([
    0,   # P
    1,   # I
    2,   # D
    4,   # current-target feedforward
    5,   # road-roll compensation
    6,   # 0.2-second target preview
    7,   # 0.5-second target preview
    8,   # 1.0-second target preview
    9,   # short-horizon average preview
    10,  # road-roll preview
    11,  # speed-dependent target feedforward
    12,  # speed-dependent feedback
    13,  # longitudinal-acceleration interaction
    14,  # previous-action feedback
    15,  # derivative filter alpha
    16,  # current lataccel-rate feedback
    17,  # previous action-delta feedback
], dtype=int)


# CMA-ES searches in normalized coordinates. These scales determine how far
# one normalized unit moves each physical controller parameter.
PARAMETER_SCALES = np.array([
    0.060,  # P
    0.050,  # I
    0.060,  # D
    0.300,  # target feedforward
    0.300,  # roll feedforward
    0.250,  # 0.2-second preview
    0.250,  # 0.5-second preview
    0.200,  # 1.0-second preview
    0.250,  # preview mean
    0.250,  # roll preview
    0.250,  # speed-target interaction
    0.200,  # speed-error interaction
    0.100,  # acceleration-target interaction
    0.250,  # previous-action feedback
    0.200,  # derivative filter alpha
    0.200,  # current lataccel-rate feedback
    0.200,  # previous action-delta feedback
], dtype=np.float64)


PARAMETER_LOWER = np.array([
    0.000,   # P
    0.000,   # I
   -0.300,   # D
    1.000,   # integral retention; fixed
   -1.000,   # target feedforward
   -1.000,   # roll feedforward
   -1.000,   # preview 0.2
   -1.000,   # preview 0.5
   -1.000,   # preview 1.0
   -1.000,   # preview mean
   -1.000,   # roll preview
   -1.000,   # speed-target
   -1.000,   # speed-error
   -0.500,   # acceleration-target
   -0.800,   # previous action
    0.000,   # derivative filter alpha
   -1.000,   # current lataccel-rate feedback
   -0.600,   # previous action-delta feedback
], dtype=np.float64)


PARAMETER_UPPER = np.array([
    0.500,   # P
    0.400,   # I
    0.300,   # D
    1.000,   # integral retention; fixed
    1.000,   # target feedforward
    1.000,   # roll feedforward
    1.000,   # preview 0.2
    1.000,   # preview 0.5
    1.000,   # preview 1.0
    1.000,   # preview mean
    1.000,   # roll preview
    1.000,   # speed-target
    1.000,   # speed-error
    0.500,   # acceleration-target
    0.950,   # previous action
    0.950,   # derivative filter alpha
    1.000,   # current lataccel-rate feedback
    0.600,   # previous action-delta feedback
], dtype=np.float64)


_worker_model = None


def initialize_worker(model_path: str) -> None:
    """Load one ONNX model per worker process."""

    global _worker_model
    _worker_model = TinyPhysicsModel(model_path, debug=False)


def decode_parameters(normalized_parameters) -> np.ndarray:
    """Convert CMA-ES variables into physical controller parameters."""

    normalized_parameters = np.asarray(
        normalized_parameters,
        dtype=np.float64,
    )

    physical_parameters = DEFAULT_PARAMS.copy()

    physical_parameters[ACTIVE_INDICES] = (
        DEFAULT_PARAMS[ACTIVE_INDICES]
        + PARAMETER_SCALES * normalized_parameters
    )

    return np.clip(
        physical_parameters,
        PARAMETER_LOWER,
        PARAMETER_UPPER,
    )


def evaluate_rollout(task):
    """
    Evaluate one controller candidate on one route.

    Returns:
        candidate_index, cost dictionary
    """

    candidate_index, data_path, controller_parameters = task

    if _worker_model is None:
        raise RuntimeError("Worker model was not initialized.")

    controller = Controller(
        params=np.asarray(controller_parameters, dtype=np.float64)
    )

    simulator = TinyPhysicsSimulator(
        model=_worker_model,
        data_path=data_path,
        controller=controller,
        debug=False,
    )

    return candidate_index, simulator.rollout()


def summarize(costs: list[dict]) -> dict:
    totals = np.array(
        [cost["total_cost"] for cost in costs],
        dtype=np.float64,
    )

    return {
        "lataccel": float(np.mean([
            cost["lataccel_cost"] for cost in costs
        ])),
        "jerk": float(np.mean([
            cost["jerk_cost"] for cost in costs
        ])),
        "total": float(np.mean(totals)),
        "median": float(np.median(totals)),
        "p90": float(np.percentile(totals, 90)),
        "worst": float(np.max(totals)),
    }


def evaluate_population(
    executor: ProcessPoolExecutor,
    normalized_population,
    data_files: list[Path],
) -> list[dict]:
    physical_population = [
        decode_parameters(candidate)
        for candidate in normalized_population
    ]

    tasks = []

    for candidate_index, parameters in enumerate(physical_population):
        for data_file in data_files:
            tasks.append((
                candidate_index,
                str(data_file),
                parameters.tolist(),
            ))

    candidate_costs = [
        [] for _ in range(len(physical_population))
    ]

    for candidate_index, cost in executor.map(
        evaluate_rollout,
        tasks,
        chunksize=1,
    ):
        candidate_costs[candidate_index].append(cost)

    return [
        summarize(costs)
        for costs in candidate_costs
    ]


def select_data_files(
    data_path: str,
    pool_size: int,
    train_segments: int,
    validation_segments: int,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    files = sorted(Path(data_path).glob("*.csv"))[:pool_size]

    required = train_segments + validation_segments

    if len(files) < required:
        raise ValueError(
            f"Need at least {required} CSV files, but found {len(files)}."
        )

    rng = np.random.default_rng(seed)
    shuffled_indices = rng.permutation(len(files))

    train_indices = shuffled_indices[:train_segments]

    validation_indices = shuffled_indices[
        train_segments:
        train_segments + validation_segments
    ]

    train_files = [files[index] for index in train_indices]
    validation_files = [files[index] for index in validation_indices]

    return train_files, validation_files


def print_statistics(label: str, statistics: dict) -> None:
    print(
        f"{label:<22} | "
        f"lat={statistics['lataccel']:8.4f} | "
        f"jerk={statistics['jerk']:8.4f} | "
        f"total={statistics['total']:8.4f} | "
        f"median={statistics['median']:8.4f} | "
        f"p90={statistics['p90']:8.4f} | "
        f"worst={statistics['worst']:8.4f}"
    )


def print_parameter_block(parameters: np.ndarray) -> None:
    print("\nPaste this into DEFAULT_PARAMS in preview_ff.py:\n")

    print("DEFAULT_PARAMS = np.array([")

    for value in parameters:
        print(f"    {value:+.9f},")

    print("], dtype=np.float64)")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-path",
        default="./models/tinyphysics.onnx",
    )

    parser.add_argument(
        "--data-path",
        default="./data",
    )

    parser.add_argument(
        "--pool-size",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--train-segs",
        type=int,
        default=24,
    )

    parser.add_argument(
        "--val-segs",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--generations",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--popsize",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--sigma",
        type=float,
        default=0.60,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
    )

    args = parser.parse_args()

    train_files, validation_files = select_data_files(
        data_path=args.data_path,
        pool_size=args.pool_size,
        train_segments=args.train_segs,
        validation_segments=args.val_segs,
        seed=args.seed,
    )

    lower_normalized = (
        PARAMETER_LOWER[ACTIVE_INDICES]
        - DEFAULT_PARAMS[ACTIVE_INDICES]
    ) / PARAMETER_SCALES

    upper_normalized = (
        PARAMETER_UPPER[ACTIVE_INDICES]
        - DEFAULT_PARAMS[ACTIVE_INDICES]
    ) / PARAMETER_SCALES

    optimizer = cma.CMAEvolutionStrategy(
        np.zeros(len(ACTIVE_INDICES)),
        args.sigma,
        {
            "bounds": [
                lower_normalized.tolist(),
                upper_normalized.tolist(),
            ],
            "popsize": args.popsize,
            "seed": args.seed,
            "verb_disp": 0,
            "verbose": -9,
        },
    )

    best_normalized = np.zeros(len(ACTIVE_INDICES))
    best_train_score = float("inf")
    history = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize_worker,
        initargs=(args.model_path,),
    ) as executor:

        baseline_statistics = evaluate_population(
            executor,
            [np.zeros(len(ACTIVE_INDICES))],
            train_files,
        )[0]

        best_train_score = baseline_statistics["total"]

        print_statistics(
            "Training baseline",
            baseline_statistics,
        )

        print()

        for generation in range(1, args.generations + 1):
            population = optimizer.ask()

            # Guarantee that the exact baseline is evaluated in generation 1.
            if generation == 1:
                population[0] = np.zeros(len(ACTIVE_INDICES))

            population_statistics = evaluate_population(
                executor,
                population,
                train_files,
            )

            objective_values = [
                statistics["total"]
                for statistics in population_statistics
            ]

            optimizer.tell(
                population,
                objective_values,
            )

            generation_best_index = int(
                np.argmin(objective_values)
            )

            generation_best_statistics = population_statistics[
                generation_best_index
            ]

            generation_best_normalized = np.asarray(
                population[generation_best_index],
                dtype=np.float64,
            )

            if (
                generation_best_statistics["total"]
                < best_train_score
            ):
                best_train_score = (
                    generation_best_statistics["total"]
                )

                best_normalized = (
                    generation_best_normalized.copy()
                )

            print_statistics(
                f"Generation {generation:02d}",
                generation_best_statistics,
            )

            history.append({
                "generation": generation,
                "statistics": generation_best_statistics,
                "parameters": decode_parameters(
                    generation_best_normalized
                ).tolist(),
            })

        best_parameters = decode_parameters(best_normalized)

        baseline_validation_statistics = evaluate_population(
            executor,
            [np.zeros(len(ACTIVE_INDICES))],
            validation_files,
        )[0]

        best_validation_statistics = evaluate_population(
            executor,
            [best_normalized],
            validation_files,
        )[0]

    print("\nValidation results:")

    print_statistics(
        "Validation baseline",
        baseline_validation_statistics,
    )

    print_statistics(
        "Validation best",
        best_validation_statistics,
    )

    print_parameter_block(best_parameters)

    output = {
        "settings": vars(args),
        "train_files": [
            path.name for path in train_files
        ],
        "validation_files": [
            path.name for path in validation_files
        ],
        "baseline_train": baseline_statistics,
        "baseline_validation": baseline_validation_statistics,
        "best_validation": best_validation_statistics,
        "best_parameters": best_parameters.tolist(),
        "history": history,
    }

    output_path = Path("preview_tuning_results.json")

    output_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()