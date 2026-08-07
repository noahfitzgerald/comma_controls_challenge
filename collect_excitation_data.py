from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

from tinyphysics import (
    CONTEXT_LENGTH,
    CONTROL_START_IDX,
    COST_END_IDX,
    TinyPhysicsModel,
    TinyPhysicsSimulator,
)


AMPLITUDES = (0.30, 0.70, 1.20)

COLUMNS = [
    "trajectory_id",
    "route_id",
    "pass_id",
    "step",
    "excitation_amplitude",
    "target",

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
]


_worker_model: TinyPhysicsModel | None = None


def initialize_worker(model_path: str) -> None:
    global _worker_model
    _worker_model = TinyPhysicsModel(model_path, debug=False)


class ExcitationController:
    """
    Independent open-loop excitation for system identification.

    This controller does not use preview_ff, PID, the target reference,
    or another scoring controller.
    """

    def __init__(
        self,
        amplitude: float,
        seed: int,
    ) -> None:
        self.amplitude = float(amplitude)
        self.rng = np.random.default_rng(seed)

        self.call_count = 0
        self.action = 0.0
        self.noise_state = 0.0

        self.phase_1 = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self.phase_2 = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self.phase_3 = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self.phase_4 = float(self.rng.uniform(0.0, 2.0 * np.pi))

    def update(
        self,
        target_lataccel,
        current_lataccel,
        state,
        future_plan,
    ) -> float:
        del target_lataccel
        del current_lataccel
        del state
        del future_plan

        self.call_count += 1

        controlled_calls_begin = (
            CONTROL_START_IDX - CONTEXT_LENGTH
        )

        # These commands are ignored by TinyPhysics before control begins.
        if self.call_count <= controlled_calls_begin:
            return 0.0

        t = self.call_count - controlled_calls_begin

        # Correlated random component.
        rho = 0.96
        innovation_scale = math.sqrt(1.0 - rho * rho)

        self.noise_state = (
            rho * self.noise_state
            + innovation_scale * float(self.rng.normal())
        )

        # Multiple frequencies provide persistent excitation over the route.
        multisine = (
            0.38 * math.sin(0.031 * t + self.phase_1)
            + 0.27 * math.sin(0.073 * t + self.phase_2)
            + 0.20 * math.sin(0.149 * t + self.phase_3)
            + 0.15 * math.sin(0.263 * t + self.phase_4)
        )

        desired_action = self.amplitude * (
            0.72 * multisine
            + 0.28 * self.noise_state
        )

        # Keep excitation smooth enough to represent plausible steering.
        max_action_change = (
            0.035 + 0.025 * self.amplitude
        )

        action_change = float(np.clip(
            desired_action - self.action,
            -max_action_change,
            max_action_change,
        ))

        self.action = float(np.clip(
            self.action + action_change,
            -1.50,
            1.50,
        ))

        return self.action


def collect_trajectory(task) -> np.ndarray:
    (
        trajectory_id,
        route_id,
        pass_id,
        data_path,
        amplitude,
        controller_seed,
    ) = task

    if _worker_model is None:
        raise RuntimeError("Worker model was not initialized.")

    controller = ExcitationController(
        amplitude=amplitude,
        seed=controller_seed,
    )

    simulator = TinyPhysicsSimulator(
        model=_worker_model,
        data_path=str(data_path),
        controller=controller,
        debug=False,
    )

    rows: list[list[float]] = []

    while simulator.step_idx < len(simulator.data):
        simulator.step()

        processed_step = simulator.step_idx - 1

        if processed_step < CONTROL_START_IDX:
            continue

        if processed_step >= COST_END_IDX:
            continue

        y_history = simulator.current_lataccel_history
        u_history = simulator.action_history
        state_history = simulator.state_history

        if (
            len(y_history) < 6
            or len(u_history) < 6
            or len(state_history) < 2
        ):
            continue

        state_now = state_history[-1]
        state_previous = state_history[-2]

        rows.append([
            float(trajectory_id),
            float(route_id),
            float(pass_id),
            float(processed_step),
            float(amplitude),
            float(simulator.target_lataccel_history[-1]),

            float(y_history[-1]),
            float(y_history[-2]),
            float(y_history[-3]),
            float(y_history[-4]),
            float(y_history[-5]),
            float(y_history[-6]),

            float(u_history[-1]),
            float(u_history[-2]),
            float(u_history[-3]),
            float(u_history[-4]),
            float(u_history[-5]),
            float(u_history[-6]),

            float(state_now.roll_lataccel),
            float(state_previous.roll_lataccel),
            float(state_now.v_ego),
            float(state_now.a_ego),
        ])

    return np.asarray(rows, dtype=np.float32)


def select_routes(
    data_path: str,
    pool_size: int,
    num_segments: int,
    seed: int,
) -> list[tuple[int, Path]]:
    files = sorted(Path(data_path).glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found under {data_path!r}."
        )

    files = files[:pool_size]

    if num_segments > len(files):
        raise ValueError(
            f"Requested {num_segments} routes, "
            f"but found only {len(files)}."
        )

    if num_segments == len(files):
        indices = np.arange(len(files))
    else:
        rng = np.random.default_rng(seed)

        indices = np.sort(
            rng.choice(
                len(files),
                size=num_segments,
                replace=False,
            )
        )

    return [
        (int(index), files[int(index)])
        for index in indices
    ]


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
        default=5000,
    )

    parser.add_argument(
        "--num-segs",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--passes",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 1),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
    )

    parser.add_argument(
        "--output",
        default="excitation_dynamics.npz",
    )

    args = parser.parse_args()

    routes = select_routes(
        data_path=args.data_path,
        pool_size=args.pool_size,
        num_segments=args.num_segs,
        seed=args.seed,
    )

    tasks = []
    trajectory_id = 0

    for route_position, (route_id, path) in enumerate(routes):
        for pass_id in range(args.passes):
            amplitude = AMPLITUDES[
                (route_position + pass_id) % len(AMPLITUDES)
            ]

            controller_seed = (
                args.seed
                + 1009 * route_id
                + 104729 * pass_id
            )

            tasks.append((
                trajectory_id,
                route_id,
                pass_id,
                str(path),
                amplitude,
                controller_seed,
            ))

            trajectory_id += 1

    collected_arrays: list[np.ndarray] = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize_worker,
        initargs=(args.model_path,),
    ) as executor:
        futures = [
            executor.submit(collect_trajectory, task)
            for task in tasks
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Collecting trajectories",
        ):
            result = future.result()

            if result.size:
                collected_arrays.append(result)

    if not collected_arrays:
        raise RuntimeError("No data was collected.")

    data = np.concatenate(collected_arrays, axis=0)

    output_path = Path(args.output)

    np.savez_compressed(
        output_path,
        data=data,
        columns=np.asarray(COLUMNS),
    )

    amplitude_column = COLUMNS.index(
        "excitation_amplitude"
    )

    print(f"\nCollected rows: {len(data):,}")
    print(f"Columns:        {data.shape[1]}")
    print(f"Routes:         {len(routes):,}")
    print(f"Trajectories:   {len(tasks):,}")

    print("\nRows by amplitude:")

    for amplitude in AMPLITUDES:
        count = int(np.sum(np.isclose(
            data[:, amplitude_column],
            amplitude,
        )))

        print(f"  {amplitude:0.2f}: {count:,}")

    size_mb = output_path.stat().st_size / (1024.0**2)

    print(
        f"\nSaved {output_path} "
        f"({size_mb:,.1f} MB)"
    )


if __name__ == "__main__":
    main()