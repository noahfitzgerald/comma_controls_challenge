from __future__ import annotations

import argparse
import importlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator


_worker_model = None


def initialize_worker(model_path: str) -> None:
    global _worker_model
    _worker_model = TinyPhysicsModel(
        model_path=model_path,
        debug=False,
    )


def evaluate_segment(task) -> dict:
    controller_name, data_path = task

    if _worker_model is None:
        raise RuntimeError("Worker model was not initialized.")

    controller_module = importlib.import_module(
        f"controllers.{controller_name}"
    )

    controller = controller_module.Controller()

    simulator = TinyPhysicsSimulator(
        model=_worker_model,
        data_path=data_path,
        controller=controller,
        debug=False,
    )

    costs = simulator.rollout()

    return {
        "segment": Path(data_path).name,
        "controller": controller_name,
        "lataccel_cost": costs["lataccel_cost"],
        "jerk_cost": costs["jerk_cost"],
        "total_cost": costs["total_cost"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--controller",
        default="preview_ff",
    )

    parser.add_argument(
        "--model-path",
        default="./models/tinyphysics.onnx",
    )

    parser.add_argument(
        "--data-path",
        default="./data",
    )

    parser.add_argument(
        "--num-segs",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
    )

    args = parser.parse_args()

    data_files = sorted(
        Path(args.data_path).glob("*.csv")
    )[:args.num_segs]

    if not data_files:
        raise FileNotFoundError(
            f"No CSV files found in {args.data_path}"
        )

    tasks = [
        (args.controller, str(data_file))
        for data_file in data_files
    ]

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize_worker,
        initargs=(args.model_path,),
    ) as executor:
        rows = list(
            executor.map(
                evaluate_segment,
                tasks,
                chunksize=1,
            )
        )

    results = pd.DataFrame(rows)
    total_costs = results["total_cost"].to_numpy()

    print(f"\nController: {args.controller}")
    print(f"Segments:   {len(results)}")
    print(f"Mean:       {np.mean(total_costs):.4f}")
    print(f"Median:     {np.median(total_costs):.4f}")
    print(f"P90:        {np.percentile(total_costs, 90):.4f}")
    print(f"P95:        {np.percentile(total_costs, 95):.4f}")
    print(f"Worst:      {np.max(total_costs):.4f}")

    print("\nWorst 15 segments:\n")

    worst = results.nlargest(
        15,
        "total_cost",
    )[
        [
            "segment",
            "lataccel_cost",
            "jerk_cost",
            "total_cost",
        ]
    ]

    print(
        worst.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    output_path = Path(
        f"{args.controller}_segment_costs.csv"
    )

    results.sort_values(
        "total_cost",
        ascending=False,
    ).to_csv(
        output_path,
        index=False,
    )

    print(f"\nSaved detailed results to {output_path}")


if __name__ == "__main__":
    main()