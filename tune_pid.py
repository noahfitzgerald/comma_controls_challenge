from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from controllers import BaseController
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator


@dataclass(frozen=True)
class Gains:
  p: float
  i: float
  d: float


class ParamPID(BaseController):
  """Baseline PID structure with configurable gains."""

  def __init__(self, gains: Gains):
    self.p = gains.p
    self.i = gains.i
    self.d = gains.d
    self.error_integral = 0.0
    self.prev_error = 0.0

  def update(
    self,
    target_lataccel,
    current_lataccel,
    state,
    future_plan,
  ):
    error = target_lataccel - current_lataccel
    self.error_integral += error

    error_diff = error - self.prev_error
    self.prev_error = error

    return (
      self.p * error
      + self.i * self.error_integral
      + self.d * error_diff
    )


def evaluate_segment(args):
  data_path, model_path, gains = args

  model = TinyPhysicsModel(model_path, debug=False)
  controller = ParamPID(gains)
  simulator = TinyPhysicsSimulator(
    model,
    data_path,
    controller=controller,
    debug=False,
  )

  return simulator.rollout()


def summarize(costs):
  return {
    key: float(np.mean([cost[key] for cost in costs]))
    for key in ("lataccel_cost", "jerk_cost", "total_cost")
  }


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--model-path", default="./models/tinyphysics.onnx")
  parser.add_argument("--data-path", default="./data")
  parser.add_argument("--num-segs", type=int, default=20)
  parser.add_argument("--trials", type=int, default=24)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument(
    "--workers",
    type=int,
    default=min(12, os.cpu_count() or 1),
  )
  args = parser.parse_args()

  data_files = sorted(Path(args.data_path).glob("*.csv"))[:100]

  if not data_files:
    raise FileNotFoundError(f"No CSV files found in {args.data_path}")

  # Use evenly distributed routes from the first 100 rather than
  # only testing the first consecutive routes.
  count = min(args.num_segs, len(data_files))
  indices = np.linspace(0, len(data_files) - 1, count, dtype=int)
  selected_files = [data_files[index] for index in indices]

  rng = np.random.default_rng(args.seed)

  baseline = Gains(p=0.195, i=0.100, d=-0.053)
  candidates = [baseline]

  for _ in range(args.trials - 1):
    candidates.append(
      Gains(
        p=float(rng.uniform(0.12, 0.30)),
        i=float(rng.uniform(0.04, 0.16)),
        d=float(rng.uniform(-0.12, 0.01)),
      )
    )

  results = []

  with ProcessPoolExecutor(max_workers=args.workers) as executor:
    for trial_number, gains in enumerate(candidates, start=1):
      worker_args = [
        (str(data_file), args.model_path, gains)
        for data_file in selected_files
      ]

      costs = list(
        executor.map(
          evaluate_segment,
          worker_args,
          chunksize=1,
        )
      )

      score = summarize(costs)

      row = {
        "p": gains.p,
        "i": gains.i,
        "d": gains.d,
        **score,
      }
      results.append(row)

      print(
        f"{trial_number:02d}/{len(candidates)} | "
        f"P={gains.p:.5f} "
        f"I={gains.i:.5f} "
        f"D={gains.d:.5f} | "
        f"lat={score['lataccel_cost']:.4f} "
        f"jerk={score['jerk_cost']:.4f} "
        f"total={score['total_cost']:.4f}"
      )

  results.sort(key=lambda row: row["total_cost"])

  output_path = Path("pid_tuning_results.csv")
  with output_path.open("w", newline="") as output_file:
    writer = csv.DictWriter(output_file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

  print("\nBest five candidates:")
  for result in results[:5]:
    print(
      f"P={result['p']:.6f}, "
      f"I={result['i']:.6f}, "
      f"D={result['d']:.6f}, "
      f"total={result['total_cost']:.4f}"
    )

  print(f"\nSaved all results to {output_path}")


if __name__ == "__main__":
  main()