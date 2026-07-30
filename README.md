@'
# comma Controls Challenge v2 — Preview-Augmented PID Controller

This repository contains my solution to the comma Controls Challenge v2.

I developed a legitimate online lateral controller that uses the vehicle state and
provided future reference plan at each timestep. It does not use route lookup,
precomputed action replay, simulator modification, or other leaderboard exploits.

## Controller

The final controller is a **CMA-ES-tuned preview-augmented PID controller with
feedforward compensation**.

It combines:

- PID feedback on lateral-acceleration tracking error
- Feedforward from the requested lateral acceleration
- Road-roll compensation
- Target preview at approximately 0.2, 0.5, and 1.0 seconds
- A short-horizon average of the future target
- Speed-dependent feedback and feedforward terms
- A longitudinal-acceleration interaction term
- Previous-action feedback

Unlike model predictive control, this controller does not solve an optimization
problem online. It applies a fixed control law whose gains were optimized offline.

## Results

Local 100-segment benchmark:

| Controller | Average total cost |
|---|---:|
| Tuned PID baseline | 80.72 |
| Preview-augmented PID | 43.10 |

Final controller metrics:

| Metric | Result |
|---|---:|
| Average lateral-acceleration cost | 0.5044 |
| Average jerk cost | 17.88 |
| Average total cost | 43.10 |
| Median total cost | 41.89 |
| P90 total cost | 72.97 |
| P95 total cost | 83.21 |
| Worst segment | 107.74 |

This represents approximately a **46.6% reduction in average total cost** relative
to the tuned PID baseline.

## Optimization

The controller gains were optimized using CMA-ES.

CMA-ES was a useful fit because:

- the controller has a relatively small continuous parameter vector,
- the full simulator rollout is effectively a black-box objective,
- analytical gradients through the complete evaluation were not available,
- the objective contains a tradeoff between tracking accuracy and jerk.

Training and validation routes were sampled separately to check whether improvements
generalized beyond the routes used during optimization.

## Running the Controller

Install the project requirements using Python 3.11:

```powershell
pip install -r requirements.txt