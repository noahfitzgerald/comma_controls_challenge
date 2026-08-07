# comma Controls Challenge v2 — Offset-Free LPV-ARX MPC

My submission to the [comma Controls Challenge v2](https://github.com/commaai/controls_challenge).

This repository contains a standalone model-predictive controller based on an independently identified LPV-ARX dynamics model. The scoring controller does not import, blend with, or fall back to PID or `preview_ff`.

## Verified Result

Evaluated across all 5,000 challenge routes:

| Controller | Lataccel Cost | Jerk Cost | Total Cost |
|---|---:|---:|---:|
| PID baseline | 1.715 | 25.606 | 111.345 |
| LPV-ARX MPC | 0.844 | 19.316 | **61.519** |

The complete generated evaluation is available in [report.html](report.html).

## Method

### Independent System Identification

The dynamics model was fitted using approximately 6,000,000 transitions collected across 5,000 routes and three independent excitation trajectories per route.

The identification controller generated smooth multisine and correlated-random steering excitation at amplitudes of 0.30, 0.70, and 1.20. It did not use the target trajectory or another scoring controller.

### LPV-ARX Dynamics Model

The 34-feature model predicts changes in lateral acceleration using:

- Five lateral-acceleration lags
- Five steering-action lags
- Output and action differences
- Road-roll lateral acceleration
- Vehicle speed and longitudinal acceleration
- Speed-dependent interaction terms

Held-out route validation:

| Metric | Persistence | LPV-ARX |
|---|---:|---:|
| One-step RMSE | 0.079398 | **0.055456** |
| Ten-step RMSE | 0.439907 | **0.159978** |

### Model-Predictive Controller

At every controlled timestep, the controller:

1. Constructs a ten-step affine prediction model.
2. Minimizes predicted tracking error, lateral-acceleration jerk, steering rate, and steering magnitude.
3. Enforces steering and steering-rate constraints.
4. Applies the first optimized action.
5. Updates an offset-free disturbance estimate from the measured response.

The optimization uses the challenge's 50:1 tracking-to-jerk weighting with additional steering-rate regularization for robustness.

## Important Files

- `controllers/lpv_mpc.py` — standalone scoring controller
- `excitation_lpv_arx_model.npz` — fitted dynamics model
- `collect_excitation_data.py` — identification-data collector
- `fit_excitation_lpv_arx.py` — model-fitting and validation script
- `excitation_lpv_arx_summary.json` — validation summary
- `report.html` — verified 5,000-route evaluation

The generated identification dataset is excluded from Git because it can be reproduced using the included collection script.

## Reproduce the Evaluation

Python 3.11 is recommended.

```powershell
pip install -r requirements.txt

python eval.py `
  --model_path ./models/tinyphysics.onnx `
  --data_path ./data `
  --num_segs 5000 `
  --test_controller lpv_mpc `
  --baseline_controller pid
```