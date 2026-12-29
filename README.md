# alphaevolve-lobithnn

This repo uses [AlphaEvolve on Google Cloud](https://github.com/Google-Cloud-AI/alphaevolve-on-googlecloud)
to evolve the deep-learning model and training recipe of **LobithNN**, a 48-hour forecaster of Rhine
discharge at Lobith. Training runs on a laptop GPU with PyTorch. Every training run is tracked in MLflow.

It replaces an earlier tryout. That tryout trained on 256 windows for 3 epochs on CPU and scored on 64 test
windows, so its reported gains are not reliable. This version adds:

| Topic | How it is handled |
|---|---|
| Proper training | Full 1997–2012 training set (every 3rd hourly window during evolution, all windows for the final retrain), up to 100 epochs, on the GPU (RTX A1000, CUDA, native Windows). |
| Overfitting | Early stopping on validation MAE (m³/s) with best-weight restore is enforced by the frozen harness. Every run logs train and validation curves for both the training loss and MAE (eval mode), plus automatic `overfit_flag` and `undertrained_flag`. |
| No test leakage | Four time periods: train 1997–2012, validation 2013–2015 (early stopping), **selection 2016–2018** (evolution score, never seen by candidates), **test 2019–2021** (final report only). |
| Bias | The primary score is mean MAE over the 48 lead times plus a bias guardrail: `score = −(MAE + max(0, mean\|bias\| − τ))`, with τ calibrated from the seed's bias noise. Bias is also reported per lead time and per flow regime. |
| Tracking | MLflow (local SQLite) logs one run per candidate: curves, per-lead metrics, code, plots. |

## Layout

```
experiment/            AlphaEvolve experiment directory (passed as --program-dir)
  initial_program.py   seed: PyTorch port of the notebook LSTM, inside the EVOLVE block
  harness.py           FROZEN data / training loop / scoring / MLflow (context for the LLM)
  utils.py             FROZEN copy of the original LobithNN src/utils.py
  evaluator.py         ae evaluator (stdlib shim; runs harness.py in the repo .venv on the GPU)
  calibration.json     active bias guardrail tau + time budget (written after calibration)
  problem_description.md, .evolve/   experiment spec for the LLM / skills
  tests/               pytest (synthetic data, CPU)
scripts/               check_gpu, parity_tf / parity_torch, calibrate_baseline, final_retrain, report_metrics
reference/tf_original/ original Keras notebook + utils (reference only)
results/               reports, figures, calibration and final results
.claude/skills/        AlphaEvolve skills (installed with `ae skills install --dest .claude/skills`)
```

## Setup (Windows, PowerShell)

```powershell
uv sync                                   # Python 3.12 + CUDA 12.8 PyTorch wheels
copy ..\Lobithnn\data\bfg_allstation_19810101_20220101.csv data\
uv run python scripts/check_gpu.py        # expect: cuda: True, NVIDIA RTX A1000 Laptop GPU
uv run pytest                             # synthetic data, CPU, about 30 s
```

The `ae` CLI is installed separately (`uv tool install ...`, see the AlphaEvolve repo) and authenticated with gcloud.

## Workflow

1. **Parity.** `scripts/parity_tf.py` runs the original Keras recipe. TensorFlow 2.11 and later has no GPU
   support on native Windows, so run it in WSL2 (about 43 s/epoch on the GPU, versus about 7 min/epoch on CPU):

   ```bash
   # in WSL Ubuntu, one-time: uv venv -p 3.12 ~/venvs/tf-gpu && VIRTUAL_ENV=~/venvs/tf-gpu uv pip install "tensorflow[and-cuda]==2.18.*" pandas scipy scikit-learn
   cd /mnt/c/<path>/alphaevolve-lobithnn
   TF_GPU_ALLOCATOR=cuda_malloc_async TF_FORCE_GPU_ALLOW_GROWTH=true ~/venvs/tf-gpu/bin/python scripts/parity_tf.py
   ```

   Without the async allocator, TF under WSL caps itself at about 1.7 GB and runs out of memory.
   `uv run python scripts/parity_torch.py` runs the PyTorch port with the same split and recipe.
   Results go to `results/parity.md`.
2. **Calibration.** `uv run python scripts/calibrate_baseline.py` runs the seed with 3 seeds, a 100-epoch
   variant and a stride-1 variant. It proposes τ and a time budget in `results/calibration.md`. Copy the
   agreed values into `experiment/calibration.json`.
3. **Evolution.** These commands follow the `alpha_evolve_runner` skill:

   ```powershell
   $env:LOBITHNN_REPO = (Get-Location).Path
   $env:LOBITHNN_AE_EXPERIMENT = "<nickname>"      # optional MLflow tag
   ae --json program evaluate --program-dir experiment --evaluator experiment/evaluator.py --backend local
   ae --json experiment create ...  ;  ae --json experiment start ... --program-dir experiment
   ae experiment run <nickname> --evaluator experiment/evaluator.py --backend local --timeout 1800 --dashboard <nickname>-dashboard.md
   ```

   Each candidate trains in a fresh process at concurrency 1, because there is one GPU. Its log and result
   go to `runs/<run-id>/`.
4. **Final evaluation.** `uv run python scripts/final_retrain.py --programs results/programs/*.py`
   retrains on 1997–2015 at stride 1, early-stops on 2016–2018, and scores the 2019–2021 test period once,
   with 3 seeds per program. `uv run python scripts/report_metrics.py` then writes the figures and
   `results/final_table.md`.

## MLflow

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The experiments are `lobithnn/parity`, `lobithnn/calibration`, `lobithnn/evolution` (one run per AlphaEvolve
candidate) and `lobithnn/final`. Each run has a `learning_curves.png` (training loss and MAE, train vs
validation), per-lead metrics, the epoch history and the candidate source.

## Environment variables (harness)

| Variable | Default | Meaning |
|---|---|---|
| `LOBITHNN_REPO` | – | Repo path; needed because `ae` copies `evaluator.py` to a temp workspace |
| `LOBITHNN_PHASE` | `evolution` | `evolution`, `final` or `parity` |
| `LOBITHNN_TRAIN_STRIDE` | 3 (evolution), 1 (otherwise) | training-window stride |
| `LOBITHNN_TIME_BUDGET_S` | from `calibration.json` | wall-clock training budget |
| `LOBITHNN_BIAS_TAU` | from `calibration.json` | bias guardrail threshold (`none` turns it off) |
| `LOBITHNN_DATA_PATH` | `data/…csv` | data CSV |
| `MLFLOW_TRACKING_URI` | `sqlite:///<repo>/mlflow.db` | MLflow store |
| `LOBITHNN_MLFLOW` | 1 | set to 0 to turn MLflow off |
