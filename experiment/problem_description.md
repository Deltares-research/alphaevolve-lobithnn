# Lobith 48-hour Rhine discharge forecasting (PyTorch)

## Task

Improve a PyTorch deep-learning model that forecasts **hourly Rhine discharge
at Lobith** (the Netherlands, where the Rhine enters the country) for the
next **48 hours**, from the previous **240 hours** of observations at seven
stations:

| index | feature | meaning |
|---|---|---|
| 0 | `wesel_h` | water level at Wesel (closest upstream, about 1 day of travel time or less) |
| 1 | `dusseldorf_h` | water level at Düsseldorf |
| 2 | `koln_h` | water level at Köln |
| 3 | `andernach_h` | water level at Andernach |
| 4 | `koblenz_h` | water level at Koblenz (Moselle confluence) |
| 5 | `kaub_h` | water level at Kaub (furthest upstream) |
| 6 | `lobith_q` | discharge at Lobith (the target itself, observed) |

The input tensor `x` has shape `(batch, 240, 7)`, float32. It is standardised
with a StandardScaler fitted on the training period. The last time step is the
most recent hour. The model must return the **standardised** `lobith_q` for
hours t+1 … t+48, shape `(batch, 48)`. The harness converts predictions back
to m³/s.

## What you may change (EVOLVE block in `initial_program.py`)

- `build_model(lookback, horizon, n_features) -> torch.nn.Module`: the
  architecture.
- `get_training_config() -> dict`: `batch_size` (8–4096), `max_epochs`
  (capped at 100), `patience` (capped at 15), `grad_clip`, `scheduler_step`
  (`"epoch"` or `"batch"`), and any keys your own functions use.
- `configure_optimizer(model, cfg) -> (optimizer, scheduler | None)`: any
  `torch.optim` optimizer and LR scheduler. `ReduceLROnPlateau` is stepped on
  validation MAE.
- `loss_fn(pred, target) -> scalar tensor`: the training loss on standardised
  values.

Keep these four names and signatures. Helper classes and functions inside the
block are fine. Only `torch` (and `math`/`numpy`) may be imported.

## What is frozen (`harness.py`, `utils.py`)

- **Data and splits.** Train is 1997–2012 (sampled every 3rd hour during
  evolution). Validation is 2013–2015 and is used only for early stopping. The
  **selection period 2016–2018** is used for scoring; your code never sees
  it. The 2019–2021 test period is held out for the final report.
- **Training loop.**
  - Every epoch is followed by an eval-mode pass that computes validation MAE
    in m³/s.
  - **Early stopping on validation MAE, with the best weights restored.**
  - Hard caps of 100 epochs and patience 15.
  - A **wall-clock training budget** per candidate (30 minutes of training on a 4 GB
    laptop GPU, an NVIDIA RTX A1000). Training stops when the budget runs out,
    so slow models get fewer epochs.
- Non-finite loss or predictions, a wrong output shape, or running out of
  memory (4 GB) make the evaluation fail.

## Score (maximised)

```
score = -( mean_MAE + max(0, mean_abs_bias - tau) )
```

- `mean_MAE`: the MAE in m³/s on the selection period at each of the 48 lead
  times, averaged with equal weight.
- `mean_abs_bias`: the mean over the 48 lead times of |mean(sim − obs)|.
- `tau`: a guardrail calibrated from the seed model's bias plus 3 standard
  deviations of seed noise. Models whose bias is normal pay no penalty. Models
  that buy MAE with systematic bias are penalised one-for-one.

Secondary scores (reported, not used for selection): `neg_mean_mae_selection`,
`neg_mean_abs_bias_selection`, and `neg_mae_short` / `neg_mae_mid` /
`neg_mae_long` (lead times 1–6, 7–24 and 25–48 h).

## Feedback you receive per candidate

- MAE, bias and persistence MAE per lead time.
- NSE/KGE, and bias and MAE per flow regime (low / mid / high terciles).
- The full train and validation curves, for both the candidate's loss and MAE
  in m³/s.
- Training information: parameters, epochs, best epoch, stop reason, seconds
  per epoch.
- Overfitting diagnostics:
  - `overfit_flag`: validation rose for 5 or more epochs after its minimum
    while training kept improving.
  - `undertrained_flag`: still improving when stopped by the epoch cap or the
    time budget.

Use these signals. Overfitting calls for regularisation or a smaller model.
Being undertrained calls for faster convergence or a cheaper model.

## Domain hints

- Discharge is highly autocorrelated. At short leads, *persistence* (the last
  observed value) is a strong baseline that the model should beat.
- Upstream water levels carry the flood wave toward Lobith with travel times
  from hours to about 2 days, so they matter most for long leads.
- Peaks (floods) are rare but carry most of the squared error. MSE and MAE
  losses weight them very differently.

## Constraints

- Do not read files, the network, or environment variables. Do not use data
  other than the tensors passed in. Do not modify the harness, the metrics or
  global state of other modules.
- Predictions must be a deterministic function of the input window. No
  information from the future or from the evaluation periods may be used.
- Keep the model within 4 GB of GPU memory at the chosen batch size.
