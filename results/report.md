# LobithNN × AlphaEvolve: final report

*48-hour discharge forecast for the Rhine at Lobith. PyTorch, trained on a laptop GPU. December 2026.*

## Summary

- AlphaEvolve improved the LobithNN deep-learning forecaster. On the **held-out test period 2019–2021**:
  - The best evolved model, `prog-porcelain-bonobo`, has a mean MAE over the 48 lead times of
    **21.08 ± 0.15 m³/s**.
  - The properly trained seed model (the original LSTM architecture) has **24.19 ± 0.34 m³/s**.
  - That is **−3.1 m³/s (−13%)**, about 9× the seed-to-seed spread (mean ± sd over 3 training seeds).
- **All four evolved models retrained** beat the seed by 2.1–3.1 m³/s, at every lead time.
- **The winner is also cheaper.** It is a 0.24M-parameter MLP (the seed has 0.28M) that trains in about
  1 minute, versus 16 minutes for the seed.
- **Bias stays small.** All evolved models have mean |bias| ≤ 5.5 m³/s (the seed has 3.3). The two best are
  at 1.6–2.7 m³/s.
- **The key ideas.** The evolved models predict the *change* from the last observed discharge rather than
  the level. They describe the upstream gauges as differences relative to now at several time scales.
  And they train with an MAE loss instead of MSE.

## Experiment design

This replaces an earlier tryout that trained on 256 windows for 3 epochs on CPU and scored on 64 test windows.

| Aspect | Setup |
|---|---|
| Data | BfG hourly data 1997–2021. Inputs: 240 h of water level at Wesel, Düsseldorf, Köln, Andernach, Koblenz and Kaub, plus discharge at Lobith. Target: Lobith discharge for the next 48 h. |
| Splits | train 1997–2012 · validation 2013–2015 (early stopping) · **selection 2016–2018** (evolution score) · **test 2019–2021** (this report only). Candidate code never sees the selection or test data. |
| Seed program | LSTM(256) → Dropout(0.1) → Dense(48), MSE loss, Adam with step learning rate. Ported to PyTorch and verified against the original Keras model ([parity.md](parity.md)). Trained properly: up to 100 epochs with early stopping, patience 15. |
| What evolves | Architecture, training configuration, optimiser and learning-rate schedule, and loss function. |
| Frozen harness | Mandatory early stopping on validation MAE (m³/s) with the best weights restored, a cap of 100 epochs, a 30-min training budget, and automatic overfit/undertrained flags. |
| Score | −(mean MAE over 48 lead times + max(0, mean \|bias\| − τ)), with τ = 17.4 m³/s calibrated from seed noise. The bias penalty never triggered. |
| Search | Pilot `exp-melodic-petrel` (10 programs), then `exp-vagabond-jaguar` (50 programs, gemini-4-argon, concurrency 5): 54 candidates evaluated, 45 successful. |
| Final evaluation | The top 4 evolved programs, chosen for speed and score (the 2nd-ranked program was too slow), plus the seed. Each was retrained 3× (seeds 2255/1/2) on 1997–2015 using every hourly window, early-stopped on 2016–2018, and scored once on 2019–2021. |
| Tracking | MLflow (`mlflow.db`): one run per candidate and retrain, with learning curves, per-lead metrics and code. |

## Results on the test period (2019–2021)

| Program | Test MAE (mean ± sd) | 1–6 h | 7–24 h | 25–48 h | Mean bias | NSE | KGE | Params | Training time |
|---|---|---|---|---|---|---|---|---|---|
| **seed (LSTM)** | 24.19 ± 0.34 | 11.42 | 16.92 | 32.83 | +3.02 | 0.9979 | 0.9917 | 0.28M | 16 min |
| **prog-porcelain-bonobo** | **21.08 ± 0.15** | **9.89** | **14.55** | **28.77** | −2.66 | **0.9984** | **0.9974** | 0.24M | **1 min** |
| prog-nano-panther | 21.39 ± 0.13 | 10.15 | 14.64 | 29.26 | **−1.03** | 0.9983 | 0.9972 | 1.13M | 9 min |
| prog-smart-platypus | 21.93 ± 0.51 | 10.06 | 14.79 | 30.26 | −3.19 | 0.9982 | 0.9963 | 1.18M | 10 min |
| prog-magenta-sloth | 22.09 ± 0.22 | 10.51 | 15.42 | 29.99 | −5.30 | 0.9981 | 0.9961 | 1.34M | 10 min |

Persistence (the last observed value held constant) has a test MAE of 94.0 m³/s. All models are 74–78% better than persistence.

![MAE per lead time](figures/test_mae_per_lead.png)

The evolved models are better at every lead time, and most of all at long lead times.
- At **1 h**: 10.6 → 8.7 m³/s.
- At **24 h**: 21.4 → 18.7 m³/s.
- At **48 h**: 47.8 → 41.4 m³/s.

## Bias

![Bias per lead time](figures/test_bias_per_lead.png)

![Bias by flow regime](figures/test_bias_by_regime.png)

- **Direction.** The seed **over-predicts**, increasingly with lead time (about +9 m³/s at 48 h), and most
  at high flow (+5.1). The evolved models instead **under-predict** slightly, also increasingly with lead time.
- **prog-nano-panther** has the smallest and flattest bias (−1.0 m³/s on average, −1.5 at high flow). Its
  loss includes an explicit bias term.
- **prog-porcelain-bonobo** is unbiased at low flow (+1.2) but under-predicts mid and high flows (−6.1 and
  −3.1). This is worth checking further if peak flows matter most.
- **prog-magenta-sloth** has the largest bias (−7.7 m³/s at high flow, −12 at 48 h).
- **The guardrail** (τ = 17.4 m³/s) never triggered. Bias is reported, not optimised, except where
  candidates chose to add it to their own loss.

## Training behaviour and overfitting

![Learning curves](figures/final_learning_curves.png)

- **Early stopping was effective.**
  - All 15 retrain runs stopped through early stopping.
  - None hit the epoch cap or the time budget, and none was flagged undertrained.
  - The restored best weights were used for scoring.
- **The GRU models overfit fast.** With every hourly window (3× more steps per epoch than during
  evolution), they peak at epochs 7–14, after which train MAE keeps falling while validation MAE rises.
  Early stopping restores the peak.
- **The small MLP (`prog-porcelain-bonobo`) does not overfit.** Train and validation curves stay together
  and no overfit flag was raised.
- **The seed is the noisiest.** Its validation curve oscillates (MSE loss), which is also why its
  single-seed scores during evolution varied by about 3.6 m³/s.
- **No overfitting to the selection period.** Each evolved program's test MAE is within 0.5 m³/s of its
  single-seed evolution score (selection 21.1–21.7 vs test 21.1–22.1).

## Interpretation

1. **Persistence residual.** Predicting `last_q + Δ` removes the need to rebuild the current discharge level
   from the input sequence. The gain is largest at short lead times.
2. **Relative, multi-scale upstream features.** The models use the upstream hydrographs relative to the
   current value, both hourly (last 48 h) and pooled or lag-differenced over 6–24 h. These encode the
   travel time of the flood wave from Kaub to Wesel and drive the long-lead gain.
3. **MAE-type losses** match the objective and do not let floods dominate the fit.
4. **A small MLP is sufficient.** Once the inputs are expressed this way, recurrence adds no accuracy here.
   The RNN-free model is the most accurate, the most stable across seeds, and 15× faster to train than the
   seed.

## Limitations

- **Statistical power.** Evolution scores are single-seed with about ±2–3 m³/s of noise, so the evolution
  ranking among the top programs is not meaningful. The retrain used 3 seeds per program: enough to
  separate the seed from the evolved models, but the differences among the evolved models (0.3–1.0 m³/s)
  are only partly resolved.
- **One test period** of 3 years (2019–2021). Its peak discharge (7,385 m³/s after spike removal) is well
  below the training maximum (9,487 m³/s), so behaviour in large floods is not established.
- **Speed bias in the search.** The search ran on a laptop GPU with a 30-min training budget, which
  favours fast models. Slow recurrent models (for example `prog-wealthy-shrew`, 2nd in evolution) were
  under-explored and left out of the retrain.
- **Single-station target, deterministic.** No uncertainty or ensemble forecast was evaluated.

## Recommendation

- **Adopt `prog-porcelain-bonobo` as the new baseline.** It is the most accurate, cheapest to train and
  most stable across seeds.
- **For flood-critical use,** compare its high-flow under-prediction against `prog-nano-panther`, which is
  slightly less accurate but has the lowest bias. Consider adding a bias term to the MLP's loss.
- **Next experiment:** evolve from `prog-porcelain-bonobo`, and score the average over 2–3 seeds (or a
  longer selection period) to reduce selection noise. That is affordable now that a candidate trains in
  about 1 minute.

## Reproduction

- Code and harness: this repository (`experiment/`, `scripts/`). See the [README](../README.md).
- Programs:
  - Evolved programs: [programs/run2/](programs/run2/).
  - Final retrain set: [programs/final/](programs/final/).
  - Raw results: [final_results.json](final_results.json).
- Evolution report: [experiment_report.md](experiment_report.md) and an interactive
  [experiment_report.html](experiment_report.html).
- Calibration and pilot: [calibration.md](calibration.md) and [pilot_review.md](pilot_review.md).
- Commands:
  - `uv run python scripts/final_retrain.py --programs "results/programs/final/*.py" --seeds 2255,1,2`
  - `uv run python scripts/report_metrics.py`
