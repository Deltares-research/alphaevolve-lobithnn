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
- **Per lead time** (1–48 h), the evolved models have lower MAE at every lead time and equal or higher NSE (to 4 decimals).
  - KGE is higher up to 36 h. At 48 h, `prog-nano-panther` and `prog-smart-platypus` stay above the seed,
    while `prog-porcelain-bonobo` and `prog-magenta-sloth` drop just below it. Both under-predict at 48 h;
    `prog-porcelain-bonobo` is also slightly under-dispersed.
  - Bias drifts with lead time for all models: the seed reaches +9 m³/s at 48 h, `prog-porcelain-bonobo`
    −8 m³/s and `prog-nano-panther` only −2.4 m³/s.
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

## Verification metrics per lead time

The averages above hide how skill changes over the 48-hour horizon. The figure shows all four metrics
for each lead time (line = mean over 3 seeds, band = range over the seeds). The tables give the values at
selected lead times.

![MAE, bias, NSE and KGE per lead time](figures/test_metrics_per_lead.png)

**MAE** [m³/s] (mean ± sd over 3 seeds)

| program | 1 h | 6 h | 12 h | 24 h | 36 h | 48 h |
|---|---|---|---|---|---|---|
| seed | 10.57 ± 0.25 | 12.10 ± 0.09 | 15.20 ± 0.47 | 21.44 ± 0.59 | 31.11 ± 0.43 | 47.84 ± 1.48 |
| prog-porcelain-bonobo | **8.68** ± 0.08 | **10.66** ± 0.12 | **12.90** ± 0.11 | **18.75** ± 0.14 | **27.48** ± 0.21 | **41.40** ± 0.36 |
| prog-nano-panther | 8.96 ± 0.04 | 10.83 ± 0.06 | 13.05 ± 0.24 | 18.82 ± 0.42 | 27.75 ± 0.26 | 42.80 ± 0.41 |
| prog-smart-platypus | 9.02 ± 0.39 | 10.83 ± 0.10 | 13.05 ± 0.14 | 19.19 ± 0.61 | 28.80 ± 1.10 | 43.75 ± 0.98 |
| prog-magenta-sloth | 9.30 ± 0.30 | 11.20 ± 0.28 | 13.69 ± 0.51 | 19.76 ± 0.40 | 28.63 ± 0.36 | 42.77 ± 0.58 |

**Bias (sim − obs)** [m³/s]

| program | 1 h | 6 h | 12 h | 24 h | 36 h | 48 h |
|---|---|---|---|---|---|---|
| seed | +1.99 | +0.64 | −0.48 | +1.14 | +5.46 | +9.28 |
| prog-porcelain-bonobo | −0.36 | −0.54 | −0.75 | −1.63 | −4.16 | −8.32 |
| prog-nano-panther | −1.24 | **−0.02** | +0.78 | −1.33 | **−1.43** | **−2.41** |
| prog-smart-platypus | +0.58 | +0.05 | −0.23 | −3.04 | −6.52 | −9.03 |
| prog-magenta-sloth | −1.24 | −1.09 | −2.67 | −4.80 | −7.66 | −12.30 |

**NSE** [–]

| program | 1 h | 6 h | 12 h | 24 h | 36 h | 48 h |
|---|---|---|---|---|---|---|
| seed | 0.9998 | 0.9997 | 0.9996 | 0.9988 | 0.9970 | 0.9921 |
| prog-porcelain-bonobo | 0.9999 | 0.9998 | 0.9997 | **0.9992** | **0.9976** | **0.9935** |
| prog-nano-panther | 0.9999 | 0.9998 | 0.9997 | 0.9991 | 0.9975 | 0.9931 |
| prog-smart-platypus | 0.9999 | 0.9998 | 0.9997 | 0.9991 | 0.9974 | 0.9930 |
| prog-magenta-sloth | 0.9999 | 0.9998 | 0.9996 | 0.9990 | 0.9973 | 0.9928 |

**KGE** [–]

| program | 1 h | 6 h | 12 h | 24 h | 36 h | 48 h |
|---|---|---|---|---|---|---|
| seed | 0.9968 | 0.9978 | 0.9931 | 0.9884 | 0.9897 | 0.9925 |
| prog-porcelain-bonobo | **0.9995** | **0.9994** | **0.9990** | **0.9977** | **0.9975** | 0.9916 |
| prog-nano-panther | 0.9989 | 0.9982 | 0.9979 | 0.9970 | 0.9967 | **0.9937** |
| prog-smart-platypus | 0.9993 | 0.9988 | 0.9981 | 0.9964 | 0.9950 | 0.9933 |
| prog-magenta-sloth | 0.9993 | 0.9991 | 0.9983 | 0.9969 | 0.9947 | 0.9891 |

Per-lead plots for each metric are in `figures/test_{mae,bias,nse,kge}_per_lead.png`; the tables are also
in [per_lead_table.md](per_lead_table.md).

**MAE.** The evolved models are better at **every** lead time.
- The absolute gain grows with lead time: −1.9 m³/s at 1 h, −2.7 at 24 h and −6.4 at 48 h (best model vs seed).
- The relative gain is fairly even, at 12–18%.
- The seed-to-seed spread of the evolved models is mostly much smaller than the seed's (for example ±0.36
  vs ±1.48 m³/s at 48 h).

**Bias.**
- The seed starts slightly high (+2 m³/s at 1 h), is near zero up to 24 h, then over-predicts more and
  more (+9 m³/s at 48 h).
- The evolved models are near zero up to about 12 h and then drift to under-prediction.
- `prog-nano-panther` stays within ±2.5 m³/s across the whole horizon. Its loss contains an explicit bias term.
- `prog-porcelain-bonobo` reaches −8 m³/s at 48 h, and `prog-magenta-sloth` −12 m³/s.

**NSE.** NSE falls from about 0.9998 at 1 h to about 0.993 at 48 h for all models. Values are very
close to 1 because hourly Rhine discharge has a large variance relative to the error. The ranking
matches MAE, and the gap widens with lead time (0.9921 seed vs 0.9935 best at 48 h).

**KGE.** KGE combines correlation r, the variability ratio α = σ_sim/σ_obs, and the bias ratio β =
μ_sim/μ_obs. Decomposing it with the saved predictions explains the curves:
- **Seed.** KGE dips to 0.988 around 24 h. The cause is **variability (α)**, not correlation: its forecasts
  exaggerate the hydrograph's swings by 0.7–1.2% at 12–36 h. By 48 h α returns to about 1, so KGE recovers
  even though r and bias get worse.
- **The two best evolved models.** `prog-porcelain-bonobo` and `prog-nano-panther` keep α within ±0.25% up
  to 36 h. All evolved models keep KGE at about 0.995 or higher up to 36 h.
- **At 48 h.** `prog-porcelain-bonobo` becomes slightly *under*-dispersed (α −0.65%) and under-predicts
  (β −0.4%). Its KGE (0.9916) therefore drops just below the seed's (0.9925), despite clearly better MAE
  and NSE.
- **`prog-nano-panther`** keeps α near 1 at every lead time and has the best KGE at 48 h (0.9937).

## Bias by flow regime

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
  most stable across seeds. Appendix B adds a bias term to its loss by hand. That roughly halves the bias
  with no clear change in MAE, so it is the preferred variant when bias matters.
- **For flood-critical use,** compare its high-flow under-prediction against `prog-nano-panther`, which is
  slightly less accurate but has the flattest bias over lead time (see also Appendix B).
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

## Appendix A: How the two best evolved models work

Source code: [prog-nano-panther.py](programs/run2/prog-nano-panther.py) and
[prog-porcelain-bonobo.py](programs/run2/prog-porcelain-bonobo.py).

### A.1 What both share: forecast the change, not the level

The input is the same as the seed's: `x` with shape (batch, 240, 7), the last 240 hours of six upstream
water levels plus Lobith discharge (feature 6), all standardised. The output is the standardised Lobith
discharge for the next 48 hours.

The key change from the seed is the output:

```
seed:    q̂(t+1…t+48) = network(x)
evolved: q̂(t+1…t+48) = q_last + network(features)   # q_last = x[:, -1, 6], the discharge observed now
```

- **Why it helps.** Hourly discharge at Lobith changes slowly. The seed's LSTM has to rebuild the current
  level (around 2000 m³/s) from the 240-hour sequence, and small errors there appear at every lead time.
  The evolved models start from the observed value and only predict the 48-hour change, a much smaller and
  better-behaved quantity.
- **Why the addition is valid.** The target and the input's Lobith column are standardised with the same
  scaler, so adding them in standardised units is consistent.
- **Inputs relative to now.** Both models also express the inputs relative to the current state:
  `x − x[:, -1]` means "how much higher or lower was each gauge k hours ago than it is now". This directly
  encodes rising and falling limbs: if Kaub or Koblenz has risen sharply in the last day, a wave is on its
  way to Lobith.

### A.2 prog-porcelain-bonobo: a small MLP on a two-resolution snapshot

No recurrence. The model builds a fixed feature vector and passes it through a small fully connected
network.

```
last   = x[:, -1, :]                         # current values of all 7 series            →   7
diff   = x − last                            # whole 240 h window relative to now
recent = diff[:, -48:, :]                    # last 48 h at hourly resolution (48 × 7)   → 336
coarse = diff averaged in 6-hour blocks      # all 240 h at 6-h resolution (40 × 7)      → 280
feats  = [last, recent, coarse]                                                          → 623

Δ = Linear(623→256) → GELU → Dropout 0.1 → Linear(256→256) → GELU → Dropout 0.1 → Linear(256→48)
q̂ = q_last + Δ
```

- **Two time resolutions.** The last two days, where the incoming wave sits, are kept hourly. The older 8
  days are compressed to 6-hour averages, which capture the slower background state of the basin.
- **The current absolute levels (`last`) are included.** The network can then learn level-dependent
  behaviour: flood waves travel and attenuate differently at high and low water.
- **The output layer is zero-initialised.** At the start of training Δ = 0, so the model begins as exactly
  persistence and only learns corrections. That gives very stable training.
- **Training.** Loss: plain MAE (the seed used MSE). Optimiser: AdamW (lr 1e-3, weight decay 1e-3).
  The learning rate is halved after 4 epochs without improvement in validation MAE.
- **Size.** 237,872 parameters (fewer than the seed's 283,696). About 1.3 s per epoch, about 1 minute per
  full training.

### A.3 prog-nano-panther: a GRU on engineered lag differences

A recurrent model, but fed hand-crafted, hydrologically meaningful features.

```
features per hour (7 × 7 = 49 channels):
  x                          absolute values
  x − x_now                  relative to now
  x(t) − x(t−k), k = 1, 3, 6, 12, 24 h    rates of change at 5 time scales

GRU (2 layers, 256 units, dropout 0.25) over the LAST 96 h only

summary vector (1,872):
  final hidden state of both GRU layers                         2 × 256
  top-layer GRU output at about 6, 12, 24 and 48 h before now   4 × 256
  last 24 h of (x − x_now) and the 1-h differences, flattened   24 × 7 × 2

Δ = LayerNorm → Dropout 0.25 → Linear(1872→256) → GELU → Dropout 0.25 → Linear(256→48)
q̂ = q_last + Δ
```

- **Multi-scale rates of change.** The 1–24 h difference channels give the GRU the rise and fall rates
  directly, so it does not have to compute them itself.
- **Only the last 96 h go into the GRU.** That is shorter and faster than 240 h. The 24-hour differences
  still carry information from up to about 120 h back.
- **"Memory snapshots".** Taking the GRU's state from about 6, 12, 24 and 48 h ago, not only the final
  state, lets the head compare the system's state then and now. Roughly, it can line up "what Kaub did
  24 h ago" with "what Lobith will do in 24 h".
- **Loss with a bias term:** `loss = MAE + 0.1 × mean over lead times of |mean error over the batch|`.
  The second term penalises systematic over- or under-prediction at each lead time. This explains why its
  bias stays within ±2.5 m³/s across all 48 hours, the flattest of all the evolved models.
- **Training.** AdamW (lr 1e-3, weight decay 1e-3) with ReduceLROnPlateau (halving after 3 epochs, minimum
  1e-5), and heavier dropout (0.25).
- **Size.** 1,126,096 parameters. About 21 s per epoch, about 9 minutes per full training.

### A.4 Comparison

| | prog-porcelain-bonobo | prog-nano-panther |
|---|---|---|
| Encoder | none: fixed two-resolution snapshot + MLP | 2-layer GRU over 96 h of lag-difference features |
| History used | full 240 h (hourly for the last 48 h, 6-hourly before that) | 96 h directly, about 120 h through the lags |
| Loss | MAE | MAE + 0.1 × per-lead bias penalty |
| Params / training time | 0.24M / about 1 min | 1.13M / about 9 min |
| Test MAE (2019–2021) | **21.08 ± 0.15** | 21.39 ± 0.13 |
| Bias at 48 h | −8.3 m³/s | **−2.4 m³/s** |
| Overfitting | none visible | overfits after about epoch 11; early stopping restores the best epoch |

**Interpretation.**
- **Persistence anchoring and relative inputs do most of the work.** With those in place, a simple MLP is
  enough. The extra capacity of the GRU mainly adds overfitting risk, and its slightly worse test MAE
  reflects that.
- **`prog-nano-panther`'s advantage is its explicit bias term**, not its architecture.
- **A natural next step** is therefore to give `prog-porcelain-bonobo` the same bias term in its loss.

## Appendix B: Manual follow-up, prog-porcelain-bonobo with a bias-penalty loss

> **This variant was made by hand, not by AlphaEvolve.** It tests the next step suggested in Appendix A.
> It was designed *after* the test results above were seen. Its test score is therefore not a fully
> independent held-out estimate, so it was also checked on the 2016–2018 selection period (B.4).

### B.1 Change

Identical to `prog-porcelain-bonobo` (same architecture, features, optimiser and training settings) except
for the loss. It uses the bias term from `prog-nano-panther`:

```python
def loss_fn(pred, target):
  mae = torch.mean(torch.abs(pred - target))
  bias_penalty = torch.mean(torch.abs(torch.mean(pred - target, dim=0)))  # |mean error| per lead time, averaged
  return mae + 0.1 * bias_penalty
```

Program: [programs/final/prog-porcelain-bonobo-biasloss.py](programs/final/prog-porcelain-bonobo-biasloss.py).
It was trained with exactly the final-evaluation protocol: train 1997–2015 on all hourly windows,
early-stop on 2016–2018, score once on 2019–2021, seeds 2255, 1 and 2.
All 3 runs stopped through early stopping (best epochs 35–40), with no overfit or undertrained flag.
Training takes about 1 minute, as for the original.

### B.2 Test results (2019–2021)

| Program | Test MAE (mean ± sd) | Mean bias | Mean \|bias\| | Bias at 48 h | Bias low / mid / high flow | Mean KGE | KGE at 48 h |
|---|---|---|---|---|---|---|---|
| seed | 24.19 ± 0.34 | +3.02 | 3.32 | +9.28 | +1.2 / +2.8 / +5.1 | 0.9917 | 0.9925 |
| prog-porcelain-bonobo | 21.08 ± 0.15 | −2.66 | 2.66 | −8.32 | +1.2 / −6.1 / −3.1 | 0.9974 | 0.9916 |
| **prog-porcelain-bonobo-biasloss** | **21.01 ± 0.04** | −1.36 | **1.43** | −4.50 | +1.6 / −4.6 / **−1.1** | **0.9979** | 0.9927 |
| prog-nano-panther | 21.39 ± 0.13 | **−1.03** | 1.62 | **−2.41** | −0.2 / −1.4 / −1.5 | 0.9972 | **0.9937** |

![Variant: metrics per lead time](figures/appendix_prog-porcelain-bonobo-biasloss_metrics_per_lead.png)

![Variant: bias by flow regime](figures/appendix_prog-porcelain-bonobo-biasloss_bias_by_regime.png)

### B.3 Per lead time (test, mean over 3 seeds)

| Lead time | 1 h | 6 h | 12 h | 24 h | 36 h | 48 h |
|---|---|---|---|---|---|---|
| MAE, original | 8.68 | 10.66 | 12.90 | 18.75 | 27.48 | 41.40 |
| MAE, **biasloss** | **8.61** | **10.59** | **12.84** | **18.67** | **27.40** | **41.22** |
| Bias, original | −0.36 | −0.54 | −0.75 | −1.63 | −4.16 | −8.32 |
| Bias, **biasloss** | −0.16 | −0.38 | −0.43 | −0.63 | −2.16 | −4.50 |
| NSE, original | 0.9999 | 0.9998 | 0.9997 | 0.9992 | 0.9976 | 0.9935 |
| NSE, **biasloss** | 0.9999 | 0.9998 | 0.9997 | 0.9992 | 0.9976 | 0.9936 |
| KGE, original | 0.9995 | 0.9994 | 0.9990 | 0.9977 | 0.9975 | 0.9916 |
| KGE, **biasloss** | 0.9996 | 0.9994 | 0.9990 | 0.9983 | 0.9979 | 0.9927 |

All values, including the seed and `prog-nano-panther`, are in
[appendix_prog-porcelain-bonobo-biasloss_per_lead_table.md](appendix_prog-porcelain-bonobo-biasloss_per_lead_table.md).

### B.4 Check on the selection period (2016–2018)

The protocol is the same as during evolution (train 1997–2012 at stride 3, early stopping on 2013–2015),
with 3 seeds each. Raw results: [appendix_biasloss_selection_check.json](appendix_biasloss_selection_check.json).

| Program | Selection MAE (mean ± sd) | Mean bias | Mean \|bias\| | Bias at 48 h | Mean KGE |
|---|---|---|---|---|---|
| prog-porcelain-bonobo | **21.69 ± 0.24** | −1.87 | 2.18 | −6.73 | 0.9970 |
| prog-porcelain-bonobo-biasloss | 22.04 ± 0.24 | **−0.54** | **0.63** | **−2.69** | **0.9977** |

### B.5 Conclusion

- **The bias term reliably reduces bias.** It does so on both independent periods:
  - mean |bias| falls by a factor of 1.9 on test and 3.5 on selection;
  - the 48 h under-prediction is roughly halved (−8.3 → −4.5 m³/s on test, −6.7 → −2.7 on selection);
  - high-flow bias on test improves from −3.1 to −1.1 m³/s;
  - KGE improves on both periods. At 48 h on test it is now above the seed's (0.9927 vs 0.9925).
- **The effect on MAE is small and not consistent in sign:** −0.07 m³/s on test, +0.35 m³/s on selection.
  Treat the MAE as unchanged, within about ±0.4 m³/s.
- **The variant trains more reproducibly on test:** seed spread ±0.04 vs ±0.15 m³/s.
- **Compared with `prog-nano-panther`.** The variant matches or beats its mean |bias| at about 1/9 of the
  training time, but `prog-nano-panther` still has the flattest bias at long lead times (−2.4 m³/s at 48 h)
  and the best 48 h KGE. The variant also still under-predicts mid flows (−4.6 m³/s).
- **Recommendation.** If low bias matters as much as MAE, use `prog-porcelain-bonobo-biasloss` as the
  operational baseline. Only the weight 0.1 was tested. A larger weight (0.2–0.3), or a bias term per
  flow regime, may reduce the remaining long-lead and mid-flow under-prediction. That should be tuned on
  the selection period, not the test period.
