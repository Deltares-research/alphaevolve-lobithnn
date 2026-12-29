# Pilot review: exp-melodic-petrel (2026-12-28)

**Setup:**

| Setting | Value |
|---|---|
| Model | gemini-4-argon |
| AE concurrency | 2 |
| Max programs | 10 (11 candidates generated) |
| Evaluation | local, one candidate at a time on the RTX A1000 |
| Training | stride 3, early stopping on validation MAE |
| Time budget | 900 s per candidate |
| Bias guardrail | τ = 17.44 m³/s |
| Scoring period | **selection, 2016–2018** (the test period has not been touched) |

## Results

Seed (properly trained LSTM): **25.21 m³/s**. Seed noise across random seeds: ±0.56 m³/s.

| Program | Family | MAE | bias | short / mid / long | params | s/epoch | best/run | stop | flags |
|---|---|---|---|---|---|---|---|---|---|
| **prog-keen-wolverine** | persistence-anchored multi-scale MLP + spatio-temporal (Tucker) branch | **21.94** | +0.43 | 9.9 / 15.0 / 30.1 | 1.93M | 2 | 59/60 | epoch cap | undertrained* |
| prog-resolute-labrador | same family, 85 epochs | 22.54 | +0.30 | 10.0 / 15.3 / 31.1 | 3.50M | 2 | 82/85 | epoch cap | – |
| prog-real-iguana | persistence-anchored multi-scale MLP | 22.95 | +1.18 | 10.3 / 15.6 / 31.6 | 1.20M | 2 | 40/55 | early stop | – |
| prog-intrepid-goldfish | GRU forecaster | 23.14 | −2.67 | 10.5 / 15.9 / 31.7 | 0.62M | 59 | 15/16 | budget | undertrained |
| prog-ethereal-raven | advection router + Conv + GRU | 23.60 | −2.86 | 10.9 / 16.0 / 32.5 | 0.95M | 130 | 5/7 | budget | – |
| prog-mauve-cockatoo | seed LSTM, L1 loss, AdamW, ReduceLROnPlateau | 23.63 | +2.65 | 11.2 / 16.7 / 31.9 | 0.28M | 9 | 53/68 | early stop | overfit (restored) |
| prog-strict-limpet | kinematic Conv + GRU | 23.92 | +0.89 | 11.4 / 16.7 / 32.5 | 1.37M | 127 | 4/8 | budget | – |
| seed (prog-dainty-doberman) | LSTM(256), MSE | 25.21 | +5.85 | 14.2 / 17.3 / 33.9 | 0.28M | 9 | 36/51 | early stop | overfit (restored) |
| prog-romantic-boobook | kinematic wave lag + GRU | 27.67 | +6.49 | 13.5 / 19.0 / 37.7 | 0.67M | 131 | 6/7 | budget | undertrained |
| prog-cute-pony | GRU | failed | | | | | | | host-RAM MemoryError (not the candidate's fault) |
| prog-sympathetic-perch | GRU | lost | | | | | | | session ended mid-training |

\* The cosine LR schedule anneals to its minimum exactly at `max_epochs`, so a best epoch at the end is expected there. It is not real undertraining (see fix 3).

## Findings

1. **Gains look real, but noise was underestimated.** The best candidate scores 21.94 vs the seed's 25.21: −3.27 m³/s (−13%). Every successful candidate except one beats the seed by more than 1.3 m³/s.

   **Correction (after the pilot).** Re-running the identical seed program with only a different batch-shuffle order scored **28.81** instead of 25.21. That run was the baseline for exp-vagabond-jaguar; the random-number sequence changed because the train-curve subset shrank.
   - The ±0.56 seed noise came from 30-epoch runs. It does **not** hold for the 100-epoch seed with early stopping, whose validation curve oscillates (MSE loss, LR 5e-4).
   - Single-seed differences of about 3 m³/s can therefore be noise.
   - Conclusions must rest on the multi-seed final retrain (≥ 3–5 seeds per program), not on single evolution scores.
2. **Bias improved alongside MAE.** Mean bias fell from +5.9 m³/s (seed) to between −2.9 and +1.2. The guardrail (τ = 17.4) never triggered. Several candidates added an explicit bias term to their loss.
3. **What works.**
   - **Persistence anchoring:** predicting the change from the last observed discharge.
   - **MAE-type losses with slope/curvature penalties:** errors in the change between lead times and in its curvature are also penalised.
   - **AdamW with a cosine schedule.**
   - **Fast MLPs over multi-scale pooled windows:** about 2 s/epoch. The three best programs are one lineage of this family.
4. **No overfitting to the selection period.** For the top programs, selection/val MAE ratio ≈ 1.0 (0.99–1.01). Early stopping restored the best weights in the two runs where the overfit flag fired.
5. **The time budget penalises recurrent models.**
   - GRU/Conv models take 60–130 s per epoch (350–380 ms per batch, under 2 GB of GPU memory; no memory spill).
   - So they get only 7–16 epochs in 900 s. All four were stopped by the budget, yet three of them still reached 23.1–23.9.
   - Their ranking against the MLPs is therefore unclear.
6. **Infrastructure.**
   - One failure came from host RAM pressure: a concurrent TF CPU run held about 5 GB, and the harness itself about 9 GB.
   - One candidate was lost when the Claude session ended.
   - Neither was caused by a candidate.

## Recommended changes before the 30-program run

1. **Never run other heavy jobs alongside evolution.** The TF parity run moves to after the evolution run.
2. **Make the eval pass cheaper.** Shrink the eval-mode train-curve subset from 20k to 5k windows. For recurrent models this pass costs about 25% of each epoch's time.
3. **Refine `undertrained_flag`.** Do not raise it when training hit `max_epochs` and the LR had already annealed below 10% of its starting value.
4. **Time budget.** Raise to 1800 s so recurrent families get a fair comparison, *or* keep 900 s as a deliberate efficiency constraint. **Decision for the user.**
5. **Lower harness RAM.** Score in float32 and free the windows before post-processing.
6. **Re-score prog-cute-pony** locally for the record. It cannot be resubmitted to AE.
