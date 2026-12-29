# AlphaEvolve Experiment Report: exp-vagabond-jaguar

**Date:** 2026-12-28 to 2026-12-29
**Status:** COMPLETED
**Model:** gemini-4-argon (concurrency 5, max 50 programs)
**Duration:** started 2026-12-28 15:34; completed overnight (54 candidates evaluated one at a time on an RTX A1000 laptop GPU, about 15 min each)

> **Scope.** This report covers the *evolution run*. Scores here are **single-seed** MAE on the 2016–2018
> **selection period**, where single-seed noise is about ±2–3 m³/s. Conclusions about model quality come from
> the multi-seed retrain on the held-out **2019–2021 test period**: see [report.md](report.md).

## Result

-28.81 → -21.12 (+26.7%). Score = −(mean MAE over 48 lead times + bias penalty) in m³/s on 2016–2018.

## Practical Impact

| Before (seed LSTM) | After (prog-nano-panther) | Improvement |
|---|---|---|
| 28.81 m³/s mean MAE (selection, 1 seed) | 21.12 m³/s | 7.69 m³/s lower |

On the held-out test period with 3 seeds, the gain is smaller: 24.19 → 21.08–21.39 m³/s, about 12% (see [report.md](report.md)).

## Results Summary

| Metric | Value |
|---|---|
| Baseline Score | -28.81 (prog-tasteful-iguana, seed program) |
| Best Score | -21.12 (prog-nano-panther) |
| Improvement | +7.69 (+26.7%) |
| Total Evaluations | 54 |
| Success Rate | 83% (45 of 54) |

The seed program scored −25.21 in an earlier evaluation that differed only in batch-shuffle order. Against
that, the improvement is +4.09 (+16%). The gap between the two baseline scores is the single-seed noise.

## Score Progression

![Score Progression](score_progression.png)

## Approaches Explored

| Approach | Program | Score | Outcome |
|---|---|---|---|
| Persistence-residual GRU (2 layers, last 96 h) on multi-lag difference features; GRU states at lags 6/12/24/48 h; MAE + bias loss | prog-nano-panther | -21.12 | Best single-seed score; test 21.39 ± 0.13 |
| Persistence-residual recurrent model, slower variant (41 s/epoch, stopped by the time budget) | prog-wealthy-shrew | -21.33 | Strong, but too slow for the final retrain (left out) |
| Persistence-residual GRU variant | prog-smart-platypus | -21.53 | Test 21.93 ± 0.51 |
| **RNN-free MLP on the last 48 h + 6-hourly pooled 240 h, all relative to the current level; persistence residual; zero-initialised output; MAE loss** | prog-porcelain-bonobo | -21.57 | **Best on test: 21.08 ± 0.15**; 0.24M parameters, about 1 min to train |
| Persistence-residual GRU variant | prog-magenta-sloth | -21.70 | Test 22.09 ± 0.22; largest under-prediction bias |
| Original LSTM(256) → Dense(48), MSE | (baseline) prog-tasteful-iguana | -28.81 | Baseline; test 24.19 ± 0.34 |

**Why the persistence-residual models won.** Hourly discharge at Lobith is strongly autocorrelated. The
seed LSTM has to rebuild the current discharge level from a 240-hour sequence before it can forecast
change. All top programs instead output `last_q + Δ`: they predict only the change from the last
observed value, and they express their inputs relative to the current level (`x − x[:, -1]`) or as
lagged differences. This removes the level-estimation error that dominates the seed's short-lead
error. Test MAE at lead 1 h drops from 10.6 to about 8.7–9.0 m³/s.

The upstream gauges (Kaub → Wesel) carry the incoming flood wave. Lag-difference features over 1–24 h
and multi-scale pooling give the models those travel-time signals directly, which is where the long-lead
gains come from: lead 48 h improves from 47.8 to 41.4–43.7 m³/s.

Several models also switched to MAE or MAE + bias losses, aligned with the score. MSE weights floods heavily.

**Why prog-porcelain-bonobo, ranked 4th here, wins on test.** Ranking by single-seed selection score is
within noise: the top 5 span only 0.58 m³/s against about ±2–3 m³/s of noise. Over 3 seeds the small MLP
is both more accurate and the most stable (sd 0.15). Its far smaller capacity (0.24M parameters vs about
1.1M for the GRUs) generalises at least as well. This is consistent with its learning curves: no overfit
flag, whereas all GRU retrains overfit after epoch 7–14 and were rescued by early stopping.

**Family statistics (45 successful programs):**
- 40 of 45 use a persistence anchor.
- The top 10 comprise 7 GRU + persistence, 2 Conv/GRU + persistence and 1 MLP + persistence.
- Models with attention (9 programs) did not reach the top 10.

## What Changed

```python
# Before (seed)
_, (h_n, _) = self.lstm(x)              # LSTM(256) over 240 h
return self.head(self.dropout(h_n[-1])) # absolute level, MSE loss, Adam + step LR

# After (prog-porcelain-bonobo, best on test)
last = x[:, -1:, :]                               # current state of all 7 series
diff = x - last                                   # hydrograph relative to now
recent = diff[:, -48:, :].reshape(B, -1)          # last 48 h, hourly
coarse = diff.view(B, -1, 6, F).mean(2).reshape(B, -1)  # 240 h at 6-h resolution
return last[:, 0, 6:7] + self.net(torch.cat([last.squeeze(1), recent, coarse], -1))
# MLP 256-256-48 (GELU, dropout 0.1), zero-init output = starts as persistence
# loss: MAE; AdamW(1e-3, wd 1e-3) + ReduceLROnPlateau
```

## Best Program: prog-nano-panther

Best single-seed evolution score. The full source, like all top programs, is in
[programs/run2/](programs/run2/). The test-set winner is in
[programs/run2/prog-porcelain-bonobo.py](programs/run2/prog-porcelain-bonobo.py).

### Full Evolved Code
```python
class LobithModel(nn.Module):
  """Residual forecasting model predicting changes relative to the last observed discharge."""
  def __init__(self, lookback, horizon, n_features, hidden=256, dropout=0.25):
    super().__init__()
    in_dim = n_features * 7
    self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True, dropout=dropout)
    recent_steps, n_lags = 24, 4  # GRU states at -6, -12, -24, -48 h
    combined_dim = hidden * (2 + n_lags) + recent_steps * n_features * 2
    self.head = nn.Sequential(
        nn.LayerNorm(combined_dim), nn.Dropout(dropout), nn.Linear(combined_dim, hidden),
        nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, horizon))

  def forward(self, x):
    last_q = x[:, -1:, 6]
    x_rel = x - x[:, -1:, :]
    diffs = [torch.cat([torch.zeros_like(x[:, :k]), x[:, k:] - x[:, :-k]], 1) for k in (1, 3, 6, 12, 24)]
    features = torch.cat([x, x_rel, *diffs], dim=-1)
    out, h_n = self.gru(features[:, -96:, :])
    lag_states = [out[:, -k, :] for k in (6, 12, 24, 48)]
    recent_flat = torch.cat([x_rel[:, -24:, :], diffs[0][:, -24:, :]], -1).reshape(x.size(0), -1)
    return last_q + self.head(torch.cat([h_n[0], h_n[1], *lag_states, recent_flat], -1))

def get_training_config():
  return {"batch_size": 256, "max_epochs": 100, "patience": 15, "grad_clip": 1.0, "scheduler_step": "epoch"}

def configure_optimizer(model, cfg):
  opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
  return opt, torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)

def loss_fn(pred, target):
  mae = torch.mean(torch.abs(pred - target))
  bias_penalty = torch.mean(torch.abs(torch.mean(pred - target, dim=0)))
  return mae + 0.1 * bias_penalty
```
(Condensed for readability; the diff list comprehension replaces five explicit lines. Exact source:
[programs/run2/prog-nano-panther.py](programs/run2/prog-nano-panther.py).)

## Reward Hacking Check

No reward hacking indicators detected:
- Scores are plausible and far from any theoretical bound.
- No hard-coded outputs.
- No file, environment, `inspect` or harness access in any top program.
- Evolved blocks are 69–93 lines of genuine model code.

Structurally, candidates never receive the selection or test data. The frozen harness builds those
windows only after training, and a test verifies this. Final scores come from retraining on the
held-out 2019–2021 period.

## Failure Analysis

| Error Pattern | Count | Example |
|---|---|---|
| NameError in generated code | 8 | prog-ecstatic-kangaroo: `name 'n_features' is not defined` (also `F` used without importing `torch.nn.functional`) |
| CUDA device-side assert | 1 | prog-macho-manatee: indexing out of range inside the model |
| Total failures | 9/54 | 16.7% failure rate; none caused by infrastructure |

## All Top Programs

| Rank | Nickname | Score | vs Baseline |
|---|---|---|---|
| 1 | prog-nano-panther | -21.12 | +7.69 |
| 2 | prog-wealthy-shrew | -21.33 | +7.48 |
| 3 | prog-smart-platypus | -21.53 | +7.28 |
| 4 | prog-porcelain-bonobo | -21.57 | +7.24 |
| 5 | prog-magenta-sloth | -21.70 | +7.11 |
| 6 | prog-alluring-galago | -21.87 | +6.94 |
| 7 | prog-winged-doberman | -21.94 | +6.87 |
| 8 | prog-carrot-aardwolf | -21.97 | +6.84 |
| 9 | prog-watchful-skunk | -22.00 | +6.81 |
| 10 | prog-agate-python | -22.12 | +6.69 |

## Reproduction

To reproduce this experiment:
```bash
ae --json experiment describe exp-vagabond-jaguar
ae --json results best exp-vagabond-jaguar --top 10
ae --json program show prog-nano-panther --experiment exp-vagabond-jaguar --code
```
